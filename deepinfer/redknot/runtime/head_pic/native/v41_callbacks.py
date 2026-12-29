"""Actual V4.1 operators for packed-page load and position resolution.

No checkpoint or GPU is imported at module import time. These callbacks call
the installed native loader/rotary operators once; they never invoke a model
reference forward. Ownership-generation IDs are not position identities.
"""
from dataclasses import asdict
import time


class V41Callbacks:
    def __init__(self, module, *, native_loader=None):
        self.module = module
        self.native_loader = native_loader

    def unpack(self, rows, spec, source):
        import torch
        if rows.ndim != 2 or rows.dtype != torch.uint8:
            raise ValueError('Native packed loader needs actual uint8 cache records')
        if not source.get('native_producer_event_ref'):
            raise ValueError('Actual native producer event required for packed records')
        if rows.shape[1] * rows.element_size() != spec.head_dim * spec.dtype_bytes:
            raise ValueError('Packed record width differs from observed native layout')
        loader = self.native_loader
        if loader is None:
            from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import load_paged_kv_cache
            loader = load_paged_kv_cache
        # The native loader supports arbitrary source block_size. One assembled
        # bank page is represented as one actual record block, with no cast or
        # guessed scale layout. layout=None invokes its authoritative resolver.
        count = rows.shape[0]
        cache = rows.reshape(1, count, 1, rows.shape[1])
        segments = torch.tensor([[0, 0, count, 0]], dtype=torch.int32, device=rows.device)
        begun = time.perf_counter()
        result = loader(cache, segments, count, layout=source.get('native_cache_layout'))
        data = getattr(result, 'bf16_data', None)
        if (not isinstance(data, torch.Tensor) or data.numel() != count * self.module.qk_head_dim
                or data.device != rows.device):
            raise ValueError('Native bank loader did not produce the real model KV width')
        kv = data.reshape(count, 1, self.module.qk_head_dim)
        return kv, dict(actual_native_unpack=True,
            native_operator='deepinfer.tilelang.load_paged_kv_cache',
            native_producer_event_ref=source['native_producer_event_ref'],
            packed_record_bytes=rows.shape[1], rows=count,
            native_layer=self.module.layer_idx,
            output_shape=list(kv.shape), output_dtype=str(kv.dtype),
            enqueue_elapsed_s=time.perf_counter()-begun,
            model_reference_forwards=0)

    def position_resolver(self, kv, spec, source, page_keys):
        import torch
        target_variant = source.get('request_variant_id')
        records = source.get('page_positions')
        if not target_variant or not isinstance(records, dict):
            raise ValueError('Native per-page source/target position evidence required')
        src, dst, proof = [], [], []
        materialized = True
        for key in page_keys:
            row = records.get(key)
            if (not isinstance(row, dict) or not row.get('provenance_ref')
                    or not row.get('native_producer_event_ref')
                    or row.get('target_position_variant') != target_variant):
                raise ValueError('Position metadata does not bind this real target bank page')
            a, b = row.get('source_positions'), row.get('target_positions')
            expected = spec.nbytes(key) // (spec.head_dim * spec.dtype_bytes)
            if (not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor)
                    or a.ndim != 1 or b.ndim != 1 or len(a) != expected or len(b) != expected
                    or a.dtype not in (torch.int32, torch.int64)
                    or b.dtype not in (torch.int32, torch.int64)
                    or a.device != kv.device or b.device != kv.device):
                raise ValueError('Positions must come from actual metadata with one entry per native KV row')
            ready = row.get('position_already_materialized') is True
            if ready and not row.get('materialization_event_ref'):
                raise ValueError('Current target-positioned KV requires its actual producer event')
            materialized = materialized and ready
            src.append(a);dst.append(b)
            proof.append(dict(key=asdict(key), provenance_ref=row['provenance_ref'],
                native_producer_event_ref=row['native_producer_event_ref'],
                source_position_variant=row.get('source_position_variant'),
                target_position_variant=target_variant,
                position_already_materialized=ready,
                materialization_event_ref=row.get('materialization_event_ref')))
        if sum(len(x) for x in src) != kv.shape[0]:
            raise ValueError('Position rows differ from the actual unpacked page order')
        base = dict(resolved_pages=[asdict(k) for k in page_keys],
            target_position_variant=target_variant, position_proofs=proof,
            native_operator='module.rotary_emb', native_layer=self.module.layer_idx,
            model_reference_forwards=0)
        if materialized:
            return kv, dict(base, actual_position_correction=False,
                position_already_materialized=True, transform_calls=0)
        # Each nonmaterialized page uses the actual source and target rotary
        # coordinates. Work on an independently owned temporary; canonical page
        # storage returned by the caller is not modified in place.
        result = kv.clone()
        offset = 0; calls = 0; begun = time.perf_counter()
        for a,b,row in zip(src,dst,proof):
            n=len(a)
            if not row['position_already_materialized']:
                rotary = result[offset:offset+n, :, -self.module.qk_rope_head_dim:]
                self.module.rotary_emb(a.contiguous(), rotary, conjugate=True)
                self.module.rotary_emb(b.contiguous(), rotary)
                calls += 2
            offset += n
        return result, dict(base, actual_position_correction=True,
            position_already_materialized=False, transform_calls=calls,
            correction_temporary_bytes=result.numel()*result.element_size(),
            enqueue_elapsed_s=time.perf_counter()-begun)
