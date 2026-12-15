"""Native global and sliding-window cache transforms for DeepSeek-V4.1 (CUDA & Ascend)."""
from contextlib import nullcontext
from dataclasses import fields
from types import SimpleNamespace
from ..device_backend import norm_weight_or_ones, resolve_fused_transform
from .contract import require


class NativeCacheOps:
    """All numerical transforms delegate to the installed native DeepInfer backend."""

    def __init__(self, torch_module, allow_sync=None):
        from .native_reuse import NativeReuseOps
        from deepinfer.model_executor.layers.tilelang_ops import fused_transform

        self.t = torch_module
        self.allow_sync = allow_sync
        self.swa = NativeReuseOps.from_deepinfer()
        self.CastArgs = fused_transform.CastArgs
        self.Out = fused_transform.KVCacheOutArgs
        self.Norm = fused_transform.NormArgs
        self.Rope = fused_transform.RopeArgs
        self.transform = resolve_fused_transform(fused_transform)
        self._out_accepts_layout = any(f.name == "layout" for f in fields(self.Out))

    def normalize_swa(self, mod, raw):
        return self.swa.normalize(mod, raw)

    def prepare_swa(self, mod, canonical, positions):
        return self.swa.postprocess(mod, canonical, SimpleNamespace(total_q=len(positions), positions=positions))[0]

    def _compression_meta(self, raw, *, end=None, state_id=None, state=None):
        t, n = self.t, raw.shape[0]
        end = n if end is None else end
        begin = end - n
        count = end // 2 - begin // 2

        def ints(values):
            with self.allow_sync() if self.allow_sync is not None else nullcontext():
                return t.tensor(values, dtype=t.int32, device=raw.device)

        if state is None:
            state = t.zeros((1, 2, 2, 512), dtype=t.float32, device=raw.device)
        meta = SimpleNamespace(
            is_prompt=True,
            mirror_cp_reverse_index=None,
            state_block_idx=ints([0]) if state_id is None else state_id,
            compressed_batch_mapping={"2": t.zeros(max(1, count), dtype=t.int32, device=raw.device)},
            cu_seqlens_q=ints([0, n]),
            cu_seqlens_k=ints([0, end]),
            cu_compressed_seqlens_q={"2": ints([0, max(1, count)])},
        )
        return meta, state, count

    def compress_canonical(self, mod, raw):
        """Native compressed BF16 BEFORE norm; preserve fused norm/RoPE rounding."""
        if mod.kv_compress_ratio == 2:
            require(raw.shape[0] % 2 == 0, "C2 input must contain complete pairs")
            if not raw.shape[0]:
                return raw.new_empty((0, 512), dtype=self.t.bfloat16)
            meta, state, count = self._compression_meta(raw)
            compressed = mod.PackedWkv.forward_pre_norm(raw, state, meta)[:count]
        else:
            compressed = raw
        return compressed

    def store_main_and_index(self, mod, canonical, cache, full_meta):
        from deepinfer.model_executor.layers.tilelang_ops.cache_common import get_kv_cache_format

        layout = get_kv_cache_format(cache.ca_cache)
        norm = mod.PackedWkv.norm
        norm_w = norm_weight_or_ones(norm.weight, canonical.shape[-1], canonical.dtype, canonical.device, torch_module=self.t)
        normalized = self.t.empty_like(canonical).unsqueeze(1)
        out_kwargs = dict(out=normalized, out_stage="norm")
        if self._out_accepts_layout:
            out_kwargs["layout"] = layout
        self.transform(
            canonical.unsqueeze(1),
            norm_args=self.Norm(norm_w, norm.variance_epsilon),
            rope_args=self.Rope(
                full_meta.positions_c[mod.ratio_key],
                mod.rotary_emb.cos_sin_cache,
                mod.rotary_emb.rotary_dim,
                mod.rotary_emb.is_neox_style,
                offset=512 - mod.rotary_emb.rotary_dim,
            ),
            cast_args=self.CastArgs.from_cache_format(layout),
            out_args=self.Out(
                cache.ca_cache,
                full_meta.slot_mapping_store_ca[mod.ratio_key],
                **out_kwargs,
            ),
        )
        mod.index_attn.store_index_kv(normalized[:, 0], cache.ica_cache, cache.ica_state, full_meta)

    def update_compressor_carry(self, mod, raw, cache, full_meta, end):
        if mod.kv_compress_ratio != 2:
            return
        # Reuse the original state-writing kernel on the final state-size rows.
        # This preserves an odd unpaired prompt token for subsequent decode.
        keep = min(raw.shape[0], cache.ca_state.shape[1])
        if not keep:
            return
        meta, _, _ = self._compression_meta(
            raw[-keep:].contiguous(),
            end=end,
            state_id=full_meta.state_block_idx,
            state=cache.ca_state,
        )
        mod.PackedWkv.forward_pre_norm(raw[-keep:].contiguous(), cache.ca_state, meta)
