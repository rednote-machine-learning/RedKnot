"""One portable safetensors file per model, document, and capture context.

Supports both device-resident banks (CUDA H200/B300) and host-resident streaming
banks + chunk-streamed CPU offload capture (Ascend 950DT single-node EP8).
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from .device_backend import assert_device_true, device_capability, is_npu, norm_weight_or_ones

GLOBAL = (8, 14, 20)
SWA = range(3, 21)
CAPTURE_SCHEMA_VERSION = "v2-twos-complement"


def pack_int4(rows):
    import torch

    if rows.ndim != 2 or rows.shape[1] == 0 or rows.shape[1] % 2 != 0:
        raise ValueError(f"pack_int4 requires a 2D tensor with positive even width, got {tuple(rows.shape)}.")
    fp = rows.float()
    if not bool(torch.isfinite(fp).all().item()):
        raise ValueError("pack_int4 received non-finite input values.")
    scale = fp.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7
    qi = (fp / scale).round().clamp(-7, 7).to(torch.int8)
    # Explicit two's-complement 4-bit mapping: Ascend/ARM FP32->uint8 saturates negatives to 0.
    q = torch.where(qi < 0, qi + 16, qi).to(torch.uint8)
    return ((q[:, ::2] | (q[:, 1::2] << 4)).contiguous(), scale.contiguous())


def unpack_int4(packed, scale, index):
    import torch

    if packed.ndim != 2 or scale.ndim != 2 or scale.shape[0] != packed.shape[0] or scale.shape[1] != 1:
        raise ValueError(
            f"unpack_int4 shape mismatch: packed={tuple(packed.shape)}, scale={tuple(scale.shape)}."
        )
    pairs = packed.index_select(0, index)
    x = torch.stack((pairs & 15, pairs >> 4), dim=-1).reshape(len(index), packed.shape[1] * 2).to(torch.int8)
    return (torch.where(x >= 8, x - 16, x).float() * scale.index_select(0, index)).bfloat16()


def token_digest(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def chunks(ids, size, left_overlap=0):
    if left_overlap not in (0, 256, 512) or size < 256:
        raise ValueError("Invalid document chunk size or overlap.")
    for start in range(0, len(ids), size):
        end = min(start + size, len(ids))
        lower = max(0, start - left_overlap)
        yield start, end, ids[lower:end], start - lower


def converge_rank_errors(dist_mod, group, rank, local_err, context, *, exc_type=RuntimeError):
    """Gather per-rank (exc_type_name, message) tuples so all ranks exit together without hanging."""
    if group:
        world = dist_mod.get_world_size()
        all_errs = [None] * world
        dist_mod.all_gather_object(all_errs, local_err)
        failures = [(r, err) for r, err in enumerate(all_errs) if err is not None]
        if not failures:
            return
        first_rank, (first_type, first_msg) = failures[0]
        detail = "; ".join(f"rank {r} ({tn}): {msg}" for r, (tn, msg) in failures)
        if all(tn == "FileNotFoundError" for _, (tn, _) in failures):
            raise FileNotFoundError(f"{context} (first rank {first_rank}): {detail}")
        if first_type == "ValueError":
            raise ValueError(f"{context} (first rank {first_rank}: {first_msg}): {detail}")
        raise exc_type(f"{context} (first rank {first_rank}: {first_msg}): {detail}")
    if local_err is not None:
        tn, msg = local_err
        if tn == "FileNotFoundError":
            raise FileNotFoundError(f"{context}: {msg}")
        if tn == "ValueError":
            raise ValueError(f"{context}: {msg}")
        raise exc_type(f"{context} ({tn}): {msg}")


class BankStore:
    def __init__(self, directory, model_id, swa_precision="int4", *, capture_version=CAPTURE_SCHEMA_VERSION):
        if not model_id:
            raise ValueError("A checkpoint identity is required.")
        if swa_precision not in ("int4", "bf16"):
            raise ValueError("Unsupported SWA precision.")
        self.swa_precision = swa_precision
        self.capture_version = capture_version
        ns = hashlib.sha256(f"{model_id}\0{capture_version}".encode()).hexdigest()
        self.directory = Path(directory) / ns
        if swa_precision == "bf16":
            self.directory = self.directory / "swa-bf16"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model_id = model_id

    def key(self, tokens, trim):
        if not 0 <= trim < len(tokens):
            raise ValueError("Empty document after removing capture overlap.")
        return token_digest([trim, *tokens])

    def build(self, tokens, trim, capture):
        """All EP ranks enter capture together. Only rank zero writes the shared file."""
        from safetensors.torch import save_file
        import torch

        dist = torch.distributed
        group = dist.is_initialized()
        rank = dist.get_rank() if group else 0
        key = self.key(tokens, trim)
        path = self.directory / (key + ".safetensors")
        if group:
            vis_all = [False] * dist.get_world_size()
            dist.all_gather_object(vis_all, path.is_file())
        else:
            vis_all = [path.is_file()]
        if all(vis_all):
            return key
        if any(vis_all):
            missing = [r for r, ok in enumerate(vis_all) if not ok]
            raise FileNotFoundError(f"Cached bank file {path} is missing on ranks {missing}.")
        payload = {}
        cap_err = None
        values = None
        try:
            values = capture(tokens)
        except Exception as exc:
            cap_err = (type(exc).__name__, str(exc))
        converge_rank_errors(dist, group, rank, cap_err, f"Bank capture failed for key {key}")
        expected_len = len(tokens) - trim
        build_err = None
        if rank == 0:
            try:
                for layer in SWA:
                    name = f"swa_full.{layer}"
                    entry = values[name]
                    if isinstance(entry, tuple):
                        packed, scale = entry
                        packed = packed[trim:].cpu().contiguous()
                        scale = scale[trim:].cpu().contiguous()
                        if len(packed) != expected_len or len(scale) != expected_len:
                            raise ValueError("Incomplete pre-packed SWA capture.")
                        if self.swa_precision != "int4":
                            raise ValueError("Pre-packed INT4 capture received for non-INT4 bank.")
                        payload[name] = packed
                        payload[name + ".scale"] = scale
                    else:
                        raw = entry[trim:]
                        if len(raw) != expected_len:
                            raise ValueError("Incomplete SWA capture.")
                        if self.swa_precision == "int4":
                            packed, scale = pack_int4(raw)
                            payload[name] = packed.cpu().contiguous()
                            payload[name + ".scale"] = scale.cpu().contiguous()
                        else:
                            payload[name] = raw.bfloat16().cpu().contiguous()
                for layer in GLOBAL:
                    raw = values[f"global_raw.{layer}"][trim:]
                    if len(raw) != expected_len:
                        raise ValueError("Incomplete global capture.")
                    payload[f"global_raw.{layer}"] = raw.bfloat16().cpu().contiguous()
                with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as file:
                    tmp = Path(file.name)
                try:
                    save_file(
                        payload,
                        str(tmp),
                        metadata=dict(
                            model=self.model_id,
                            key=key,
                            tokens=str(expected_len),
                            left_trim=str(trim),
                            capture_version=self.capture_version,
                            swa_precision=self.swa_precision,
                        ),
                    )
                    with tmp.open("rb") as file:
                        os.fsync(file.fileno())
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
            except Exception as exc:
                build_err = (type(exc).__name__, str(exc))
        converge_rank_errors(dist, group, rank, build_err, f"Rank 0 bank write failed for key {key}")
        if group:
            dist.barrier()
        return key

    def load(self, documents, device, *, residency="device"):
        from safetensors import safe_open

        if residency not in ("device", "host"):
            raise ValueError(f"Unsupported bank residency {residency!r}; expected 'device' or 'host'.")
        tensors = {}
        for doc in documents:
            if doc.key in tensors:
                continue
            with safe_open(str(self.directory / (doc.key + ".safetensors")), framework="pt", device="cpu") as f:
                meta = f.metadata()
                if (
                    meta.get("model") != self.model_id
                    or meta.get("key") != doc.key
                    or int(meta.get("tokens", -1)) != doc.end - doc.start
                    or meta.get("capture_version", self.capture_version) != self.capture_version
                    or meta.get("swa_precision", self.swa_precision) != self.swa_precision
                ):
                    raise ValueError("Bank identity, capture version, precision, or token count differs.")
                if residency == "host":
                    tensors[doc.key] = {k: f.get_tensor(k).contiguous() for k in f.keys()}
                else:
                    tensors[doc.key] = {k: f.get_tensor(k).to(device) for k in f.keys()}
        return tensors


class BoundBank:
    def __init__(self, native_layers, documents, length, tensors, *, ops=None, write_chunk_compressed=8192):
        self.layers, self.docs, self.length, self.tensors = native_layers, documents, length, tensors
        self.write_chunk_compressed = write_chunk_compressed
        if ops is not None:
            self.ops = ops
        else:
            from deepinfer.utils import allow_cuda_sync
            import torch
            from .runtime.s1_cache import NativeCacheOps

            self.ops = NativeCacheOps(torch, allow_cuda_sync)

    def _slice_to_device(self, tensor, start, end, device):
        chunk = tensor[start:end]
        return chunk.to(device) if chunk.device != device else chunk

    def _assemble_global_slice(self, layer, start_tok, end_tok, positions, online_raw, device, *, require_full=False):
        import torch

        width = 512 if layer == 20 else 1024
        dtype = torch.bfloat16 if layer == 20 else torch.float32
        span = end_tok - start_tok
        buf = torch.zeros((span, width), device=device, dtype=dtype)
        covered = torch.zeros(span, device=device, dtype=torch.bool) if require_full else None
        key_name = f"global_raw.{layer}"
        for d in self.docs:
            lo = max(start_tok, d.start)
            hi = min(end_tok, d.end)
            if lo < hi:
                src = self._slice_to_device(self.tensors[d.key][key_name], lo - d.start, hi - d.start, device)
                buf[lo - start_tok : hi - start_tok].copy_(src)
                if covered is not None:
                    covered[lo - start_tok : hi - start_tok] = True
        if positions is not None and online_raw is not None and positions.numel():
            pos_long = positions.long()
            lo_idx = int(torch.searchsorted(pos_long, start_tok, right=False).item())
            hi_idx = int(torch.searchsorted(pos_long, end_tok, right=False).item())
            if lo_idx < hi_idx:
                local_pos = pos_long[lo_idx:hi_idx] - start_tok
                buf.index_copy_(0, local_pos, online_raw[lo_idx:hi_idx].to(dtype))
                if covered is not None:
                    covered[local_pos] = True
        if covered is not None and not bool(covered.all().item()):
            raise RuntimeError("Missing uncovered global KV gap positions.")
        return buf

    def global_raw(self, layer, device):
        return self._assemble_global_slice(layer, 0, self.length, None, None, device)

    def index_keys(self, layer):
        import torch

        mod = self.layers[layer].self_attn
        ix = mod.index_attn
        dev = mod.q_a_kv_swa_proj.weight.device
        ratio = mod.kv_compress_ratio
        keys = scales = None
        for d in self.docs:
            a, z = (d.start + ratio - 1) // ratio, d.end // ratio
            for lo in range(a, z, 8192):
                hi = min(lo + 8192, z)
                raw = self._slice_to_device(
                    self.tensors[d.key][f"global_raw.{layer}"],
                    lo * ratio - d.start,
                    hi * ratio - d.start,
                    dev,
                )
                canonical = self.ops.compress_canonical(mod, raw.float() if ratio == 2 else raw)
                ik = ix.index_k_module.forward_pre_norm(mod.PackedWkv.norm(canonical))
                pos = torch.arange(lo, hi, device=dev, dtype=torch.int32) * ratio
                ik_w = norm_weight_or_ones(
                    ix.index_k_module.norm.weight, ik.shape[-1], ik.dtype, ik.device, torch_module=torch
                )
                packed, scale = self.ops.transform(
                    ik,
                    norm_args=self.ops.Norm(ik_w, ix.index_k_module.norm.variance_epsilon),
                    rope_args=self.ops.Rope(
                        pos,
                        ix.rotary_emb.cos_sin_cache,
                        ix.rotary_emb.rotary_dim,
                        ix.rotary_emb.is_neox_style,
                        offset=ik.shape[-1] - ix.rotary_emb.rotary_dim,
                    ),
                    cast_args=self.ops.CastArgs.from_cache_format(ix.cache_format),
                )
                if keys is None:
                    keys = packed.new_zeros((self.length // ratio, packed.numel() // len(pos)))
                    scales = scale.new_zeros((self.length // ratio, scale.numel() // len(pos)))
                keys[lo:hi] = packed.reshape(hi - lo, -1)
                scales[lo:hi] = scale.reshape(hi - lo, -1)
        # Ascend DeepGEMM fp8_fp4_mqa_logits expects 2D sf_kv [num_kv_tokens, head_dim // 64] (int16);
        # CUDA expects 1D flattened int32 scales.
        if keys is None or scales is None:
            raise ValueError(f"No complete index key pairs available for layer {layer}.")
        if keys.ndim != 2 or scales.ndim != 2 or keys.shape[0] != scales.shape[0]:
            raise ValueError(f"Unexpected index key/scale geometry: {tuple(keys.shape)} vs {tuple(scales.shape)}.")
        if is_npu(torch):
            if scales.dtype != torch.int16 or not scales.is_contiguous():
                raise ValueError(
                    f"Ascend DeepGEMM sf_kv contract violated: dtype={scales.dtype}, contiguous={scales.is_contiguous()}."
                )
            return keys.contiguous(), scales
        return keys.contiguous(), scales.flatten()

    def write_global(self, layer, positions, online_raw, cache, meta):
        """Stream global KV writes in bounded chunks (<=64 MiB per fp32 scratch buffer)."""
        mod = self.layers[layer].self_attn
        ratio = mod.kv_compress_ratio
        dev = positions.device
        count = self.length // ratio
        step = self.write_chunk_compressed
        for a in range(0, count, step):
            z = min(count, a + step)
            chunk_raw = self._assemble_global_slice(
                layer, a * ratio, z * ratio, positions, online_raw, dev, require_full=True
            )
            canonical = self.ops.compress_canonical(mod, chunk_raw.contiguous())
            slots = meta.slot_mapping_store_ca[mod.ratio_key][a:z]
            view = SimpleNamespace(
                positions_c={mod.ratio_key: meta.positions_c[mod.ratio_key][a:z]},
                slot_mapping_store_ca={mod.ratio_key: slots},
                is_prompt=True,
            )
            self.ops.store_main_and_index(mod, canonical, cache, view)
        if ratio == 2:
            keep = min(self.length, cache.ca_state.shape[1])
            if keep:
                carry_raw = self._assemble_global_slice(
                    layer, self.length - keep, self.length, positions, online_raw, dev, require_full=True
                )
                self.ops.update_compressor_carry(mod, carry_raw, cache, meta, self.length)

    def swa_memory(self, layer, positions, prepared, query, *, min_key_pos=0):
        """Map each selected query to its literal causal SWA window plus the final decode ring."""
        import torch

        dev = positions.device
        needed = torch.zeros(self.length, device=dev, dtype=torch.bool)
        diff = torch.zeros(self.length + 1, device=dev, dtype=torch.int32)
        ones = torch.ones_like(query, dtype=diff.dtype)
        q_start = (query - 127).clamp_min(0)
        if min_key_pos > 0:
            q_start = torch.where(query >= min_key_pos, q_start.clamp_min(min_key_pos), q_start)
        diff.index_add_(0, q_start, ones)
        diff.index_add_(0, query + 1, -ones)
        needed[:] = diff.cumsum(0)[:-1] > 0
        needed[max(0, self.length - 128) :] = True
        absolute = torch.where(needed)[0]
        lookup = torch.full((self.length,), -1, device=dev, dtype=torch.long)
        lookup[absolute] = torch.arange(len(absolute), device=dev)
        memory = prepared.new_empty((len(absolute), 1, 512))
        offline = needed.clone()
        offline[positions] = False
        for d in self.docs:
            ix = torch.where(offline[d.start : d.end])[0]
            if ix.numel():
                prefix = f"swa_full.{layer}"
                table = self.tensors[d.key]
                stored = table[prefix]
                if stored.device != dev:
                    ix_src = ix.cpu()
                    if prefix + ".scale" in table:
                        packed_sel = stored.index_select(0, ix_src).to(dev)
                        scale_sel = table[prefix + ".scale"].index_select(0, ix_src).to(dev)
                        raw = unpack_int4(packed_sel, scale_sel, torch.arange(len(ix), device=dev))
                    else:
                        raw = stored.index_select(0, ix_src).to(dev)
                else:
                    if prefix + ".scale" in table:
                        raw = unpack_int4(stored, table[prefix + ".scale"], ix)
                    else:
                        raw = stored.index_select(0, ix)
                pos = (ix + d.start).int()
                memory.index_copy_(0, lookup[pos.long()], self.ops.prepare_swa(self.layers[layer].self_attn, raw, pos))
            offline[d.start : d.end] = False
        assert_device_true(~offline, "Missing non-document online KV.", torch_module=torch)
        hit = needed[positions]
        memory.index_copy_(0, lookup[positions[hit]], prepared[hit])
        # Left-pack valid SWA indices before -1 padding to match native expand_swa_index layout;
        # Ascend sparse attention kernels require valid indices to precede -1 padding on rows q < 127.
        local = q_start[:, None] + torch.arange(128, device=dev)
        valid = local <= query[:, None]
        idx = torch.where(valid, lookup[local.clamp_max(self.length - 1)], -1).int()
        return memory, idx, lookup


def document_capture(engine, tokens, chunk_size, *, swa_precision=None, stream_to_cpu=None):
    """Capture offline KV on drained native pages, discarding state after physical layer 20."""
    from collections import defaultdict
    from contextlib import ExitStack
    from math import ceil
    from unittest.mock import patch
    import deepinfer.worker.model_runner as api
    from deepinfer.model_executor.models.v4_modules.cross_layer import CrossLayerRuntime
    from deepinfer.utils import allow_cuda_sync
    import numpy as np
    import torch
    from .direct_prefill import embed_hooks
    from .runtime.s1_cache import NativeCacheOps

    if engine.has_unfinished_requests():
        raise RuntimeError("Offline capture needs a drained engine.")
    runner = engine.driver_worker.model_runner
    model = runner.model.model
    caches = engine.driver_worker.cache_engine.gpu_cache
    block = runner.block_size
    if 1 + ceil(len(tokens) / block) > engine.cache_config.num_gpu_blocks:
        raise ValueError("Document exceeds the available native page pool.")
    if device_capability(torch) == (9, 0):
        chunk_size = min(chunk_size, 16384)
    dist = torch.distributed
    rank = dist.get_rank() if dist.is_initialized() else 0
    if stream_to_cpu is None:
        stream_to_cpu = is_npu(torch)
    pack_inline = stream_to_cpu and swa_precision == "int4"
    keep_tensors = (not stream_to_cpu) or (rank == 0)

    arr = np.asarray(tokens, dtype=np.int32)
    encoded = api.CompressedTokenizer.encode(arr) if runner.model_config.use_compressed_tokenizer else arr
    data, compact_ids = api.SequenceData(arr), api.SequenceData(encoded)
    params = api.SamplingParams(temperature=0.0, max_tokens=1)
    ops = NativeCacheOps(torch, allow_cuda_sync)
    saved = defaultdict(list)

    def observe(layer, obj, name, kind):
        original = getattr(obj, name)

        def forward(*args, **kwargs):
            if kind == "swa_full" and keep_tensors:
                value = ops.normalize_swa(obj, args[0]).detach()
                if pack_inline:
                    p, s = pack_int4(value)
                    saved[f"{kind}.{layer}"].append((p.cpu(), s.cpu()))
                elif stream_to_cpu:
                    saved[f"{kind}.{layer}"].append(value.bfloat16().cpu())
                else:
                    saved[f"{kind}.{layer}"].append(value.clone())
            output = original(*args, **kwargs)
            if kind == "global_raw" and keep_tensors:
                value = output[0] if name == "_project_current_hidden_inputs" else output
                value = value.detach().bfloat16()
                saved[f"{kind}.{layer}"].append(value.cpu() if stream_to_cpu else value)
            return output

        return patch.object(obj, name, forward)

    with torch.inference_mode(), allow_cuda_sync(), ExitStack() as ctx:
        if keep_tensors:
            for i in SWA:
                a = model.layers[i].self_attn
                ctx.enter_context(observe(i, a, "_prepare_swa_kv", "swa_full"))
                if i in (8, 14):
                    ctx.enter_context(observe(i, a, "_project_current_hidden_inputs", "global_raw"))
                if i == 20:
                    if getattr(a, "shared_hidden_kv_proj", None) is not None:
                        ctx.enter_context(observe(i, a.shared_hidden_kv_proj, "forward", "global_raw"))
                    else:
                        ctx.enter_context(observe(i, a, "_project_current_hidden_inputs", "global_raw"))
        for start in range(0, len(arr), chunk_size):
            end = min(start + chunk_size, len(arr))
            seq = api.SequenceMetadata(
                request_id="bank",
                seq_id=1,
                is_prompt=True,
                seq_data=data,
                compressed_seq_data=compact_ids,
                multi_modal_data=None,
                sampling_params=params,
                block_table=list(range(1, 1 + ceil(end / block))),
                seqlen_q=end - start,
                seqlen_k=end,
                last_output_token=0,
                last_accepted_token=[],
                last_next_n_token=[],
                mtp_info_write_slot=1,
                state_id=1,
            )
            meta = runner._prepare_input_driver([seq], None, end - start)[0]
            cross = CrossLayerRuntime()
            hooks = embed_hooks(model, meta, range(21))
            h, lazy = model.embed_tokens(meta.input_ids), None
            for i in range(21):
                h, lazy = model.layers[i](h, caches[i], meta, lazy, embed_hook=hooks.get(i), cross_layer_runtime=cross)
    if not keep_tensors:
        return {}
    result = {}
    for k, v in saved.items():
        if isinstance(v[0], tuple):
            result[k] = (
                torch.cat([p for p, _ in v], dim=0) if len(v) > 1 else v[0][0],
                torch.cat([s for _, s in v], dim=0) if len(v) > 1 else v[0][1],
            )
        else:
            result[k] = torch.cat(v, dim=0) if len(v) > 1 else v[0]
    return result
