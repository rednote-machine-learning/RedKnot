"""One portable safetensors file per model, document, and capture context."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

GLOBAL = (8, 14, 20)
SWA = range(3, 21)


def pack_int4(rows):
    import torch

    fp = rows.float()
    scale = fp.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7
    q = (fp / scale).round().clamp(-7, 7).to(torch.uint8) & 15
    return ((q[:, ::2] | (q[:, 1::2] << 4)).contiguous(), scale.contiguous())


def unpack_int4(packed, scale, index):
    import torch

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


class BankStore:
    def __init__(self, directory, model_id, swa_precision="int4"):
        if not model_id:
            raise ValueError("A checkpoint identity is required.")
        if swa_precision not in ("int4", "bf16"):
            raise ValueError("Unsupported SWA precision.")
        self.swa_precision = swa_precision
        self.directory = Path(directory) / hashlib.sha256(model_id.encode()).hexdigest()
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
        present = [path.is_file() if rank == 0 else None]
        if group:
            dist.broadcast_object_list(present, src=0)
        if present[0]:
            return key
        payload = {}
        values = capture(tokens)
        for layer in SWA:
            raw = values[f"swa_full.{layer}"][trim:]
            if len(raw) != len(tokens) - trim:
                raise ValueError("Incomplete SWA capture.")
            if rank == 0:
                name = f"swa_full.{layer}"
                if self.swa_precision == "int4":
                    packed, scale = pack_int4(raw)
                    payload[name] = packed.cpu()
                    payload[name + ".scale"] = scale.cpu()
                else:
                    payload[name] = raw.bfloat16().cpu().contiguous()
        for layer in GLOBAL:
            raw = values[f"global_raw.{layer}"][trim:]
            if len(raw) != len(tokens) - trim:
                raise ValueError("Incomplete global capture.")
            if rank == 0:
                payload[f"global_raw.{layer}"] = raw.bfloat16().cpu().contiguous()
        if rank == 0:
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as file:
                tmp = Path(file.name)
            try:
                save_file(
                    payload,
                    str(tmp),
                    metadata=dict(
                        model=self.model_id,
                        key=key,
                        tokens=str(len(tokens) - trim),
                        left_trim=str(trim),
                    ),
                )
                with tmp.open("rb") as file:
                    os.fsync(file.fileno())
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        if group:
            dist.barrier()
        return key

    def load(self, documents, device):
        from safetensors import safe_open

        tensors = {}
        for doc in documents:
            if doc.key in tensors:
                continue
            with safe_open(str(self.directory / (doc.key + ".safetensors")), framework="pt", device="cpu") as f:
                meta = f.metadata()
                if meta["model"] != self.model_id or meta["key"] != doc.key or int(meta["tokens"]) != doc.end - doc.start:
                    raise ValueError("Bank identity or token count differs.")
                tensors[doc.key] = {k: f.get_tensor(k).to(device) for k in f.keys()}
        return tensors


class BoundBank:
    def __init__(self, native_layers, documents, length, tensors):
        from deepinfer.utils import allow_cuda_sync
        import torch
        from .runtime.s1_cache import NativeCacheOps

        self.ops = NativeCacheOps(torch, allow_cuda_sync)
        self.layers, self.docs, self.length, self.tensors = native_layers, documents, length, tensors

    def global_raw(self, layer, device):
        import torch

        width = 512 if layer == 20 else 1024
        dtype = torch.bfloat16 if layer == 20 else torch.float32
        raw = torch.zeros((self.length, width), device=device, dtype=dtype)
        for d in self.docs:
            raw[d.start : d.end].copy_(self.tensors[d.key][f"global_raw.{layer}"])
        return raw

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
                raw = self.tensors[d.key][f"global_raw.{layer}"][lo * ratio - d.start : hi * ratio - d.start]
                canonical = self.ops.compress_canonical(mod, raw.float() if ratio == 2 else raw)
                ik = ix.index_k_module.forward_pre_norm(mod.PackedWkv.norm(canonical))
                pos = torch.arange(lo, hi, device=dev, dtype=torch.int32) * ratio
                packed, scale = self.ops.transform(
                    ik,
                    norm_args=self.ops.Norm(ix.index_k_module.norm.weight, ix.index_k_module.norm.variance_epsilon),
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
        return keys, scales.flatten()

    def write_global(self, layer, positions, online_raw, cache, meta):
        mod = self.layers[layer].self_attn
        ratio = mod.kv_compress_ratio
        raw = self.global_raw(layer, positions.device)
        raw.index_copy_(0, positions.long(), online_raw.to(raw.dtype))
        count = self.length // ratio
        for a in range(0, count, 32768):
            z = min(count, a + 32768)
            canonical = self.ops.compress_canonical(mod, raw[a * ratio : z * ratio].contiguous())
            slots = meta.slot_mapping_store_ca[mod.ratio_key][a:z]
            view = SimpleNamespace(
                positions_c={mod.ratio_key: meta.positions_c[mod.ratio_key][a:z]},
                slot_mapping_store_ca={mod.ratio_key: slots},
                is_prompt=True,
            )
            self.ops.store_main_and_index(mod, canonical, cache, view)
        self.ops.update_compressor_carry(mod, raw, cache, meta, self.length)

    def swa_memory(self, layer, positions, prepared, query):
        """Map each selected query to its literal causal SWA window plus the final decode ring."""
        import torch

        dev = positions.device
        needed = torch.zeros(self.length, device=dev, dtype=torch.bool)
        diff = torch.zeros(self.length + 1, device=dev, dtype=torch.int32)
        ones = torch.ones_like(query, dtype=diff.dtype)
        diff.index_add_(0, (query - 127).clamp_min(0), ones)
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
                if prefix + ".scale" in table:
                    raw = unpack_int4(table[prefix], table[prefix + ".scale"], ix)
                else:
                    raw = table[prefix].index_select(0, ix)
                pos = (ix + d.start).int()
                memory.index_copy_(0, lookup[pos.long()], self.ops.prepare_swa(self.layers[layer].self_attn, raw, pos))
            offline[d.start : d.end] = False
        torch._assert_async(~offline.any(), "Missing non-document online KV.")
        hit = needed[positions]
        memory.index_copy_(0, lookup[positions[hit]], prepared[hit])
        local = query[:, None] + torch.arange(-127, 1, device=dev)
        idx = torch.where(local >= 0, lookup[local.clamp_min(0)], -1).int()
        return memory, idx, lookup


def document_capture(engine, tokens, chunk_size):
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
    if torch.cuda.get_device_capability() == (9, 0):
        chunk_size = min(chunk_size, 16384)
    arr = np.asarray(tokens, dtype=np.int32)
    encoded = api.CompressedTokenizer.encode(arr) if runner.model_config.use_compressed_tokenizer else arr
    data, compact_ids = api.SequenceData(arr), api.SequenceData(encoded)
    params = api.SamplingParams(temperature=0.0, max_tokens=1)
    ops = NativeCacheOps(torch, allow_cuda_sync)
    saved = defaultdict(list)

    def observe(layer, obj, name, kind):
        original = getattr(obj, name)

        def forward(*args, **kwargs):
            if kind == "swa_full":
                value = ops.normalize_swa(obj, args[0]).detach().clone()
            output = original(*args, **kwargs)
            if kind == "global_raw":
                value = output[0] if name == "_project_current_hidden_inputs" else output
                value = value.detach().bfloat16()
            saved[f"{kind}.{layer}"].append(value)
            return output

        return patch.object(obj, name, forward)

    with torch.inference_mode(), allow_cuda_sync(), ExitStack() as ctx:
        for i in SWA:
            a = model.layers[i].self_attn
            ctx.enter_context(observe(i, a, "_prepare_swa_kv", "swa_full"))
            if i in (8, 14):
                ctx.enter_context(observe(i, a, "_project_current_hidden_inputs", "global_raw"))
            if i == 20:
                ctx.enter_context(observe(i, a.shared_hidden_kv_proj, "forward", "global_raw"))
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
    return {k: torch.cat(v, dim=0) if len(v) > 1 else v[0] for k, v in saved.items()}
