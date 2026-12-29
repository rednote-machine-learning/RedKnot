"""Centralized hardware accelerator abstraction (NVIDIA CUDA / Ascend NPU).

All accelerator-specific branches (device type, process-group backend, memory
queries, stream synchronization, FP8 scale-factor dtype, BMM out_dtype, and
telemetry) live in this module so core RedKnot logic stays platform-agnostic.
"""
from __future__ import annotations

import os
import re
import subprocess


def is_npu_env() -> bool:
    acc = os.environ.get("DEEPINFER_ACCELERATOR", "").strip().lower()
    if acc == "ascend":
        return True
    if acc == "nvidia":
        return False
    try:
        from deep_cluster.hardware import accelerator_kind
        return accelerator_kind() == "ascend"
    except Exception:
        return os.path.exists("/dev/davinci0")


def sync_visible_devices(device_ids) -> str:
    """Keep CUDA_VISIBLE_DEVICES and ASCEND_RT_VISIBLE_DEVICES identical."""
    if isinstance(device_ids, str):
        val = device_ids
    else:
        val = ",".join(str(x) for x in device_ids)
    os.environ["CUDA_VISIBLE_DEVICES"] = val
    if is_npu_env():
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = val
        os.environ.setdefault("DEEPINFER_ACCELERATOR", "ascend")
    return val


def is_accel_device(dev_or_tensor) -> bool:
    if hasattr(dev_or_tensor, "device"):
        dev = dev_or_tensor.device
    else:
        dev = dev_or_tensor
    return getattr(dev, "type", None) in ("cuda", "npu")


def is_accel_backend(backend: str) -> bool:
    return str(backend).lower() in ("nccl", "hccl")


def is_npu_device(dev_or_tensor) -> bool:
    if hasattr(dev_or_tensor, "device"):
        dev = dev_or_tensor.device
    else:
        dev = dev_or_tensor
    return getattr(dev, "type", None) == "npu"


def _device_module(dev=None):
    import torch
    if dev is not None and is_npu_device(dev):
        return torch.npu
    if dev is None and is_npu_env() and hasattr(torch, "npu"):
        return torch.npu
    return torch.cuda


def current_accel_device():
    import torch
    if is_npu_env() and hasattr(torch, "npu"):
        return torch.device("npu", torch.npu.current_device())
    return torch.device("cuda", torch.cuda.current_device())


def set_accel_device(index: int = 0) -> None:
    _device_module().set_device(int(index))


def current_accel_stream(dev=None):
    mod = _device_module(dev)
    return mod.current_stream() if dev is None else mod.current_stream(dev)


def sync_accel_device(dev=None) -> None:
    mod = _device_module(dev)
    try:
        from deepinfer.utils import allow_cuda_sync
        with allow_cuda_sync():
            if dev is None:
                mod.synchronize()
            else:
                mod.synchronize(dev)
    except ImportError:
        if dev is None:
            mod.synchronize()
        else:
            mod.synchronize(dev)


def sync_accel_stream(dev=None) -> None:
    stream = current_accel_stream(dev)
    try:
        from deepinfer.utils import allow_cuda_sync
        with allow_cuda_sync():
            stream.synchronize()
    except ImportError:
        stream.synchronize()


def mem_get_info(dev=None) -> tuple[int, int]:
    mod = _device_module(dev)
    try:
        from deepinfer.utils import allow_cuda_sync
        with allow_cuda_sync():
            sync_accel_device(dev)
            return mod.mem_get_info(dev) if dev is not None else mod.mem_get_info()
    except ImportError:
        sync_accel_device(dev)
        return mod.mem_get_info(dev) if dev is not None else mod.mem_get_info()


def empty_cache(dev=None) -> None:
    mod = _device_module(dev)
    try:
        from deepinfer.utils import allow_cuda_sync
        with allow_cuda_sync():
            mod.empty_cache()
    except ImportError:
        mod.empty_cache()


def trim_npu_allocator_cache(threshold_bytes: int = 2 << 30, dev=None) -> bool:
    """Return idle PyTorch NPU caching-allocator blocks to CANN when overhead exceeds threshold.

    Ascend C++ kernels such as DeepSelect call aclrtMalloc directly outside PyTorch's
    caching allocator; trimming only above a high watermark (default 2 GiB, tunable via
    REDKNOT_NPU_TRIM_THRESHOLD_MIB) prevents EL0004 OOM without forcing per-layer NPU
    stream synchronizations and aclrtFree/aclrtMalloc thrashing.
    """
    if not is_npu_env():
        return False
    env_mib = os.environ.get("REDKNOT_NPU_TRIM_THRESHOLD_MIB", "").strip()
    if env_mib:
        try:
            threshold_bytes = max(int(env_mib), 0) << 20
        except ValueError:
            pass
    if threshold_bytes <= 0:
        return False
    mod = _device_module(dev)
    reserved = int(mod.memory_reserved(dev) if dev is not None else mod.memory_reserved())
    allocated = int(mod.memory_allocated(dev) if dev is not None else mod.memory_allocated())
    if reserved - allocated > threshold_bytes:
        empty_cache(dev)
        return True
    return False


def memory_allocated(dev=None) -> int:
    mod = _device_module(dev)
    return int(mod.memory_allocated(dev) if dev is not None else mod.memory_allocated())


def max_memory_allocated(dev=None) -> int:
    mod = _device_module(dev)
    return int(mod.max_memory_allocated(dev) if dev is not None else mod.max_memory_allocated())


def valid_fp8_sf_dtypes() -> tuple:
    import torch
    return (torch.int32, torch.int16)


def supports_bmm_out_dtype(dev) -> bool:
    import torch
    if is_npu_device(dev):
        return False
    return getattr(dev, "type", None) == "cuda" and "out_dtype" in (torch.bmm.__doc__ or "")


_SWA_CP_REMAPPED_CACHE = None


def deepinfer_swa_index_is_cp_remapped() -> bool:
    """Return True if installed DeepInfer remaps kv_swa_full_index into CP rank order."""
    global _SWA_CP_REMAPPED_CACHE
    if _SWA_CP_REMAPPED_CACHE is None:
        try:
            from deepinfer.model_executor.layers.tilelang_ops import swa_index
            _SWA_CP_REMAPPED_CACHE = hasattr(swa_index, "expand_swa_index_with_cp_remap")
        except Exception:
            _SWA_CP_REMAPPED_CACHE = False
    return _SWA_CP_REMAPPED_CACHE


def unremap_cp_swa_indices(indices, metadata, count: int, *, world_size: int | None = None, local_rows: int | None = None):
    """Convert CP rank-ordered current-SWA indices back to original varlen order.

    DeepInfer revisions with expand_swa_index_with_cp_remap store current-KV entries
    in metadata.kv_swa_full_index as (total_k_swa + mirror_cp_reverse_index[orig_row]).
    RedKnot banks index current SWA rows in original varlen order (total_k_swa + orig_row),
    so we invert mirror_cp_reverse_index back to original varlen coordinates.
    """
    import torch
    rev = getattr(metadata, "mirror_cp_reverse_index", None)
    if rev is None or getattr(metadata, "kv_swa_full_index_pivots", None) is None:
        return indices
    if not deepinfer_swa_index_is_cp_remapped():
        return indices
    if world_size is None:
        from deepinfer.model_executor.parallel_utils.parallel_state import PG
        world_size = int(PG.context_parallel_group().size())
    if world_size <= 1:
        return indices
    if local_rows is None:
        local_rows = int(getattr(metadata, "cp_mirror_len", 0) or 0)
    cp_len = int(world_size) * int(local_rows)
    if rev.numel() == 0:
        return indices
    if cp_len < rev.numel():
        raise RuntimeError(f"Invalid CP SWA un-remap geometry: cp_len={cp_len} < rev.numel()={rev.numel()}")
    rev_l = rev.to(torch.long)
    cp_to_orig = torch.full((cp_len,), -1, device=indices.device, dtype=torch.long)
    cp_to_orig.index_copy_(0, rev_l, torch.arange(rev_l.numel(), device=indices.device, dtype=torch.long))
    cur = indices.to(torch.long) - int(count)
    is_cur = (cur >= 0) & (cur < cp_len)
    safe_cur = cur.clamp(0, cp_len - 1)
    orig_cur = cp_to_orig[safe_cur]
    restored = torch.where(
        is_cur,
        torch.where(orig_cur >= 0, orig_cur + int(count), torch.full_like(orig_cur, -1)),
        indices.to(torch.long),
    )
    return restored.to(indices.dtype)


def resolve_fused_transform(module=None):
    """Resolve fused norm/RoPE/cast/store op across DeepInfer revisions."""
    if module is None:
        from deepinfer.model_executor.layers.tilelang_ops import fused_transform as module
    for name in ("fused_norm_rope_hadamard_cast_store_kvcache", "fused_norm_rope_cast_store_kvcache"):
        fn = getattr(module, name, None)
        if fn is not None:
            return fn
    raise ImportError(
        "Installed deepinfer.model_executor.layers.tilelang_ops.fused_transform exports neither "
        "fused_norm_rope_hadamard_cast_store_kvcache nor fused_norm_rope_cast_store_kvcache."
    )


def is_fp8_dtype(dtype) -> bool:
    import torch
    return dtype.itemsize == 1 and dtype not in (torch.uint8, torch.int8, torch.bool)


def safe_index_select(tensor, dim: int, index):
    """Index-select compatible with Ascend NPU aclnnIndexSelect constraints.

    Handles:
      1) stride==0 broadcast dimension fast-path;
      2) non-zero storage_offset views (which trigger aclnnIndexSelect EZ9999);
      3) 1-byte FP8 dtypes (reinterpreted as zero-copy uint8 view for index_select).
    """
    import torch
    if tensor.ndim > dim and tensor.stride(dim) == 0:
        shape = list(tensor.shape)
        shape[dim] = index.numel()
        sl = [slice(None)] * tensor.ndim
        sl[dim] = slice(0, 1)
        return tensor[tuple(sl)].expand(*shape).clone()
    if is_npu_device(tensor) and tensor.storage_offset() != 0:
        tensor = tensor.clone()
    if is_fp8_dtype(tensor.dtype):
        return tensor.view(torch.uint8).index_select(dim, index).view(tensor.dtype)
    return tensor.index_select(dim, index)


def allow_sync():
    """Return DeepInfer's allow_cuda_sync() context manager when available, else nullcontext."""
    import contextlib
    try:
        from deepinfer.utils import allow_cuda_sync
        return allow_cuda_sync()
    except ImportError:
        return contextlib.nullcontext()


def safe_masked_fill_(tensor, mask, value):
    """In-place masked_fill_ supporting 1-byte FP8 and uint8 tensors on Ascend NPU.

    Ascend aclnnInplaceMaskedFillScalar supports DT_INT8 but not DT_UINT8 or FP8.
    """
    import torch
    if is_fp8_dtype(tensor.dtype) or (is_npu_device(tensor) and tensor.dtype == torch.uint8):
        if value == 0:
            tensor.view(torch.int8).masked_fill_(mask, 0)
            return tensor
        if tensor.dtype == torch.uint8 and isinstance(value, int) and 0 <= value <= 255:
            v_i8 = value if value < 128 else value - 256
            tensor.view(torch.int8).masked_fill_(mask, v_i8)
            return tensor
    return tensor.masked_fill_(mask, value)


def host_to_accel_tensor(data, *, device, dtype=None):
    """Transfer small host index/metadata sequence to accelerator device cleanly under sync guards."""
    import torch
    t = torch.as_tensor(data, dtype=dtype, device="cpu")
    if getattr(device, "type", str(device)) == "cpu":
        return t
    try:
        from deepinfer.utils import allow_cuda_sync
        with allow_cuda_sync():
            return t.to(device=device, non_blocking=True)
    except ImportError:
        return t.to(device=device, non_blocking=True)


def assert_device_true(condition, message: str) -> None:
    """Assert a scalar boolean tensor is true across CUDA/NPU/CPU without NPU _assert_async crashes."""
    import torch
    if is_npu_device(condition):
        if os.environ.get("REDKNOT_DEBUG_DEVICE_ASSERTS", "0").strip().lower() in ("1", "true", "yes"):
            with allow_sync():
                ok = bool(condition.all().item())
            if not ok:
                raise ValueError(message)
        return
    try:
        torch._assert_async(condition, message)
    except RuntimeError as exc:
        if condition.device.type != "cpu":
            raise
        raise ValueError(message) from exc


def use_native_cp_manager() -> bool:
    """Default to TorchCPManager (HCCL/NCCL) across accelerators unless explicitly overridden."""
    override = os.environ.get("REDKNOT_USE_NATIVE_CP_MANAGER", "").strip().lower()
    if override in ("1", "true", "yes"):
        return True
    if override in ("0", "false", "no"):
        return False
    return False


_SM90_DUAL_BANK_CACHE = None
_SM90_DYN_KERNEL = None
OPERATOR_SSOT = "redknot_attention.kernels"


def _get_sm90_dyn_dual_bank_kernel():
    """Single-Source-of-Truth SM90 dynamic zero-concat dual-bank Triton kernel.

    Delegates directly to `redknot_attention.kernels._get_triton_dual_bank_kernel` so
    the standalone Attention package and DeepInfer production workers execute the exact
    same compiled SM90 Triton kernel with zero code duplication.
    """
    global _SM90_DYN_KERNEL
    if _SM90_DYN_KERNEL is not None:
        return _SM90_DYN_KERNEL
    from pathlib import Path
    import sys

    repo_root = str(Path(__file__).resolve().parents[5])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from deepinfer.model_executor.layers.sm90.redknot_dual_bank import get_triton_dual_bank_kernel as _get_triton_dual_bank_kernel

    _SM90_DYN_KERNEL = _get_triton_dual_bank_kernel()
    return _SM90_DYN_KERNEL


def supports_sm90_dual_bank(tensor) -> bool:
    """Return True when NVIDIA SM90 Triton dual-bank sparse MLA kernel is available."""
    global _SM90_DUAL_BANK_CACHE
    if is_npu_device(tensor) or getattr(tensor.device, "type", None) != "cuda":
        return False
    if _SM90_DUAL_BANK_CACHE is None:
        try:
            import triton  # noqa: F401
            from deepinfer import PLATFORM
            _SM90_DUAL_BANK_CACHE = bool(getattr(PLATFORM, "is_sm90", False))
        except Exception:
            _SM90_DUAL_BANK_CACHE = False
    return bool(_SM90_DUAL_BANK_CACHE)


def reduce_sum_in_place(tensor, group) -> None:
    """Collectively sum disjoint rank-owned slices across the CP group (no-op for CP1)."""
    if group is None or tensor.numel() == 0:
        return
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size(group) <= 1:
        return
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)


def run_dual_bank_sparse_attention(
    q,
    swa_kv,
    swa_idx,
    global_kv,
    global_idx,
    softmax_scale: float,
    *,
    attn_sink=None,
    valid_mask=None,
    is_sparse: bool = True,
    dense_lengths=None,
    swa_idx_premasked: bool = False,
    kv_slab=None,
    global_offset: int = 0,
    swa_parts=None,
    kv_index_cache: dict | None = None,
):
    """Execute mask-free dual-bank sparse MLA attention across H800 SM90 and Ascend 950DT.

    - On NVIDIA SM90 (H800 / L20Y), dispatches DeepInfer's Triton `_sparse_attention`
      with `PAGED=False, HAS_EXTRA=True`, reading `swa_kv` and `global_kv` directly
      without concatenating 32K–64K global KV across 37 layers or offsetting indices.
    - On Ascend 950DT and other backends, dispatches `prefill_attn_varlen_sparse`
      (`flash_mla_sparse_fwd`) with exact joint softmax and single sink.
    """
    import torch

    q_bf16 = q if (q.dtype == torch.bfloat16 and q.is_contiguous()) else q.to(torch.bfloat16).contiguous()
    m, h, d = q_bf16.shape
    if m == 0:
        return q.new_empty(q.shape), "empty"

    g_bf16 = global_kv if global_kv.dtype == torch.bfloat16 else global_kv.to(torch.bfloat16)
    g_n = int(g_bf16.shape[0])
    if kv_slab is not None and swa_parts is not None and not supports_sm90_dual_bank(q_bf16):
        swa_bf16 = None
        swa_n = sum(int(p.shape[0]) for p in swa_parts)
    else:
        swa_bf16 = swa_kv if swa_kv.dtype == torch.bfloat16 else swa_kv.to(torch.bfloat16)
        swa_n = int(swa_bf16.shape[0])

    if supports_sm90_dual_bank(q_bf16) and d == 512 and (swa_n > 0 or g_n > 0):
        import triton
        dyn_kernel = _get_sm90_dyn_dual_bank_kernel()

        swa_i = swa_idx if (swa_idx.dtype == torch.int32 and swa_idx.is_contiguous()) else swa_idx.to(torch.int32).contiguous()
        g_i = global_idx if global_idx.dtype == torch.int32 else global_idx.to(torch.int32)
        if not is_sparse:
            trim = min(g_i.shape[1], max(1, g_n))
            if trim < g_i.shape[1]:
                g_i = g_i[:, :trim]
        if not g_i.is_contiguous():
            g_i = g_i.contiguous()
        extra_len = None if is_sparse else (
            dense_lengths if (dense_lengths.dtype == torch.int32 and dense_lengths.is_contiguous())
            else dense_lengths.to(torch.int32).contiguous()
        )
        if valid_mask is not None:
            pad = (~valid_mask)[:, None]
            if not swa_idx_premasked:
                swa_i = torch.where(pad, -1, swa_i).contiguous()
            g_i = torch.where(pad, -1, g_i).contiguous()
            if extra_len is not None:
                extra_len = torch.where(valid_mask, extra_len, torch.zeros_like(extra_len)).contiguous()

        out = torch.empty_like(q_bf16, memory_format=torch.contiguous_format)
        lse = torch.empty((m, h), device=q_bf16.device, dtype=torch.float32)

        if swa_n > 0 and g_n > 0:
            swa_c = swa_bf16.contiguous()
            g_c = g_bf16.contiguous()
            dyn_kernel[(m, triton.cdiv(h, 16))](
                q_bf16,
                swa_c,
                swa_i,
                None,
                g_c,
                g_i,
                extra_len,
                attn_sink,
                out,
                lse,
                int(q_bf16.stride(0)),
                int(q_bf16.stride(1)),
                int(swa_i.stride(0)),
                int(swa_i.shape[1]),
                int(swa_c.stride(0)),
                swa_n,
                int(g_i.stride(0)),
                int(g_i.shape[1]),
                int(g_c.stride(0)),
                g_n,
                float(softmax_scale),
                H=h,
                D=d,
                HAS_LENGTH=False,
                HAS_EXTRA=True,
                HAS_EXTRA_LENGTH=extra_len is not None,
                HAS_SINK=attn_sink is not None,
                num_warps=8,
            )
        elif swa_n > 0:
            swa_c = swa_bf16.contiguous()
            dyn_kernel[(m, triton.cdiv(h, 16))](
                q_bf16,
                swa_c,
                swa_i,
                None,
                None,
                None,
                None,
                attn_sink,
                out,
                lse,
                int(q_bf16.stride(0)),
                int(q_bf16.stride(1)),
                int(swa_i.stride(0)),
                int(swa_i.shape[1]),
                int(swa_c.stride(0)),
                swa_n,
                0,
                0,
                0,
                0,
                float(softmax_scale),
                H=h,
                D=d,
                HAS_LENGTH=False,
                HAS_EXTRA=False,
                HAS_EXTRA_LENGTH=False,
                HAS_SINK=attn_sink is not None,
                num_warps=8,
            )
        else:
            g_c = g_bf16.contiguous()
            dyn_kernel[(m, triton.cdiv(h, 16))](
                q_bf16,
                g_c,
                g_i,
                extra_len,
                None,
                None,
                None,
                attn_sink,
                out,
                lse,
                int(q_bf16.stride(0)),
                int(q_bf16.stride(1)),
                int(g_i.stride(0)),
                int(g_i.shape[1]),
                int(g_c.stride(0)),
                g_n,
                0,
                0,
                0,
                0,
                float(softmax_scale),
                H=h,
                D=d,
                HAS_LENGTH=extra_len is not None,
                HAS_EXTRA=False,
                HAS_EXTRA_LENGTH=False,
                HAS_SINK=attn_sink is not None,
                num_warps=8,
            )
        if valid_mask is not None:
            safe_masked_fill_(out, (~valid_mask)[:, None, None], 0)
        return out.to(q.dtype), "sm90_dual_bank_zero_concat_dyn"

    from deepinfer.model_executor.layers.attention_backend import prefill_attn_varlen_sparse

    if kv_slab is not None and swa_parts is not None and swa_n <= int(global_offset):
        cursor = 0
        for part in swa_parts:
            p_bf16 = part if part.dtype == torch.bfloat16 else part.to(torch.bfloat16)
            pn = int(p_bf16.shape[0])
            if pn > 0:
                kv_slab[cursor : cursor + pn].copy_(p_bf16)
                cursor += pn
        kv_combined = kv_slab
        g_shift_off = int(global_offset)
        backend_tag = "ascend_950dt_prealloc_slab_varlen_sparse"
    else:
        if swa_bf16 is None:
            if swa_parts and len(swa_parts) == 1:
                p0 = swa_parts[0]
                swa_bf16 = p0 if p0.dtype == torch.bfloat16 else p0.to(torch.bfloat16)
            elif swa_parts:
                swa_bf16 = torch.cat(
                    [p if p.dtype == torch.bfloat16 else p.to(torch.bfloat16) for p in swa_parts], dim=0
                )
            else:
                swa_bf16 = q_bf16.new_empty((0, 1, d))
        kv_parts = []
        if swa_n > 0:
            kv_parts.append(swa_bf16)
        if g_n > 0:
            kv_parts.append(g_bf16)
        kv_combined = (
            kv_parts[0].contiguous()
            if len(kv_parts) == 1
            else (torch.cat(kv_parts, dim=0).contiguous() if kv_parts else q_bf16.new_empty((0, 1, d)))
        )
        g_shift_off = swa_n
        backend_tag = "native_prefill_attn_varlen_sparse"

    kv_index = None
    cache_key = None
    if kv_index_cache is not None:
        cache_key = (id(swa_idx), id(global_idx), int(g_shift_off), int(g_n), bool(is_sparse), id(dense_lengths), id(valid_mask))
        cached_entry = kv_index_cache.get(cache_key)
        if cached_entry is not None and cached_entry[0] is swa_idx and cached_entry[1] is global_idx:
            kv_index = cached_entry[2]
    if kv_index is None:
        g_idx = global_idx
        if not is_sparse:
            trim = min(g_idx.shape[1], max(1, g_n))
            if trim < g_idx.shape[1]:
                g_idx = g_idx[:, :trim]
            columns = torch.arange(g_idx.shape[1], device=g_idx.device)
            g_idx = torch.where(columns[None, :] < dense_lengths[:, None], g_idx, -1)
        g_valid = (g_idx >= 0) & (g_idx < g_n)
        g_shifted = torch.where(g_valid, g_idx + g_shift_off, -1).to(torch.int32)

        swa_i = swa_idx if swa_idx.dtype == torch.int32 else swa_idx.to(torch.int32)
        if valid_mask is not None:
            pad = (~valid_mask)[:, None]
            if not swa_idx_premasked:
                swa_i = torch.where(pad, -1, swa_i)
            g_shifted = torch.where(pad, -1, g_shifted)

        kv_index = torch.cat([swa_i, g_shifted], dim=1)
        if is_npu_device(q_bf16) and kv_index.shape[1] > 0 and (kv_index.shape[1] % 64) != 0:
            pad_cols = 64 - (kv_index.shape[1] % 64)
            kv_index = torch.nn.functional.pad(kv_index, (0, pad_cols), value=-1)
        if not kv_index.is_contiguous():
            kv_index = kv_index.contiguous()
        if kv_index_cache is not None and cache_key is not None:
            kv_index_cache[cache_key] = (swa_idx, global_idx, kv_index)
    context, _ = prefill_attn_varlen_sparse(
        q_bf16,
        kv_combined,
        kv_index,
        softmax_scale,
        attn_sink=attn_sink,
    )
    if valid_mask is not None:
        safe_masked_fill_(context, (~valid_mask)[:, None, None], 0)
    return context.to(q.dtype), backend_tag


def install_sm90_paged_indexer_fix() -> dict:
    """Fix DeepInfer SM90 paged decode indexer block-table row indexing under DFlash multi-seq batches.

    DeepInfer's `fill_decode_block_tables` / `prepare_v4_decode_metadata` expands
    `block_tables` to shape `[total_q, max_num_blocks]` (one row per query token),
    whereas `query_indices` stores per-token sequence IDs (0, 1, ..., or 998244353 for
    placeholder rows). Stock `sm90/indexer.py` indexed `TABLE` by `sequence` instead of
    `row`, causing sequences >= 1 under multi-token speculative decode (`nextn > 0`) to
    read sequence 0's KV pages in sparse layers 20-39.

    This runtime fix patches `sm90.indexer` on NVIDIA SM90 workers (for both baseline
    and LegoCache arms identically, without modifying upstream read-only files) and is a
    no-op on Ascend NPU.
    """
    if is_npu_env():
        return dict(installed=False, reason="non_sm90_npu")
    try:
        from deepinfer import PLATFORM
        if not bool(getattr(PLATFORM, "is_sm90", False)):
            return dict(installed=False, reason="non_sm90_platform")
        import torch
        import triton
        import triton.language as tl
        from deepinfer.model_executor.layers.sm90 import indexer as sm90_indexer
        from deepinfer.model_executor.layers.sm90.quant import decode_e2m1, decode_ue8m0
    except Exception as exc:
        return dict(installed=False, reason=f"import_skipped:{type(exc).__name__}")

    if getattr(sm90_indexer, "_redknot_row_indexed_table_fix", False):
        return dict(installed=True, already_installed=True)

    @triton.jit
    def _row_offset_fixed(row: tl.tensor, stride):
        return row.to(tl.int64) * stride.to(tl.int64)

    @triton.jit
    def _mqa_logits_fixed(
        Q: tl.tensor,
        QS: tl.tensor,
        K: tl.tensor,
        KS: tl.tensor,
        W: tl.tensor,
        START: tl.tensor,
        END: tl.tensor,
        BLOCKS: tl.tensor,
        TABLE: tl.tensor,
        QUERY_SEQ: tl.tensor,
        OUT: tl.tensor,
        QM,
        QH,
        QSM,
        QSH,
        WM,
        KM,
        KSM,
        NK,
        WIDTH,
        OM,
        CBM,
        KB,
        TABLE_M,
        TABLE_N,
        SEQUENCES,
        H: tl.constexpr,
        NH: tl.constexpr,
        CANDIDATE: tl.constexpr,
        CBS: tl.constexpr,
        PAGED: tl.constexpr,
        PAGE: tl.constexpr,
        ROW_INDEXED_TABLE: tl.constexpr,
        BT: tl.constexpr = 64,
    ):
        row = tl.program_id(0).to(tl.int64)
        columns = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
        end = tl.load(END + row).to(tl.int64)
        start = 0 if PAGED else tl.load(START + row).to(tl.int64)
        # Causal early exit: skip entire upper-triangular column blocks without loading K/Q.
        if (not CANDIDATE) and (tl.program_id(1).to(tl.int64) * BT >= end - start):
            tl.store(OUT + row * OM + columns, float("-inf"), columns < WIDTH)
            return
        heads = tl.arange(0, NH).to(tl.int64)
        dims = tl.arange(0, 128).to(tl.int64)
        logical = columns
        valid = columns < WIDTH
        if CANDIDATE:
            candidate = tl.load(BLOCKS + row * CBM + columns // CBS, valid, -1).to(tl.int64)
            logical = candidate * CBS + columns % CBS
            valid &= candidate >= 0
        valid &= (logical >= 0) & (logical < end - start)
        if PAGED:
            sequence = tl.load(QUERY_SEQ + row).to(tl.int64)
            valid &= (sequence >= 0) & (sequence < SEQUENCES) & (logical // PAGE < TABLE_N)
            table_row = row if ROW_INDEXED_TABLE else sequence
            page = tl.load(TABLE + table_row * TABLE_M + logical // PAGE, valid, -1).to(tl.int64)
            valid &= (page >= 0) & (page < NK)
            token = logical % PAGE
            key_base = page * KB + token * 64
            scale_base = page * KB + PAGE * 64 + token * 4
            packed_k = tl.load(K + key_base[None, :] + dims[:, None] // 2, valid[None, :], 0).to(tl.uint8)
            kc = tl.load(K + scale_base[None, :] + dims[:, None] // 32, valid[None, :], 0)
        else:
            token = start + logical
            valid &= (token >= 0) & (token < NK)
            packed_k = tl.load(K + token[None, :] * KM + dims[:, None] // 2, valid[None, :], 0).to(tl.uint8)
            kp = tl.load(KS + token * KSM, valid, 0)
            kc = (kp[None, :] >> (8 * (dims[:, None] // 32))) & 255
        key = decode_e2m1((packed_k >> (4 * (dims[:, None] % 2))) & 15) * decode_ue8m0(kc)
        packed_q = tl.load(Q + row * QM + heads[:, None] * QH + dims[None, :] // 2, heads[:, None] < H, 0).to(tl.uint8)
        qp = tl.load(QS + row * QSM + heads * QSH, heads < H, 0)
        qc = (qp[:, None] >> (8 * (dims[None, :] // 32))) & 255
        query = decode_e2m1((packed_q >> (4 * (dims[None, :] % 2))) & 15) * decode_ue8m0(qc)
        scores = tl.dot(query.to(tl.bfloat16), key.to(tl.bfloat16))
        weights = tl.load(W + row * WM + heads, heads < H, 0).to(tl.float32)
        result = tl.sum(tl.maximum(scores, 0) * weights[:, None], 0)
        result = tl.where(valid, result, float("-inf"))
        tl.store(OUT + row * OM + columns, result, columns < WIDTH)

    def mqa_logits_fixed(
        q,
        kv,
        weights,
        starts,
        ends,
        max_seqlen,
        *,
        candidate_blocks=None,
        candidate_block_size=0,
        block_table=None,
        query_indices=None,
        active_columns_bound=None,
    ):
        x, xs = q
        m, h, packed_dim = x.shape
        if packed_dim != 64 or x.dtype != torch.int8 or xs.dtype != torch.int32:
            raise ValueError("SM90 indexer expects E2M1 queries of head dimension 128 with UE8M0 scales")
        paged = isinstance(kv, torch.Tensor)
        k, ks = (kv, None) if paged else kv
        if paged and (block_table is None or query_indices is None):
            raise ValueError("Paged index attention requires block tables and query-to-sequence indices")
        if not paged and starts is None:
            raise ValueError("Contiguous index attention requires sequence start offsets")
        width = max_seqlen if candidate_blocks is None else candidate_blocks.shape[1] * candidate_block_size
        launch_width = width
        if active_columns_bound is not None:
            if paged or candidate_blocks is not None:
                raise ValueError("active_columns_bound requires contiguous non-candidate KV with nonnegative starts")
            if type(active_columns_bound) is not int or not 0 <= active_columns_bound <= width:
                raise ValueError("active_columns_bound must be an integer between zero and logical width")
            if active_columns_bound < min(width, k.shape[0]):
                raise ValueError("active_columns_bound must cover at least min(logical width, loaded KV rows)")
            launch_width = active_columns_bound
        stride = triton.cdiv(width, 512) * 512
        out = torch.empty((m, stride), dtype=torch.bfloat16, device=x.device)[:, :width]
        if m == 0 or width == 0:
            return out
        if launch_width < width:
            out.fill_(float("-inf"))
        if launch_width == 0:
            return out
        xs = xs.reshape(m, h)
        row_indexed_table = bool(paged and block_table is not None and int(block_table.shape[0]) == int(m))
        _mqa_logits_fixed[(m, triton.cdiv(launch_width, 64))](
            x,
            xs,
            k,
            ks,
            weights,
            starts,
            ends,
            candidate_blocks,
            block_table,
            query_indices,
            out,
            int(x.stride(0)),
            int(x.stride(1)),
            int(xs.stride(0)),
            int(xs.stride(1)),
            int(weights.stride(0)),
            int(k.stride(0)),
            int(ks.stride(0)) if ks is not None else 0,
            int(k.shape[0]),
            int(width),
            int(out.stride(0)),
            int(candidate_blocks.stride(0)) if candidate_blocks is not None else 0,
            int(k.stride(0)),
            int(block_table.stride(0)) if paged else 0,
            int(block_table.shape[1]) if paged else 0,
            int(block_table.shape[0]) if paged else 0,
            H=int(h),
            NH=max(16, triton.next_power_of_2(h)),
            CANDIDATE=candidate_blocks is not None,
            CBS=int(candidate_block_size),
            PAGED=paged,
            PAGE=int(k.shape[1]) if paged else 1,
            ROW_INDEXED_TABLE=row_indexed_table,
            num_warps=4,
        )
        return out

    sm90_indexer._mqa_logits = _mqa_logits_fixed
    sm90_indexer.mqa_logits = mqa_logits_fixed
    sm90_indexer._redknot_row_indexed_table_fix = True
    return dict(installed=True, patch="sm90_paged_indexer_row_indexed_block_table_dynamic_shapes")


def install_sm90_dynamic_attention_fix() -> dict:
    """Replace static-constexpr shape args in SM90 `sparse_attention` with runtime scalars.

    Stock DeepInfer `sm90/attention.py` marks `TOPK`, `CAPACITY`, `ETOPK`, `ECAPACITY`,
    and strides as `tl.constexpr`, triggering ~1.7s Triton JIT recompilations whenever a
    prompt length or chunk boundary changes across L0-L2 warmup, cold donors, or baseline
    requests. Moving dynamic shapes to runtime scalars reduces JIT cache entries from
    thousands to <=6 kernels total, identically for both baseline and RedKnot-MLA arms.
    """
    if is_npu_env():
        return dict(installed=False, reason="non_sm90_npu")
    try:
        from deepinfer import PLATFORM
        if not bool(getattr(PLATFORM, "is_sm90", False)):
            return dict(installed=False, reason="non_sm90_platform")
        import torch
        import triton
        import triton.language as tl
        from deepinfer.model_executor.layers.sm90 import attention as sm90_attention
        from deepinfer.model_executor.layers.sm90.quant import decode_e2m1, decode_ue8m0
    except Exception as exc:
        return dict(installed=False, reason=f"import_skipped:{type(exc).__name__}")

    if getattr(sm90_attention, "_redknot_dynamic_shapes_fix", False):
        return dict(installed=True, already_installed=True)

    @triton.jit
    def _load_kv_dyn(
        CACHE: tl.tensor,
        slots: tl.tensor,
        dims: tl.tensor,
        valid: tl.tensor,
        BLOCK_STRIDE,
        TOKEN_STRIDE,
        PAGED: tl.constexpr,
        PAGE: tl.constexpr,
        WIDTH: tl.constexpr,
        D: tl.constexpr,
    ):
        slots = slots.to(tl.int64)
        if not PAGED:
            result = tl.load(CACHE + slots[:, None] * TOKEN_STRIDE + dims[None, :], valid[:, None], 0.0)
        else:
            base = (slots // PAGE) * BLOCK_STRIDE + (slots % PAGE) * TOKEN_STRIDE
            if WIDTH < D:
                packed = tl.load(CACHE + base[:, None] + dims[None, :] // 2, valid[:, None], 0)
                value = decode_e2m1((packed >> (4 * (dims[None, :] % 2))) & 15)
                scale = tl.load(CACHE + base[:, None] + D // 2 + dims[None, :] // 16, valid[:, None], 0)
                scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            else:
                value = tl.load(CACHE + base[:, None] + dims[None, :], valid[:, None], 0)
                value = value.to(tl.float8e4nv, bitcast=True).to(tl.float32)
                granularity: tl.constexpr = D // (WIDTH - D)
                scale = tl.load(CACHE + base[:, None] + D + dims[None, :] // granularity, valid[:, None], 0)
                scale = decode_ue8m0(scale)
            result = (value * scale).to(tl.bfloat16)
        return result

    @triton.jit
    def _sparse_attention_dyn(
        Q: tl.tensor,
        K: tl.tensor,
        IDX: tl.tensor,
        LENGTH: tl.tensor,
        EXTRA: tl.tensor,
        EXTRA_IDX: tl.tensor,
        EXTRA_LENGTH: tl.tensor,
        SINK: tl.tensor,
        OUT: tl.tensor,
        LSE: tl.tensor,
        QM,
        QH,
        IM,
        TOPK,
        KB,
        KT,
        CAPACITY,
        EIM,
        ETOPK,
        EB,
        ET,
        ECAPACITY,
        SCALE,
        H: tl.constexpr,
        D: tl.constexpr,
        HAS_LENGTH: tl.constexpr,
        PAGED: tl.constexpr,
        PAGE: tl.constexpr,
        WIDTH: tl.constexpr,
        HAS_EXTRA: tl.constexpr,
        HAS_EXTRA_LENGTH: tl.constexpr,
        EPAGE: tl.constexpr,
        EWIDTH: tl.constexpr,
        HAS_SINK: tl.constexpr,
        BH: tl.constexpr = 16,
        BT: tl.constexpr = 32,
    ):
        row = tl.program_id(0).to(tl.int64)
        heads = (tl.program_id(1) * BH + tl.arange(0, BH)).to(tl.int64)
        dims = tl.arange(0, D).to(tl.int64)
        q = tl.load(Q + row * QM + heads[:, None] * QH + dims[None, :], heads[:, None] < H, 0)
        maximum = tl.full((BH,), float("-inf"), tl.float32)
        denominator = tl.full((BH,), 0.0, tl.float32)
        numerator = tl.full((BH, D), 0.0, tl.float32)
        for source in tl.static_range(2 if HAS_EXTRA else 1):
            if source == 0:
                length = tl.minimum(tl.load(LENGTH + row), TOPK) if HAS_LENGTH else TOPK
                indices = IDX + row * IM
                cache = K
                kb = KB
                kt = KT
                capacity = CAPACITY
            else:
                length = tl.minimum(tl.load(EXTRA_LENGTH + row), ETOPK) if HAS_EXTRA_LENGTH else ETOPK
                indices = EXTRA_IDX + row * EIM
                cache = EXTRA
                kb = EB
                kt = ET
                capacity = ECAPACITY
            for block in range(tl.cdiv(length, BT)):
                offsets = block * BT + tl.arange(0, BT)
                slots = tl.load(indices + offsets, offsets < length, -1).to(tl.int64)
                valid = (offsets < length) & (slots >= 0) & (slots < capacity)
                if source == 0:
                    kv = _load_kv_dyn(cache, slots, dims, valid, kb, kt, PAGED, PAGE, WIDTH, D)
                else:
                    kv = _load_kv_dyn(cache, slots, dims, valid, kb, kt, PAGED, EPAGE, EWIDTH, D)
                logits = tl.dot(q, tl.trans(kv)) * SCALE
                logits = tl.where(valid[None, :], logits, float("-inf"))
                new_maximum = tl.maximum(maximum, tl.max(logits, 1))
                safe_maximum = tl.where(new_maximum == float("-inf"), 0.0, new_maximum)
                correction = tl.exp(maximum - safe_maximum)
                probabilities = tl.exp(logits - safe_maximum[:, None])
                denominator = denominator * correction + tl.sum(probabilities, 1)
                numerator = numerator * correction[:, None]
                numerator = tl.dot(probabilities.to(tl.bfloat16), kv, numerator)
                maximum = new_maximum
        logsum = maximum + tl.log(denominator)
        if HAS_SINK:
            sink = tl.load(SINK + heads, heads < H, float("-inf"))
            final_maximum = tl.maximum(maximum, sink)
            safe_final = tl.where(final_maximum == float("-inf"), 0.0, final_maximum)
            correction = tl.exp(maximum - safe_final)
            numerator *= correction[:, None]
            denominator = denominator * correction + tl.exp(sink - safe_final)
        result = numerator / tl.where(denominator > 0, denominator, 1.0)[:, None]
        tl.store(OUT + (row * H + heads[:, None]) * D + dims[None, :], result, heads[:, None] < H)
        tl.store(LSE + row * H + heads, tl.where(logsum == float("-inf"), float("inf"), logsum), heads < H)

    def sparse_attention_dyn(
        query: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        softmax_scale: float,
        *,
        paged: bool = False,
        attn_sink: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        extra_kv: torch.Tensor | None = None,
        extra_indices: torch.Tensor | None = None,
        extra_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, h, d = query.shape
        if query.dtype != torch.bfloat16 or d != 512 or query.stride(-1) != 1:
            raise ValueError("SM90 sparse MLA requires BF16 queries with head dimension 512")
        if indices.shape[0] != m or indices.stride(-1) != 1:
            raise ValueError("Sparse indices must have shape [queries, topk] and contiguous columns")
        if (extra_kv is None) != (extra_indices is None) or (extra_kv is not None and not paged):
            raise ValueError("Extra KV and indices must be provided together for paged attention")
        for cache in (kv, extra_kv):
            if cache is not None and paged and (cache.dtype != torch.uint8 or cache.shape[-1] not in (520, 528, 288)):
                raise ValueError("Expected a V4.1 per-32/per-64 FP8 or per-16 FP4 paged cache")
        out = torch.empty_like(query, memory_format=torch.contiguous_format)
        lse = torch.empty((m, h), device=query.device, dtype=torch.float32)
        if m == 0:
            return out, lse

        def cache_args(cache: torch.Tensor | None) -> tuple[int, int, int, int, int]:
            if cache is None:
                return 1, 0, 0, d, 0
            if paged:
                return int(cache.shape[1]), int(cache.stride(0)), int(cache.stride(1)), int(cache.shape[-1]), int(cache.shape[0] * cache.shape[1])
            return 1, 0, int(cache.stride(0)), d, int(cache.shape[0])

        page, kb, kt, width, capacity = cache_args(kv)
        epage, eb, et, ewidth, ecapacity = cache_args(extra_kv)
        _sparse_attention_dyn[(m, triton.cdiv(h, 16))](
            query,
            kv,
            indices,
            lengths,
            extra_kv,
            extra_indices,
            extra_lengths,
            attn_sink,
            out,
            lse,
            int(query.stride(0)),
            int(query.stride(1)),
            int(indices.stride(0)),
            int(indices.shape[1]),
            kb,
            kt,
            capacity,
            int(extra_indices.stride(0)) if extra_indices is not None else 0,
            int(extra_indices.shape[1]) if extra_indices is not None else 0,
            eb,
            et,
            ecapacity,
            float(softmax_scale),
            H=int(h),
            D=int(d),
            HAS_LENGTH=lengths is not None,
            PAGED=paged,
            PAGE=page,
            WIDTH=width,
            HAS_EXTRA=extra_kv is not None,
            HAS_EXTRA_LENGTH=extra_lengths is not None,
            EPAGE=epage,
            EWIDTH=ewidth,
            HAS_SINK=attn_sink is not None,
            num_warps=8,
        )
        return out, lse

    sm90_attention._sparse_attention = _sparse_attention_dyn
    sm90_attention.sparse_attention = sparse_attention_dyn
    sm90_attention._redknot_dynamic_shapes_fix = True
    return dict(installed=True, patch="sm90_sparse_attention_dynamic_shapes")


_ASCEND_L0_CP_BUCKETS = (64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192, 10240, 12288, 14336, 16384)


def _snap_ascend_cp_mirror_len(raw_len: int, max_local: int | None = None) -> int:
    if raw_len <= 0:
        return raw_len
    target = raw_len
    for b in _ASCEND_L0_CP_BUCKETS:
        if raw_len <= b:
            target = b
            break
    else:
        target = ((raw_len + 511) // 512) * 512
    if max_local is not None and max_local > 0:
        # Never pad past max_local (e.g., 8194 -> 10240 when mbt//world=8192), which
        # would exceed DeepEP-Ascend EngramBuffer num_max_engram_tokens.
        if raw_len >= max_local:
            return raw_len
        target = min(target, max_local)
    return target


def install_ascend_cp_bucket_fix(max_num_batched_tokens: int | None = None) -> dict:
    """Bucket prefill CP mirror local row counts on Ascend 950DT identically for both arms.

    DeepGEMM-Ascend (bisheng deep-jit) compiles a separate ~4.2s C++ kernel for every
    distinct M = cp_mirror_len. Snapping cp_mirror_len to a coarse 256/512-aligned bucket
    using native -1 sentinel tail slots eliminates spurious JIT recompiles when prompt
    lengths differ slightly across requests (e.g. 28032 vs 28038 tokens) on BOTH
    baseline (prefix_only) and RedKnot-MLA arms equally, without modifying upstream files.
    """
    if not is_npu_env():
        return dict(installed=False, reason="non_npu")
    if os.environ.get("REDKNOT_ASCEND_L0_BUCKETS", "").strip().lower() in ("0", "off", "false", "no"):
        return dict(installed=False, reason="disabled_by_env")
    try:
        import torch
        import torch.nn.functional as F
        from deepinfer.model_executor.input_metadata.input_metadata import InputMetadata
        from deepinfer.model_executor.parallel_utils.parallel_state import PG
    except Exception as exc:
        return dict(installed=False, reason=f"import_skipped:{type(exc).__name__}")

    if getattr(InputMetadata, "_redknot_ascend_cp_bucket_fix", False):
        return dict(installed=True, already_installed=True)

    orig_prepare = InputMetadata._prepare_for_mirror_cp

    def _pad_dim0(t, pad: int, value):
        if t is None or pad <= 0:
            return t
        pad_spec = [0] * (2 * t.ndim)
        pad_spec[-1] = pad
        return F.pad(t, tuple(pad_spec), value=value)

    def _prepare_for_mirror_cp_bucketed(self, *, block_size: int, swa_block_size: int, window_size: int) -> None:
        orig_prepare(self, block_size=block_size, swa_block_size=swa_block_size, window_size=window_size)
        world = int(PG.context_parallel_group().size())
        if world <= 1 or self.mirror_cp_index is None:
            return
        raw_len = int(self.cp_mirror_len)
        max_local = (int(max_num_batched_tokens) // world) if (max_num_batched_tokens and int(max_num_batched_tokens) > 0) else None
        bucket_len = _snap_ascend_cp_mirror_len(raw_len, max_local=max_local)
        if bucket_len <= raw_len:
            self._redknot_padded_local_width = 0
            return
        pad = bucket_len - raw_len
        rev = self.mirror_cp_reverse_index
        rev_i64 = rev.to(torch.int64)
        self.mirror_cp_reverse_index = ((rev_i64 // raw_len) * bucket_len + (rev_i64 % raw_len)).to(rev.dtype)
        self.mirror_cp_index = _pad_dim0(self.mirror_cp_index, pad, -1)
        self.valid_token_mask = _pad_dim0(self.valid_token_mask, pad, False)
        self.positions = _pad_dim0(self.positions, pad, 0)
        if getattr(self, "ks", None) is not None:
            self.ks = {k: _pad_dim0(v, pad, 0) for k, v in self.ks.items()}
        if getattr(self, "ke", None) is not None:
            self.ke = {k: _pad_dim0(v, pad, 0) for k, v in self.ke.items()}
        if getattr(self, "ngram_token_ids", None) is not None:
            self.ngram_token_ids = _pad_dim0(self.ngram_token_ids, pad, 0)
        if getattr(self, "gate_force_random_cp", None) is not None:
            self.gate_force_random_cp = _pad_dim0(self.gate_force_random_cp, pad, 0)
        self.cp_mirror_len = bucket_len
        self._redknot_padded_local_width = bucket_len

    InputMetadata._prepare_for_mirror_cp = _prepare_for_mirror_cp_bucketed
    InputMetadata._redknot_ascend_cp_bucket_fix = True
    return dict(installed=True, patch="ascend_cp_mirror_bucket_fix", max_num_batched_tokens=max_num_batched_tokens)


def query_device_telemetry() -> dict:
    """Query physical GPU/NPU memory and utilization for background telemetry."""
    if is_npu_env():
        query = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=5)
        devices = []
        lines = query.stdout.splitlines()
        cur_id = None
        for line in lines:
            m_top = re.match(r"^\|\s*(\d+)\s+([A-Za-z]\S*|\d+[A-Za-z]\S*)\s*\|", line)
            if m_top and "NPU" not in line:
                cur_id = int(m_top.group(1))
                continue
            if cur_id is not None and "/" in line:
                # Example: | 0  0 | NA | 0  0 / 0  82857 / 98304 |
                nums = re.findall(r"(\d+)\s*/\s*(\d+)", line)
                cols = [c.strip() for c in line.split("|") if c.strip()]
                util = 0
                if len(cols) >= 3:
                    m_util = re.match(r"^(\d+)", cols[2])
                    if m_util:
                        util = int(m_util.group(1))
                if nums:
                    hbm_used = int(nums[-1][0])
                    devices.append(dict(device=cur_id, memory_used_MiB=hbm_used, utilization_percent=util))
                    cur_id = None
        return dict(
            query_returncode=query.returncode,
            accelerator="ascend",
            GPUs=devices,
            scope="whole_physical_NPU_including_weights_native_pools_head_pages_context_workspace",
        )
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=3,
    )
    fields = [line.strip().split(", ") for line in query.stdout.splitlines() if line.strip()]
    return dict(
        query_returncode=query.returncode,
        accelerator="nvidia",
        GPUs=[dict(device=int(v[0]), memory_used_MiB=int(v[1]), utilization_percent=int(v[2])) for v in fields],
        scope="whole_physical_GPU_including_weights_native_pools_head_pages_context_workspace",
    )
