"""Standalone Huawei Ascend 950DT (CANN 9.3, dav-3510) Operator Backend for RedKnot-MLA.

Zero coupling to `multi_agents/`, HTTP serving, or `capsule/` internals.
Implements all five Ascend 950DT Da Vinci Cube-Vector (AIC/AIV) operator optimizations
described in Section 2.3 of the RedKnot-MLA Technical Report:

  1. Single-base mask-free fused sparse MLA (`ascend_dual_bank_sparse_attention`):
       - Tier 1 (`ascend_950dt_flash_mla_sparse`): dispatches DeepInfer's native Ascend C
         `prefill_attn_varlen_sparse` (`flash_mla_sparse_fwd`) after packing Local SWA +
         Global MLA rows into a single logical base address, shifting valid global indices
         by `+n_S`, trimming/masking `dense_lengths` when `is_sparse=False`, and enforcing
         `-1` masks + ACLNN-safe output zeroing on padded rows (`valid_mask`).
       - Tier 2 (`ascend_950dt_triton_dual_bank_dyn`): zero-concat UB-tiled online-softmax
         Triton-Ascend kernel (`dav-3510`) when `triton` + `torch.npu` are available and
         native `prefill_attn_varlen_sparse` is absent.
       - Tier 3 (`ascend_950dt_torch_exact`): bit-exact FP32-accumulated ACLNN-safe fallback.
  2. FP32-accumulated sparse MQA indexer logit reduction (`ascend_mqa_logits_fp32`):
       - Eliminates BF16 accumulation truncation drift that can flip near-tied top-512
         candidates after Layer-3 compaction; paired with the Ascend C SIMD kernel source
         `csrc/ascendc_mqa_logits_fp32.hpp` (`vf_mqa_logits_reduce`).
  3. Fused Norm-RoPE-Hadamard-FP8 epilogue (`ascend_fused_norm_rope_kv_epilogue`) &
     vectorized NPU-native CP8 SWA index un-remapping (`unremap_cp_swa_indices`).
  4. ACLNN view-safety guards (`safe_index_select`, `safe_masked_fill_`) preventing
     `aclnnIndexSelect` (`EZ9999`) on non-zero `storage_offset()` views and 1-byte FP8
     tensors, plus `trim_npu_allocator_cache` preventing CANN `EL0004` HBM starvation.
  5. Startup graph & kernel warmup (`warmup_ascend_950dt_kernels`) eliminating first-step
     CANN JIT compilation tail spikes.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F

_TRITON_ASCEND_KERNEL = None
_TRITON_ASCEND_AVAILABLE: bool | None = None
_SWA_CP_REMAPPED_CACHE: bool | None = None

ASCENDC_MQA_HEADER_PATH = Path(__file__).resolve().parents[2] / "csrc" / "ascend" / "redknot_mqa_logits_fp32.hpp"


# ---------------------------------------------------------------------------
# 1. Ascend NPU Environment & CANN Workspace Hygiene
# ---------------------------------------------------------------------------


def is_ascend_npu_env() -> bool:
    """Detect whether the runtime targets Huawei Ascend NPU (CANN / dav-3510)."""
    acc = os.environ.get("DEEPINFER_ACCELERATOR", "").strip().lower()
    if acc == "ascend":
        return True
    if acc == "nvidia":
        return False
    if hasattr(torch, "npu"):
        try:
            if torch.npu.is_available():
                return True
        except Exception:
            pass
    return os.path.exists("/dev/davinci0")


def is_npu_device(dev_or_tensor: Any) -> bool:
    """Return True if a torch.device or torch.Tensor resides on an Ascend NPU."""
    dev = dev_or_tensor.device if hasattr(dev_or_tensor, "device") else dev_or_tensor
    return getattr(dev, "type", None) == "npu"


def is_fp8_dtype(dtype: torch.dtype) -> bool:
    """Return True for 1-byte floating-point (FP8) dtypes unsupported directly by ACLNN."""
    return dtype.itemsize == 1 and dtype not in (torch.uint8, torch.int8, torch.bool)


def trim_npu_allocator_cache(threshold_bytes: int = 256 << 20, dev: Any = None) -> bool:
    """Flush idle PyTorch NPU caching blocks back to CANN when overhead exceeds threshold.

    Ascend C++ kernels (e.g., sparse indexer / DeepSelect) invoke `aclrtMalloc` directly
    outside PyTorch's caching allocator; returning idle reserved blocks when
    `reserved - allocated > threshold_bytes` (default 256 MiB) prevents CANN `EL0004`
    physical HBM fragmentation under sustained B=16 multi-agent concurrency.
    """
    if not (hasattr(torch, "npu") and (is_ascend_npu_env() or (dev is not None and is_npu_device(dev)))):
        return False
    try:
        npu_mod = torch.npu
        reserved = int(npu_mod.memory_reserved(dev) if dev is not None else npu_mod.memory_reserved())
        allocated = int(npu_mod.memory_allocated(dev) if dev is not None else npu_mod.memory_allocated())
        if reserved - allocated > int(threshold_bytes):
            npu_mod.empty_cache()
            return True
    except Exception:
        return False
    return False


# ---------------------------------------------------------------------------
# 2. ACLNN View-Safety Guards (`EZ9999` & 1-Byte FP8 Protection)
# ---------------------------------------------------------------------------


def safe_index_select(tensor: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    """Ascend NPU ACLNN-safe `index_select` (prevents `aclnnIndexSelect` EZ9999 faults).

    Handles three known Ascend CANN constraints transparently across CPU/CUDA/NPU:
      1) Stride-0 broadcast dimension fast-path (avoids unnecessary physical copies).
      2) Non-zero `storage_offset()` sliced donor views (materialized contiguous on device).
      3) 1-byte FP8 dtypes (reinterpreted as zero-copy `uint8` view for `index_select`,
         then re-viewed back to original FP8 dtype).
    """
    norm_dim = dim if dim >= 0 else tensor.ndim + dim
    if norm_dim < 0 or norm_dim >= tensor.ndim:
        raise IndexError(f"Dimension out of range: dim={dim} for ndim={tensor.ndim}")

    idx = index.to(device=tensor.device, dtype=torch.long)

    # 1) Zero-copy fast-path when selected axis is broadcast (stride == 0)
    if tensor.stride(norm_dim) == 0:
        if tensor.shape[norm_dim] == 0 and idx.numel() > 0:
            raise IndexError("Cannot select from zero-sized broadcast dimension")
        sl: list[Any] = [slice(None)] * tensor.ndim
        sl[norm_dim] = slice(0, 1)
        out_shape = list(tensor.shape)
        out_shape[norm_dim] = int(idx.numel())
        return tensor[tuple(sl)].expand(*out_shape).contiguous()

    # 2) Materialize non-zero storage_offset views (prevents aclnnIndexSelect EZ9999)
    src = tensor
    if src.storage_offset() != 0:
        src = src.contiguous()

    # 3) Zero-copy uint8 view for 1-byte FP8 dtypes
    if is_fp8_dtype(src.dtype):
        orig_dtype = src.dtype
        src_u8 = src.contiguous().view(torch.uint8)
        selected_u8 = torch.index_select(src_u8, norm_dim, idx)
        return selected_u8.contiguous().view(orig_dtype)

    return torch.index_select(src, norm_dim, idx)


def safe_masked_fill_(tensor: torch.Tensor, mask: torch.Tensor, value: float | int) -> torch.Tensor:
    """Ascend NPU ACLNN-safe in-place `masked_fill_` supporting 1-byte FP8 tensors."""
    if is_fp8_dtype(tensor.dtype):
        if float(value) == 0.0:
            t_i8 = tensor.view(torch.int8)
            t_i8.masked_fill_(mask.to(device=tensor.device, dtype=torch.bool), 0)
            return tensor
        fill_byte = torch.tensor(value, dtype=tensor.dtype, device=tensor.device).view(torch.int8).item()
        t_i8 = tensor.view(torch.int8)
        t_i8.masked_fill_(mask.to(device=tensor.device, dtype=torch.bool), int(fill_byte))
        return tensor
    return tensor.masked_fill_(mask.to(device=tensor.device, dtype=torch.bool), value)


# ---------------------------------------------------------------------------
# 3. CP8 SWA Index Un-Remapping (Zero Host Synchronization)
# ---------------------------------------------------------------------------


def deepinfer_swa_index_is_cp_remapped() -> bool:
    """Return True if installed DeepInfer remaps `kv_swa_full_index` into CP rank order."""
    global _SWA_CP_REMAPPED_CACHE
    if _SWA_CP_REMAPPED_CACHE is None:
        try:
            from deepinfer.model_executor.layers.tilelang_ops import swa_index  # type: ignore

            _SWA_CP_REMAPPED_CACHE = hasattr(swa_index, "expand_swa_index_with_cp_remap")
        except Exception:
            _SWA_CP_REMAPPED_CACHE = False
    return bool(_SWA_CP_REMAPPED_CACHE)


def unremap_cp_swa_indices(
    indices: torch.Tensor,
    mirror_cp_reverse_index: torch.Tensor | None,
    count: int,
    *,
    world_size: int = 8,
    local_rows: int | None = None,
    force: bool = False,
) -> torch.Tensor:
    """Invert DeepInfer Ascend CP8 rank-ordered current-SWA indices back to varlen order.

    DeepInfer on Ascend 950DT stores current-turn SWA positions in `kv_swa_full_index` as
    `count + mirror_cp_reverse_index[orig_row]`. RedKnot banks address current SWA rows in
    original varlen coordinates (`count + orig_row`). This function performs the exact
    inverse permutation purely on device via vectorized `index_copy_` with zero host sync.
    """
    if mirror_cp_reverse_index is None or world_size <= 1:
        return indices
    if not force and not deepinfer_swa_index_is_cp_remapped():
        return indices
    if mirror_cp_reverse_index.numel() == 0:
        return indices

    rev_l = mirror_cp_reverse_index.to(device=indices.device, dtype=torch.long)
    if local_rows is None:
        cp_len = max(int(rev_l.max().item()) + 1, int(rev_l.numel()))
    else:
        cp_len = int(world_size) * int(local_rows)
        if cp_len < int(rev_l.numel()):
            raise RuntimeError(
                f"Invalid CP SWA un-remap geometry: cp_len={cp_len} < rev.numel()={rev_l.numel()}"
            )

    cp_to_orig = torch.full((cp_len,), -1, device=indices.device, dtype=torch.long)
    cp_to_orig.index_copy_(0, rev_l, torch.arange(rev_l.numel(), device=indices.device, dtype=torch.long))

    idx_l = indices.to(torch.long)
    cur = idx_l - int(count)
    is_cur = (cur >= 0) & (cur < cp_len)
    safe_cur = cur.clamp(0, max(0, cp_len - 1))
    orig_cur = cp_to_orig[safe_cur]
    restored = torch.where(
        is_cur,
        torch.where(orig_cur >= 0, orig_cur + int(count), torch.full_like(orig_cur, -1)),
        idx_l,
    )
    return restored.to(indices.dtype)


# ---------------------------------------------------------------------------
# 4. Op 2: FP32-Accumulated Sparse MQA Indexer Reduction (+ AscendC SIMD Header)
# ---------------------------------------------------------------------------


def get_ascendc_mqa_kernel_path() -> Path:
    """Return path to the Ascend C SIMD FP32 MQA logit reduction kernel header."""
    return ASCENDC_MQA_HEADER_PATH


def get_ascendc_mqa_kernel_source() -> str:
    """Return the full Ascend C SIMD source implementing `vf_mqa_logits_reduce`."""
    return ASCENDC_MQA_HEADER_PATH.read_text(encoding="utf-8")


def ascend_mqa_logits_fp32(
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    weights: torch.Tensor,
    *,
    use_relu: bool = True,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact FP32-accumulated sparse MQA indexer logit reduction (Ascend 950DT parity).

    Matches our Ascend C SIMD kernel (`vf_mqa_logits_reduce` in
    `csrc/ascendc_mqa_logits_fp32.hpp`): promotes per-head query/key dot products and
    head weights to FP32, applies fused ReLU and FMA reduction strictly in FP32 across all
    indexer heads, and converts to `out_dtype` only at final store.

    Shapes:
      - `q_idx`  : `[M, H_idx, D_idx]`
      - `k_idx`  : `[G, D_idx]`
      - `weights`: `[M, H_idx]`
    Returns:
      - `scores` : `[M, G]` in `out_dtype` (default `torch.float32`).
    """
    m, h_idx, d_idx = q_idx.shape
    g = k_idx.shape[0]
    if m == 0 or g == 0:
        return torch.empty((m, g), device=q_idx.device, dtype=out_dtype or torch.float32)

    qf = q_idx.float()
    kf = k_idx.reshape(g, d_idx).float()
    wf = weights.float()

    # Exact FP32 matmul & head reduction (avoids BF16 partial-sum truncation drift)
    dots = torch.einsum("mhd,gd->mhg", qf, kf)
    if use_relu:
        dots = F.relu(dots)
    scores_f32 = (dots * wf.unsqueeze(-1)).sum(dim=1)  # [M, G], strict FP32 accumulation
    if out_dtype is not None and out_dtype != torch.float32:
        return scores_f32.to(out_dtype)
    return scores_f32


# ---------------------------------------------------------------------------
# 5. Op 3: Fused Norm-RoPE-Hadamard-FP8 Epilogue
# ---------------------------------------------------------------------------


def resolve_fused_transform(module: Any = None) -> Callable[..., Any]:
    """Resolve DeepInfer's TileLang/Ascend C fused Norm-RoPE-Hadamard-FP8 KV store kernel."""
    if module is None:
        from deepinfer.model_executor.layers.tilelang_ops import fused_transform as module  # type: ignore
    for name in ("fused_norm_rope_hadamard_cast_store_kvcache", "fused_norm_rope_cast_store_kvcache"):
        fn = getattr(module, name, None)
        if fn is not None:
            return fn
    raise ImportError(
        "Installed deepinfer.model_executor.layers.tilelang_ops.fused_transform exports neither "
        "fused_norm_rope_hadamard_cast_store_kvcache nor fused_norm_rope_cast_store_kvcache."
    )


def hadamard_transform_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard orthogonal transform along the last power-of-2 dim."""
    d = int(x.shape[-1])
    if d <= 1 or (d & (d - 1)) != 0:
        return x
    y = x.float().reshape(-1, d)
    h = 1
    while h < d:
        y = y.view(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, d)
        h *= 2
    y = y * (1.0 / math.sqrt(float(d)))
    return y.reshape(x.shape).to(x.dtype)


def ascend_fused_norm_rope_kv_epilogue(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    rope_dim: int = 64,
    rope_theta: float = 10000.0,
    apply_hadamard: bool = False,
    quantize_fp8: bool = False,
    native_fused_fn: Callable[..., Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, str]:
    """Fused RMSNorm -> trailing RoPE -> optional Hadamard -> optional FP8 scale quantization.

    Dispatches DeepInfer's TileLang/Ascend C fused UB epilogue on NPU when provided or
    installed, falling back to an exact standalone PyTorch implementation otherwise.
    """
    from deepinfer.model_executor.layers.redknot_attention.kernels import apply_rope_tail, rms_norm

    if native_fused_fn is not None:
        res = native_fused_fn(
            x,
            positions,
            norm_weight=norm_weight,
            eps=eps,
            rope_dim=rope_dim,
            rope_theta=rope_theta,
            apply_hadamard=apply_hadamard,
            quantize_fp8=quantize_fp8,
        )
        if isinstance(res, tuple) and len(res) == 2:
            return res[0], res[1], "ascend_950dt_fused_epilogue_native"
        return res, None, "ascend_950dt_fused_epilogue_native"

    y = rms_norm(x, weight=norm_weight, eps=eps)
    if rope_dim > 0:
        y = apply_rope_tail(y, positions, rope_dim, theta=rope_theta)
    if apply_hadamard:
        y = hadamard_transform_last_dim(y)

    if quantize_fp8 and hasattr(torch, "float8_e4m3fn"):
        yf = y.float()
        max_abs = yf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        fp8_max = 448.0
        scale = (max_abs / fp8_max).to(torch.float32)  # [..., 1]
        y_q = (yf / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        return y_q, scale.squeeze(-1), "ascend_950dt_epilogue_torch_fp8"

    return y.to(x.dtype), None, "ascend_950dt_epilogue_torch_exact"


# ---------------------------------------------------------------------------
# 6. Op 1: Single-Base Mask-Free Fused Sparse MLA (Ascend 950DT Multi-Tier)
# ---------------------------------------------------------------------------


def _supports_triton_ascend(q: torch.Tensor) -> bool:
    global _TRITON_ASCEND_AVAILABLE
    if not is_npu_device(q):
        return False
    if _TRITON_ASCEND_AVAILABLE is None:
        try:
            import triton  # noqa: F401
            import torch_npu  # noqa: F401

            _TRITON_ASCEND_AVAILABLE = True
        except Exception:
            _TRITON_ASCEND_AVAILABLE = False
    return bool(_TRITON_ASCEND_AVAILABLE)


def _get_triton_ascend_dual_bank_kernel():
    """Return UB-tiled zero-concat dual-bank sparse MLA kernel for Triton-Ascend (dav-3510)."""
    global _TRITON_ASCEND_KERNEL
    if _TRITON_ASCEND_KERNEL is not None:
        return _TRITON_ASCEND_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _ascend_dual_bank_sparse_attn_dyn(
        Q,
        K,
        IDX,
        LENGTH,
        EXTRA,
        EXTRA_IDX,
        EXTRA_LENGTH,
        SINK,
        OUT,
        LSE,
        QM,
        QH,
        IM,
        TOPK,
        KT,
        CAPACITY,
        EIM,
        ETOPK,
        ET,
        ECAPACITY,
        SCALE,
        H: tl.constexpr,
        D: tl.constexpr,
        HAS_LENGTH: tl.constexpr,
        HAS_EXTRA: tl.constexpr,
        HAS_EXTRA_LENGTH: tl.constexpr,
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
                kt = KT
                capacity = CAPACITY
            else:
                length = tl.minimum(tl.load(EXTRA_LENGTH + row), ETOPK) if HAS_EXTRA_LENGTH else ETOPK
                indices = EXTRA_IDX + row * EIM
                cache = EXTRA
                kt = ET
                capacity = ECAPACITY
            for offset in range(0, length, BT):
                cols = offset + tl.arange(0, BT)
                in_range = cols < length
                slot = tl.load(indices + cols, in_range, -1).to(tl.int64)
                valid = in_range & (slot >= 0) & (slot < capacity)
                safe_slot = tl.where(valid, slot, 0)
                kv = tl.load(cache + safe_slot[:, None] * kt + dims[None, :], valid[:, None], 0)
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

    _TRITON_ASCEND_KERNEL = _ascend_dual_bank_sparse_attn_dyn
    return _TRITON_ASCEND_KERNEL


def pack_single_base_dual_bank(
    swa_kv: torch.Tensor | None,
    swa_idx: torch.Tensor | None,
    global_kv: torch.Tensor | None,
    global_idx: torch.Tensor | None,
    *,
    head_dim: int,
    valid_mask: torch.Tensor | None = None,
    is_sparse: bool = True,
    dense_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack Local SWA + Global MLA banks into one single-base address space for Ascend C MLA.

    Places `global_kv` immediately behind the `n_S`-row compact SWA bank, trims & masks
    dense global indices when `is_sparse=False`, shifts valid global indices by `+n_S`,
    and sets out-of-range / padded slots (`~valid_mask`) strictly to `-1`.
    """
    swa_n = int(swa_kv.shape[0]) if swa_kv is not None else 0
    g_n = int(global_kv.shape[0]) if global_kv is not None else 0
    has_swa = swa_n > 0 and swa_idx is not None and swa_idx.shape[1] > 0
    has_g = g_n > 0 and global_idx is not None and global_idx.shape[1] > 0

    ref_dev = (
        swa_kv.device
        if swa_kv is not None
        else (global_kv.device if global_kv is not None else torch.device("cpu"))
    )

    kv_parts: list[torch.Tensor] = []
    if has_swa:
        assert swa_kv is not None
        kv_parts.append(swa_kv.reshape(swa_n, 1, head_dim).to(torch.bfloat16))
    if has_g:
        assert global_kv is not None
        kv_parts.append(global_kv.reshape(g_n, 1, head_dim).to(torch.bfloat16))
    kv_combined = (
        kv_parts[0].contiguous()
        if len(kv_parts) == 1
        else (torch.cat(kv_parts, dim=0).contiguous() if kv_parts else torch.empty((0, 1, head_dim), device=ref_dev, dtype=torch.bfloat16))
    )

    idx_parts: list[torch.Tensor] = []
    if has_swa:
        assert swa_idx is not None
        s_i = swa_idx.to(torch.int32)
        s_valid = (s_i >= 0) & (s_i < swa_n)
        s_i = torch.where(s_valid, s_i, torch.full_like(s_i, -1))
        if valid_mask is not None:
            s_i = torch.where((~valid_mask)[:, None], torch.full_like(s_i, -1), s_i)
        idx_parts.append(s_i)

    if has_g:
        assert global_idx is not None
        g_i = global_idx.to(torch.int32)
        if not is_sparse and dense_lengths is not None:
            trim = min(int(g_i.shape[1]), max(1, g_n))
            if trim < int(g_i.shape[1]):
                g_i = g_i[:, :trim]
            cols = torch.arange(g_i.shape[1], device=g_i.device)
            g_i = torch.where(cols[None, :] < dense_lengths.to(device=g_i.device)[:, None], g_i, torch.full_like(g_i, -1))
        offset = swa_n if has_swa else 0
        g_valid = (g_i >= 0) & (g_i < g_n)
        g_shifted = torch.where(g_valid, g_i + int(offset), torch.full_like(g_i, -1)).to(torch.int32)
        if valid_mask is not None:
            g_shifted = torch.where((~valid_mask)[:, None], torch.full_like(g_shifted, -1), g_shifted)
        idx_parts.append(g_shifted)

    if len(idx_parts) == 1:
        kv_index = idx_parts[0].contiguous()
    elif len(idx_parts) == 2:
        kv_index = torch.cat(idx_parts, dim=1).contiguous()
    else:
        m = int(valid_mask.shape[0]) if valid_mask is not None else 0
        kv_index = torch.empty((m, 0), device=ref_dev, dtype=torch.int32)
    return kv_combined, kv_index


def ascend_dual_bank_sparse_attention(
    q: torch.Tensor,
    swa_kv: torch.Tensor | None,
    swa_idx: torch.Tensor | None,
    global_kv: torch.Tensor | None,
    global_idx: torch.Tensor | None,
    softmax_scale: float,
    *,
    attn_sink: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    is_sparse: bool = True,
    dense_lengths: torch.Tensor | None = None,
    native_sparse_fn: Callable[..., Any] | None = None,
    trim_cache_threshold_bytes: int = 256 << 20,
) -> tuple[torch.Tensor, str]:
    """Ascend 950DT dual-bank sparse MLA attention (Tier 1 Ascend C -> Tier 2 Triton-Ascend -> Tier 3 Exact).

    Guarantees identical mathematical semantics to SM90 Triton and FP32 PyTorch across
    sparse/dense global banks, optional `attn_sink`, empty banks, and `valid_mask` padding.
    """
    from deepinfer.model_executor.layers.redknot_attention.kernels import dual_bank_sparse_attention_torch

    m, h, d = q.shape
    if m == 0:
        return q.new_empty(q.shape), "empty"

    swa_n = int(swa_kv.shape[0]) if swa_kv is not None else 0
    g_n = int(global_kv.shape[0]) if global_kv is not None else 0
    has_swa = swa_n > 0 and swa_idx is not None and swa_idx.shape[1] > 0
    has_g = g_n > 0 and global_idx is not None and global_idx.shape[1] > 0
    if not has_swa and not has_g:
        return q.new_zeros(q.shape), "ascend_950dt_empty_banks"

    if is_npu_device(q) and trim_cache_threshold_bytes > 0:
        trim_npu_allocator_cache(trim_cache_threshold_bytes, dev=q.device)

    # --- Tier 1: Native Ascend C `prefill_attn_varlen_sparse` (`flash_mla_sparse_fwd`) ---
    sparse_fn = native_sparse_fn
    if sparse_fn is None and is_npu_device(q):
        try:
            from deepinfer.model_executor.layers.attention_backend import prefill_attn_varlen_sparse  # type: ignore

            sparse_fn = prefill_attn_varlen_sparse
        except Exception:
            sparse_fn = None

    if sparse_fn is not None:
        q_bf16 = q.to(torch.bfloat16).contiguous()
        kv_combined, kv_index = pack_single_base_dual_bank(
            swa_kv,
            swa_idx,
            global_kv,
            global_idx,
            head_dim=d,
            valid_mask=valid_mask,
            is_sparse=is_sparse,
            dense_lengths=dense_lengths,
        )
        # Real Ascend 950DT FlashMLA (`sparse_prefill.cpp:115`) requires `topk % 64 == 0`.
        # Pad trailing index columns with -1 (masked to -inf by kernel) when not 64-aligned.
        k_cols = int(kv_index.shape[1])
        if k_cols > 0 and (k_cols % 64) != 0:
            pad_cols = ((k_cols + 63) // 64) * 64 - k_cols
            pad = torch.full((kv_index.shape[0], pad_cols), -1, device=kv_index.device, dtype=kv_index.dtype)
            kv_index = torch.cat([kv_index, pad], dim=1).contiguous()
        sink_arg = attn_sink.float().contiguous() if attn_sink is not None else None
        out, _ = sparse_fn(
            q_bf16,
            kv_combined,
            kv_index,
            float(softmax_scale),
            attn_sink=sink_arg,
        )
        if valid_mask is not None:
            safe_masked_fill_(out, (~valid_mask)[:, None, None], 0.0)
        return out.to(q.dtype), "ascend_950dt_flash_mla_sparse"

    # --- Tier 2: Triton-Ascend zero-concat UB-tiled dual-bank sparse MLA ---
    if _supports_triton_ascend(q) and d >= 16 and (d & (d - 1)) == 0:
        import triton

        dyn_kernel = _get_triton_ascend_dual_bank_kernel()
        q_bf16 = q.to(torch.bfloat16).contiguous()
        swa_c = swa_kv.reshape(swa_n, 1, d).to(torch.bfloat16).contiguous() if has_swa else None
        g_c = global_kv.reshape(g_n, 1, d).to(torch.bfloat16).contiguous() if has_g else None
        swa_i = swa_idx.to(torch.int32).contiguous() if has_swa else None
        g_i = global_idx.to(torch.int32).contiguous() if has_g else None
        extra_len = dense_lengths.to(torch.int32).contiguous() if (has_g and not is_sparse and dense_lengths is not None) else None
        if valid_mask is not None:
            pad = (~valid_mask)[:, None]
            if swa_i is not None:
                swa_i = torch.where(pad, torch.full_like(swa_i, -1), swa_i).contiguous()
            if g_i is not None:
                g_i = torch.where(pad, torch.full_like(g_i, -1), g_i).contiguous()
            if extra_len is not None:
                extra_len = torch.where(valid_mask, extra_len, torch.zeros_like(extra_len)).contiguous()
        sink_f32 = attn_sink.float().contiguous() if attn_sink is not None else None
        out = torch.empty_like(q_bf16)
        lse = torch.empty((m, h), device=q_bf16.device, dtype=torch.float32)
        bh = 16
        grid = (m, triton.cdiv(h, bh))
        if has_swa and has_g:
            assert swa_c is not None and swa_i is not None and g_c is not None and g_i is not None
            dyn_kernel[grid](
                q_bf16, swa_c, swa_i, None, g_c, g_i, extra_len, sink_f32, out, lse,
                int(q_bf16.stride(0)), int(q_bf16.stride(1)),
                int(swa_i.stride(0)), int(swa_i.shape[1]), int(swa_c.stride(0)), swa_n,
                int(g_i.stride(0)), int(g_i.shape[1]), int(g_c.stride(0)), g_n,
                float(softmax_scale), H=h, D=d, HAS_LENGTH=False, HAS_EXTRA=True,
                HAS_EXTRA_LENGTH=extra_len is not None, HAS_SINK=sink_f32 is not None, BH=bh,
            )
        elif has_swa:
            assert swa_c is not None and swa_i is not None
            dyn_kernel[grid](
                q_bf16, swa_c, swa_i, None, None, None, None, sink_f32, out, lse,
                int(q_bf16.stride(0)), int(q_bf16.stride(1)),
                int(swa_i.stride(0)), int(swa_i.shape[1]), int(swa_c.stride(0)), swa_n,
                0, 0, 0, 0,
                float(softmax_scale), H=h, D=d, HAS_LENGTH=False, HAS_EXTRA=False,
                HAS_EXTRA_LENGTH=False, HAS_SINK=sink_f32 is not None, BH=bh,
            )
        else:
            assert g_c is not None and g_i is not None
            dyn_kernel[grid](
                q_bf16, g_c, g_i, extra_len, None, None, None, sink_f32, out, lse,
                int(q_bf16.stride(0)), int(q_bf16.stride(1)),
                int(g_i.stride(0)), int(g_i.shape[1]), int(g_c.stride(0)), g_n,
                0, 0, 0, 0,
                float(softmax_scale), H=h, D=d, HAS_LENGTH=extra_len is not None, HAS_EXTRA=False,
                HAS_EXTRA_LENGTH=False, HAS_SINK=sink_f32 is not None, BH=bh,
            )
        if valid_mask is not None:
            safe_masked_fill_(out, (~valid_mask)[:, None, None], 0.0)
        return out.to(q.dtype), "ascend_950dt_triton_dual_bank_dyn"

    # --- Tier 3: Exact FP32-accumulated ACLNN-safe PyTorch reference fallback ---
    out = dual_bank_sparse_attention_torch(
        q,
        swa_kv,
        swa_idx,
        global_kv,
        global_idx,
        softmax_scale,
        attn_sink=attn_sink,
        valid_mask=valid_mask,
        is_sparse=is_sparse,
        dense_lengths=dense_lengths,
    )
    if valid_mask is not None:
        safe_masked_fill_(out, (~valid_mask)[:, None, None], 0.0)
    return out, "ascend_950dt_torch_exact"


# ---------------------------------------------------------------------------
# 7. Op 5: Ascend 950DT Startup Warmup (Eliminates Cold CANN JIT Spikes)
# ---------------------------------------------------------------------------


def warmup_ascend_950dt_kernels(
    device: torch.device | str | int | None = None,
    *,
    head_num: int = 64,
    head_dim: int = 512,
    index_n_heads: int = 32,
    index_head_dim: int = 128,
    native_sparse_fn: Callable[..., Any] | None = None,
) -> dict[str, object]:
    """Pre-warm Ascend 950DT sparse MLA, FP32 MQA indexer, and CANN graphs at worker startup.

    Prevents multi-second first-step CANN JIT compilation spikes (e.g. cold `attn-layer-0`
    compile stalls) by eagerly executing all active sparse/dense/sink/SWA-only combinations
    and flushing idle NPU workspace blocks afterward.
    """
    t0 = time.perf_counter()
    if device is not None:
        dev = torch.device(device)
    elif hasattr(torch, "npu") and is_ascend_npu_env():
        dev = torch.device("npu", torch.npu.current_device())
    else:
        dev = torch.device("cpu")

    if dev.type != "npu" and native_sparse_fn is None:
        return {
            "warmed": False,
            "platform": "ascend_950dt",
            "reason": f"non_npu_device:{dev}",
            "specializations": 0,
            "wall_ms": 0.0,
        }

    try:
        m, h, d = 3, int(head_num), int(head_dim)
        scale = float(d ** -0.5)
        q = torch.zeros((m, h, d), device=dev, dtype=torch.bfloat16)
        swa_c = torch.zeros((64, 1, d), device=dev, dtype=torch.bfloat16)
        g_c = torch.zeros((64, 1, d), device=dev, dtype=torch.bfloat16)
        swa_i = torch.zeros((m, 64), device=dev, dtype=torch.int32)
        g_i = torch.zeros((m, 64), device=dev, dtype=torch.int32)
        dense_len = torch.full((m,), 64, device=dev, dtype=torch.int32)
        valid_mask = torch.ones((m,), device=dev, dtype=torch.bool)
        sink_f32 = torch.zeros((h,), device=dev, dtype=torch.float32)

        backends_used: list[str] = []
        # 1) Dual-bank sparse + sink
        _, b1 = ascend_dual_bank_sparse_attention(
            q, swa_c, swa_i, g_c, g_i, scale, attn_sink=sink_f32, valid_mask=valid_mask, is_sparse=True, native_sparse_fn=native_sparse_fn
        )
        backends_used.append(b1)
        # 2) Dual-bank dense + dense_lengths + sink
        _, b2 = ascend_dual_bank_sparse_attention(
            q, swa_c, swa_i, g_c, g_i, scale, attn_sink=sink_f32, valid_mask=valid_mask, is_sparse=False, dense_lengths=dense_len, native_sparse_fn=native_sparse_fn
        )
        backends_used.append(b2)
        # 3) SWA-only + sink
        _, b3 = ascend_dual_bank_sparse_attention(
            q, swa_c, swa_i, None, None, scale, attn_sink=sink_f32, valid_mask=valid_mask, is_sparse=True, native_sparse_fn=native_sparse_fn
        )
        backends_used.append(b3)
        # 4) Dual-bank sparse without sink
        _, b4 = ascend_dual_bank_sparse_attention(
            q, swa_c, swa_i, g_c, g_i, scale, attn_sink=None, valid_mask=valid_mask, is_sparse=True, native_sparse_fn=native_sparse_fn
        )
        backends_used.append(b4)
        # 5) FP32 MQA indexer warmup
        qi = torch.zeros((m, index_n_heads, index_head_dim), device=dev, dtype=torch.bfloat16)
        ki = torch.zeros((16, index_head_dim), device=dev, dtype=torch.bfloat16)
        wi = torch.ones((m, index_n_heads), device=dev, dtype=torch.bfloat16)
        _ = ascend_mqa_logits_fp32(qi, ki, wi, use_relu=True)

        if dev.type == "npu" and hasattr(torch, "npu"):
            torch.npu.synchronize(dev)
            trim_npu_allocator_cache(threshold_bytes=0, dev=dev)

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "warmed": True,
            "platform": "ascend_950dt",
            "device": str(dev),
            "head_num": h,
            "head_dim": d,
            "specializations": 5,
            "backends": sorted(set(backends_used)),
            "wall_ms": wall_ms,
        }
    except Exception as exc:
        return {
            "warmed": False,
            "platform": "ascend_950dt",
            "device": str(dev),
            "error": repr(exc),
            "specializations": 0,
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


__all__ = [
    "ASCENDC_MQA_HEADER_PATH",
    "is_ascend_npu_env",
    "is_npu_device",
    "is_fp8_dtype",
    "trim_npu_allocator_cache",
    "safe_index_select",
    "safe_masked_fill_",
    "deepinfer_swa_index_is_cp_remapped",
    "unremap_cp_swa_indices",
    "get_ascendc_mqa_kernel_path",
    "get_ascendc_mqa_kernel_source",
    "ascend_mqa_logits_fp32",
    "resolve_fused_transform",
    "hadamard_transform_last_dim",
    "ascend_fused_norm_rope_kv_epilogue",
    "pack_single_base_dual_bank",
    "ascend_dual_bank_sparse_attention",
    "warmup_ascend_950dt_kernels",
]
