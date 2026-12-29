"""NVIDIA SM80/SM89/SM90 Zero-Concat Dynamic Dual-Bank Sparse MLA Triton Kernel.

Native DeepInfer SM90 Layer-4 operator for RedKnot-MLA:
  - Executes a SINGLE joint online softmax across the Local SWA bank and Global C2/C1 MLA
    bank with one learnable `attn_sink`, eliminating dense `torch.cat` across all 37 deep layers.
  - Compiles <=4 dynamic Triton specializations (constant JIT footprint regardless of prompt length).
"""
from __future__ import annotations

import time
import torch

_SM90_DYN_KERNEL = None
_TRITON_AVAILABLE: bool | None = None


def supports_triton_sm90(q: torch.Tensor) -> bool:
    global _TRITON_AVAILABLE
    if q.device.type != "cuda":
        return False
    if _TRITON_AVAILABLE is None:
        try:
            import triton  # noqa: F401

            major, _ = torch.cuda.get_device_capability(q.device)
            _TRITON_AVAILABLE = major >= 8
        except Exception:
            _TRITON_AVAILABLE = False
    return bool(_TRITON_AVAILABLE)


def get_triton_dual_bank_kernel():
    """Return dynamic-shape zero-concat dual-bank sparse MLA Triton kernel."""
    global _SM90_DYN_KERNEL
    if _SM90_DYN_KERNEL is not None:
        return _SM90_DYN_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _dual_bank_sparse_attn_dyn(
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

    _SM90_DYN_KERNEL = _dual_bank_sparse_attn_dyn
    return _SM90_DYN_KERNEL


def triton_sm90_dual_bank_sparse_attention(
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
) -> tuple[torch.Tensor, str]:
    """Execute zero-concat dual-bank sparse MLA via Triton SM90 dynamic kernel."""
    import triton

    m, h, d = q.shape
    swa_n = int(swa_kv.shape[0]) if swa_kv is not None else 0
    g_n = int(global_kv.shape[0]) if global_kv is not None else 0
    has_g = g_n > 0 and global_idx is not None and global_idx.shape[1] > 0

    dyn_kernel = get_triton_dual_bank_kernel()
    q_bf16 = q.to(torch.bfloat16).contiguous()
    swa_c = swa_kv.reshape(swa_n, 1, d).to(torch.bfloat16).contiguous() if swa_n > 0 else None
    g_c = global_kv.reshape(g_n, 1, d).to(torch.bfloat16).contiguous() if has_g else None

    swa_i = swa_idx.to(torch.int32).contiguous() if (swa_n > 0 and swa_idx is not None) else None
    g_i = global_idx.to(torch.int32).contiguous() if has_g else None
    extra_len = dense_lengths.to(torch.int32).contiguous() if (has_g and not is_sparse and dense_lengths is not None) else None
    if valid_mask is not None:
        pad = (~valid_mask)[:, None]
        if swa_i is not None:
            swa_i = torch.where(pad, -1, swa_i).contiguous()
        if g_i is not None:
            g_i = torch.where(pad, -1, g_i).contiguous()
        if extra_len is not None:
            extra_len = torch.where(valid_mask, extra_len, torch.zeros_like(extra_len)).contiguous()

    sink_f32 = attn_sink.float().contiguous() if attn_sink is not None else None
    out = torch.empty_like(q_bf16)
    lse = torch.empty((m, h), device=q_bf16.device, dtype=torch.float32)
    bh = 16
    warps = 8 if d >= 256 else 4

    if swa_n > 0 and has_g:
        assert swa_c is not None and swa_i is not None and g_c is not None and g_i is not None
        dyn_kernel[(m, triton.cdiv(h, bh))](
            q_bf16, swa_c, swa_i, None, g_c, g_i, extra_len, sink_f32, out, lse,
            int(q_bf16.stride(0)), int(q_bf16.stride(1)),
            int(swa_i.stride(0)), int(swa_i.shape[1]), int(swa_c.stride(0)), swa_n,
            int(g_i.stride(0)), int(g_i.shape[1]), int(g_c.stride(0)), g_n,
            float(softmax_scale), H=h, D=d, HAS_LENGTH=False, HAS_EXTRA=True,
            HAS_EXTRA_LENGTH=extra_len is not None, HAS_SINK=sink_f32 is not None,
            BH=bh, num_warps=warps,
        )
    elif swa_n > 0:
        assert swa_c is not None and swa_i is not None
        dyn_kernel[(m, triton.cdiv(h, bh))](
            q_bf16, swa_c, swa_i, None, None, None, None, sink_f32, out, lse,
            int(q_bf16.stride(0)), int(q_bf16.stride(1)),
            int(swa_i.stride(0)), int(swa_i.shape[1]), int(swa_c.stride(0)), swa_n,
            0, 0, 0, 0,
            float(softmax_scale), H=h, D=d, HAS_LENGTH=False, HAS_EXTRA=False,
            HAS_EXTRA_LENGTH=False, HAS_SINK=sink_f32 is not None,
            BH=bh, num_warps=warps,
        )
    else:
        assert g_c is not None and g_i is not None
        dyn_kernel[(m, triton.cdiv(h, bh))](
            q_bf16, g_c, g_i, extra_len, None, None, None, sink_f32, out, lse,
            int(q_bf16.stride(0)), int(q_bf16.stride(1)),
            int(g_i.stride(0)), int(g_i.shape[1]), int(g_c.stride(0)), g_n,
            0, 0, 0, 0,
            float(softmax_scale), H=h, D=d, HAS_LENGTH=extra_len is not None, HAS_EXTRA=False,
            HAS_EXTRA_LENGTH=False, HAS_SINK=sink_f32 is not None,
            BH=bh, num_warps=warps,
        )
    if valid_mask is not None:
        out.masked_fill_((~valid_mask)[:, None, None], 0.0)
    return out.to(q.dtype), "triton_sm90_dual_bank_dyn"


def warmup_triton_sm90_kernels(
    device: torch.device,
    *,
    head_num: int = 64,
    head_dim: int = 512,
) -> dict[str, object]:
    """Pre-compile all SM90 Triton dual-bank sparse MLA specializations at worker startup."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"warmed": False, "platform": "triton_sm90", "reason": f"non_cuda_device:{device}", "specializations": 0, "wall_ms": 0.0}
    t0 = time.perf_counter()
    try:
        import triton

        dyn_kernel = get_triton_dual_bank_kernel()
        m, h, d = 3, int(head_num), int(head_dim)
        q = torch.zeros((m, h, d), device=device, dtype=torch.bfloat16)
        swa_i = torch.zeros((m, 128), device=device, dtype=torch.int32)
        g_i_sparse = torch.zeros((m, 512), device=device, dtype=torch.int32)
        out = torch.empty_like(q)
        lse = torch.empty((m, h), device=device, dtype=torch.float32)
        grid = (m, triton.cdiv(h, 16))
        scale = float(d ** -0.5)
        warps = 8 if d >= 256 else 4
        compiled = 0
        for swa_cap, g_cap in ((16, 16), (17, 19)):
            swa_c = torch.zeros((swa_cap, 1, d), device=device, dtype=torch.bfloat16)
            g_c = torch.zeros((g_cap, 1, d), device=device, dtype=torch.bfloat16)
            g_i_dense = torch.zeros((m, g_cap), device=device, dtype=torch.int32)
            extra_len = torch.full((m,), g_cap, device=device, dtype=torch.int32)
            for sink_dtype in (torch.float32, torch.bfloat16):
                sink = torch.zeros((h,), device=device, dtype=sink_dtype)
                dyn_kernel[grid](
                    q, swa_c, swa_i, None, g_c, g_i_sparse, None, sink, out, lse,
                    int(q.stride(0)), int(q.stride(1)),
                    int(swa_i.stride(0)), int(swa_i.shape[1]), int(swa_c.stride(0)), swa_cap,
                    int(g_i_sparse.stride(0)), int(g_i_sparse.shape[1]), int(g_c.stride(0)), g_cap,
                    scale, H=h, D=d, HAS_LENGTH=False, HAS_EXTRA=True, HAS_EXTRA_LENGTH=False, HAS_SINK=True, num_warps=warps,
                )
                compiled += 1
                dyn_kernel[grid](
                    q, swa_c, swa_i, None, g_c, g_i_dense, extra_len, sink, out, lse,
                    int(q.stride(0)), int(q.stride(1)),
                    int(swa_i.stride(0)), int(swa_i.shape[1]), int(swa_c.stride(0)), swa_cap,
                    int(g_i_dense.stride(0)), int(g_i_dense.shape[1]), int(g_c.stride(0)), g_cap,
                    scale, H=h, D=d, HAS_LENGTH=False, HAS_EXTRA=True, HAS_EXTRA_LENGTH=True, HAS_SINK=True, num_warps=warps,
                )
                compiled += 1
                dyn_kernel[grid](
                    q, swa_c, swa_i, None, None, None, None, sink, out, lse,
                    int(q.stride(0)), int(q.stride(1)),
                    int(swa_i.stride(0)), int(swa_i.shape[1]), int(swa_c.stride(0)), swa_cap,
                    0, 0, 0, 0,
                    scale, H=h, D=d, HAS_LENGTH=False, HAS_EXTRA=False, HAS_EXTRA_LENGTH=False, HAS_SINK=True, num_warps=warps,
                )
                compiled += 1
                dyn_kernel[grid](
                    q, g_c, g_i_dense, extra_len, None, None, None, sink, out, lse,
                    int(q.stride(0)), int(q.stride(1)),
                    int(g_i_dense.stride(0)), int(g_i_dense.shape[1]), int(g_c.stride(0)), g_cap,
                    0, 0, 0, 0,
                    scale, H=h, D=d, HAS_LENGTH=True, HAS_EXTRA=False, HAS_EXTRA_LENGTH=False, HAS_SINK=True, num_warps=warps,
                )
                compiled += 1
            dyn_kernel[grid](
                q, swa_c, swa_i, None, g_c, g_i_sparse, None, None, out, lse,
                int(q.stride(0)), int(q.stride(1)),
                int(swa_i.stride(0)), int(swa_i.shape[1]), int(swa_c.stride(0)), swa_cap,
                int(g_i_sparse.stride(0)), int(g_i_sparse.shape[1]), int(g_c.stride(0)), g_cap,
                scale, H=h, D=d, HAS_LENGTH=False, HAS_EXTRA=True, HAS_EXTRA_LENGTH=False, HAS_SINK=False, num_warps=warps,
            )
            compiled += 1
        torch.cuda.synchronize(device)
        return {"warmed": True, "platform": "triton_sm90", "device": str(device), "head_num": h, "head_dim": d, "specializations": compiled, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    except Exception as exc:
        return {"warmed": False, "platform": "triton_sm90", "device": str(device), "error": repr(exc), "specializations": 0, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


__all__ = [
    "supports_triton_sm90",
    "get_triton_dual_bank_kernel",
    "triton_sm90_dual_bank_sparse_attention",
    "warmup_triton_sm90_kernels",
]
