"""Unified Dual-Bank Sparse MLA Kernel Dispatcher (SM90 Triton, Ascend 950DT, PyTorch Exact).

Dispatches cleanly to DeepInfer native hardware backends:
  - `"triton_sm90"`  -> `deepinfer.model_executor.layers.sm90.redknot_dual_bank`
  - `"ascend_950dt"` -> `deepinfer.npu_ops.redknot_ascend_backend`
  - `"torch"`        -> exact FP32-accumulated reference implementation on CPU/GPU/NPU
"""
from __future__ import annotations

import torch


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    """Standard RMSNorm matching DeepSeek-V4.1-Flash normalization semantics."""
    orig_dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + float(eps))
    if weight is not None:
        y = y * weight.float()
    return y.to(orig_dtype)


def apply_rope_tail(
    x: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
    *,
    theta: float = 10000.0,
) -> torch.Tensor:
    """Apply rotary position embeddings to the trailing `rope_dim` channels of `x`."""
    if rope_dim <= 0:
        return x
    orig_dtype = x.dtype
    d = x.shape[-1]
    nope = x[..., : d - rope_dim]
    rope_part = x[..., d - rope_dim :].float()
    half = rope_dim // 2

    inv_freq = 1.0 / (
        float(theta) ** (torch.arange(0, rope_dim, 2, device=x.device, dtype=torch.float32) / float(rope_dim))
    )
    angles = positions.to(device=x.device, dtype=torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)
    while angles.ndim < rope_part.ndim:
        angles = angles.unsqueeze(1)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    x1 = rope_part[..., :half]
    x2 = rope_part[..., half:]
    rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(orig_dtype)
    return torch.cat([nope, rot], dim=-1)


def dual_bank_sparse_attention_torch(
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
) -> torch.Tensor:
    """Bit-exact FP32-accumulated reference dual-bank online softmax (CPU/GPU/NPU)."""
    m, h, d = q.shape
    if m == 0:
        return q.new_empty(q.shape)

    qf = q.float()
    swa_2d = swa_kv.reshape(-1, d).float() if swa_kv is not None else q.new_empty((0, d), dtype=torch.float32)
    g_2d = global_kv.reshape(-1, d).float() if global_kv is not None else q.new_empty((0, d), dtype=torch.float32)

    logits_parts: list[torch.Tensor] = []
    val_parts: list[torch.Tensor] = []

    if swa_2d.shape[0] > 0 and swa_idx is not None and swa_idx.shape[1] > 0:
        si = swa_idx.to(torch.long)
        s_valid = (si >= 0) & (si < swa_2d.shape[0])
        if valid_mask is not None:
            s_valid = s_valid & valid_mask[:, None]
        s_safe = si.clamp(0, swa_2d.shape[0] - 1)
        s_kv = swa_2d[s_safe]
        s_logits = torch.einsum("mhd,mkd->mhk", qf, s_kv) * float(softmax_scale)
        s_logits = s_logits.masked_fill(~s_valid[:, None, :], float("-inf"))
        logits_parts.append(s_logits)
        val_parts.append(s_kv)

    if g_2d.shape[0] > 0 and global_idx is not None and global_idx.shape[1] > 0:
        gi = global_idx.to(torch.long)
        if not is_sparse and dense_lengths is not None:
            cols = torch.arange(gi.shape[1], device=gi.device)
            gi = torch.where(cols[None, :] < dense_lengths[:, None], gi, torch.full_like(gi, -1))
        g_valid = (gi >= 0) & (gi < g_2d.shape[0])
        if valid_mask is not None:
            g_valid = g_valid & valid_mask[:, None]
        g_safe = gi.clamp(0, g_2d.shape[0] - 1)
        g_kv = g_2d[g_safe]
        g_logits = torch.einsum("mhd,mkd->mhk", qf, g_kv) * float(softmax_scale)
        g_logits = g_logits.masked_fill(~g_valid[:, None, :], float("-inf"))
        logits_parts.append(g_logits)
        val_parts.append(g_kv)

    if not logits_parts:
        return q.new_zeros(q.shape)

    all_logits = torch.cat(logits_parts, dim=-1)
    all_vals = torch.cat(val_parts, dim=1)

    max_l = all_logits.max(dim=-1).values
    if attn_sink is not None:
        sink = attn_sink.float().view(1, h)
        final_max = torch.maximum(max_l, sink)
    else:
        sink = None
        final_max = max_l

    safe_max = torch.where(torch.isinf(final_max), torch.zeros_like(final_max), final_max)
    probs = torch.exp(all_logits - safe_max.unsqueeze(-1))
    probs = torch.where(torch.isinf(all_logits), torch.zeros_like(probs), probs)
    denom = probs.sum(dim=-1)
    if sink is not None:
        denom = denom + torch.exp(sink - safe_max)

    num = torch.einsum("mhk,mkd->mhd", probs, all_vals)
    out = num / torch.where(denom > 0.0, denom, torch.ones_like(denom)).unsqueeze(-1)
    if valid_mask is not None:
        out = out.masked_fill((~valid_mask)[:, None, None], 0.0)
    return out.to(q.dtype)


def dual_bank_sparse_attention(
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
    backend: str = "auto",
) -> tuple[torch.Tensor, str]:
    """Dispatch dual-bank sparse MLA attention to SM90 Triton, Ascend 950DT, or exact PyTorch."""
    m, _, d = q.shape
    if m == 0:
        return q.new_empty(q.shape), "empty"

    swa_n = int(swa_kv.shape[0]) if swa_kv is not None else 0
    g_n = int(global_kv.shape[0]) if global_kv is not None else 0
    has_g = g_n > 0 and global_idx is not None and global_idx.shape[1] > 0

    if backend in ("triton_sm90", "auto") and q.device.type == "cuda":
        from deepinfer.model_executor.layers.sm90.redknot_dual_bank import (
            supports_triton_sm90,
            triton_sm90_dual_bank_sparse_attention,
        )

        if supports_triton_sm90(q) and d >= 16 and (d & (d - 1)) == 0 and (swa_n > 0 or has_g):
            return triton_sm90_dual_bank_sparse_attention(
                q, swa_kv, swa_idx, global_kv, global_idx, softmax_scale,
                attn_sink=attn_sink, valid_mask=valid_mask, is_sparse=is_sparse, dense_lengths=dense_lengths,
            )

    if backend == "ascend_950dt" or (backend == "auto" and q.device.type == "npu"):
        from deepinfer.npu_ops.redknot_ascend_backend import ascend_dual_bank_sparse_attention

        return ascend_dual_bank_sparse_attention(
            q, swa_kv, swa_idx, global_kv, global_idx, softmax_scale,
            attn_sink=attn_sink, valid_mask=valid_mask, is_sparse=is_sparse, dense_lengths=dense_lengths,
        )

    out = dual_bank_sparse_attention_torch(
        q, swa_kv, swa_idx, global_kv, global_idx, softmax_scale,
        attn_sink=attn_sink, valid_mask=valid_mask, is_sparse=is_sparse, dense_lengths=dense_lengths,
    )
    return out, "torch_exact_dual_bank"


def warmup_redknot_kernels(
    device: torch.device | str | int | None = None,
    *,
    head_num: int = 64,
    head_dim: int = 512,
    backend: str = "auto",
) -> dict[str, object]:
    """Pre-compile RedKnot-MLA kernels at worker startup (NVIDIA SM90 Triton & Huawei Ascend 950DT)."""
    if device is not None:
        dev = torch.device(device)
    elif backend == "ascend_950dt" and hasattr(torch, "npu"):
        try:
            dev = torch.device("npu", torch.npu.current_device()) if torch.npu.is_available() else torch.device("cpu")
        except Exception:
            dev = torch.device("cpu")
    elif torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    elif hasattr(torch, "npu"):
        try:
            dev = torch.device("npu", torch.npu.current_device()) if torch.npu.is_available() else torch.device("cpu")
        except Exception:
            dev = torch.device("cpu")
    else:
        dev = torch.device("cpu")

    if backend == "ascend_950dt" or dev.type == "npu":
        from deepinfer.npu_ops.redknot_ascend_backend import warmup_ascend_950dt_kernels

        return warmup_ascend_950dt_kernels(device=dev, head_num=head_num, head_dim=head_dim)

    from deepinfer.model_executor.layers.sm90.redknot_dual_bank import warmup_triton_sm90_kernels

    return warmup_triton_sm90_kernels(dev, head_num=head_num, head_dim=head_dim)
