"""Stateless Layer-3 Row Compaction & Rademacher JL-Sketch Divergence Scoring.

Implements Technical Report Section 2.2 (Eq. 4) bit-for-bit identically to the
DeepInfer production prefill worker:
  1. Deterministic 64-D Rademacher JL sketch (Knuth multiplicative hash signs) at L2 exit.
  2. Relative L2 divergence per interior token and 256-row block score:
         delta_p = ||h_tgt - h_don||_2 / max(||h_don||_2, 1e-5)
         s_b     = mean_{p in b}(delta_p) + 0.5 * max_{p in b}(delta_p)
  3. Symmetric 128-token head/tail boundary guards + top-6% divergent blocks +
     decode-ring tail guard (128 tokens) + profitability gate (D >= 256 and D/Q >= 20%).
"""
from __future__ import annotations

import math
from typing import Any

import torch

from .config import RedKnotConfig
from .protocol import CompactionPlan, DonorKVView, ReuseSpan

_JL_SIGN_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def rademacher_jl_signs(dim: int, device: torch.device) -> torch.Tensor:
    """Deterministic Rademacher +/-1 signs via Knuth multiplicative hash."""
    key = (int(dim), str(device))
    cached = _JL_SIGN_CACHE.get(key)
    if cached is not None:
        return cached
    vals = [1.0 if (((i * 2654435761) >> 16) & 1) == 0 else -1.0 for i in range(int(dim))]
    signs = torch.tensor(vals, dtype=torch.float32, device=device)
    _JL_SIGN_CACHE[key] = signs
    return signs


def compute_jl_sketch(hidden: torch.Tensor, sketch_dim: int = 64) -> torch.Tensor:
    """Project `[N, D]` L2-exit hidden states into compact `[N, sketch_dim]` BF16 JL sketches."""
    if hidden.ndim != 2:
        raise ValueError(f"Expected 2D hidden tensor [N, D], got shape {tuple(hidden.shape)}")
    n, d = hidden.shape
    k = int(sketch_dim)
    if n == 0:
        return hidden.new_empty((0, k), dtype=torch.bfloat16)
    src = hidden.float()
    if d >= k:
        group = d // k
        usable = group * k
        signs = rademacher_jl_signs(usable, src.device)
        proj = (src[:, :usable] * signs).reshape(n, k, group).sum(dim=-1) * (1.0 / math.sqrt(group))
    else:
        pad = src.new_zeros((n, k - d))
        proj = torch.cat([src, pad], dim=-1)
    return proj.to(torch.bfloat16).contiguous()


def score_span_divergence(
    tgt_sketch: torch.Tensor,
    donor_sketch: torch.Tensor,
    *,
    block_size: int = 256,
    select_ratio: float = 0.06,
    block_threshold: float = 0.0,
    align_multiple: int = 8,
) -> tuple[list[int], dict[str, Any]]:
    """Score interior rows via Eq. (4) and return relative interior indices to retain."""
    n = int(tgt_sketch.shape[0])
    if n == 0 or (select_ratio <= 0.0 and block_threshold <= 0.0):
        return [], {"interior_rows": n, "selected_blocks": 0, "med_div": 0.0, "max_div": 0.0}

    tgt_f = tgt_sketch.float()
    don_f = donor_sketch.float()
    diff_norm = torch.linalg.vector_norm(tgt_f - don_f, dim=-1)
    don_norm = torch.linalg.vector_norm(don_f, dim=-1).clamp_min(1e-5)
    rel_div = (diff_norm / don_norm).detach().cpu().tolist()

    sorted_div = sorted(rel_div)
    med_div = sorted_div[len(sorted_div) // 2]
    p90_div = sorted_div[min(len(sorted_div) - 1, int(0.90 * len(sorted_div)))]
    max_div = sorted_div[-1]

    # Partition [0, n) into blocks aligned to `align_multiple` (8 covers both C2 r=2 & L20 candidate blocks)
    bsz = max(align_multiple, (int(block_size) // align_multiple) * align_multiple)
    blocks: list[tuple[float, int, int]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + bsz)
        seg = rel_div[pos:end]
        score = (sum(seg) / len(seg)) + 0.5 * max(seg)
        blocks.append((score, pos, end))
        pos = end

    selected_blocks: list[tuple[int, int]] = []
    if block_threshold > 0.0:
        for score, a, z in blocks:
            if score >= block_threshold:
                selected_blocks.append((a, z))
    elif select_ratio > 0.0 and blocks:
        k_blocks = max(1, int(math.ceil(len(blocks) * select_ratio)))
        ranked = sorted(blocks, key=lambda x: (-x[0], x[1]))
        selected_blocks = sorted((a, z) for _, a, z in ranked[:k_blocks])

    keep_rel: list[int] = []
    for a, z in selected_blocks:
        keep_rel.extend(range(a, z))

    return keep_rel, {
        "interior_rows": n,
        "total_blocks": len(blocks),
        "selected_blocks": len(selected_blocks),
        "selected_rows": len(keep_rel),
        "med_div": round(med_div, 5),
        "p90_div": round(p90_div, 5),
        "max_div": round(max_div, 5),
    }


def plan_l3_compaction(
    seq_len: int,
    spans: list[ReuseSpan] | tuple[ReuseSpan, ...],
    *,
    cfg: RedKnotConfig | None = None,
    tgt_sketch: torch.Tensor | None = None,
    donor_view: DonorKVView | None = None,
    prefix_len: int = 0,
    enforce_profitability_gate: bool = True,
) -> CompactionPlan:
    """Compute exact Layer-3 live row set L_i combining guards, JL divergence, and profitability gate."""
    rc = cfg if cfg is not None else RedKnotConfig()
    ordered_spans = tuple(sorted(spans, key=lambda s: s.target_start))
    for a, b in zip(ordered_spans, ordered_spans[1:]):
        if a.target_end > b.target_start:
            raise ValueError(f"Overlapping ReuseSpans: {a} and {b}")
        if b.target_end > seq_len:
            raise ValueError(f"ReuseSpan {b} exceeds seq_len={seq_len}")
    if ordered_spans and ordered_spans[0].target_end > seq_len:
        raise ValueError(f"ReuseSpan {ordered_spans[0]} exceeds seq_len={seq_len}")

    keep = [True] * seq_len
    retained_head_count = 0
    retained_tail_count = 0
    divergent_rows_count = 0
    telemetry: list[dict[str, Any]] = []

    for sp in ordered_spans:
        eff_head = rc.retained_head_tokens if (sp.target_start > 0 or sp.donor_start > 0) else 0
        skip_lo = max(sp.target_start + eff_head, int(prefix_len))
        skip_hi = min(sp.target_end - rc.retained_tail_tokens, seq_len)
        retained_head_count += min(eff_head, sp.length)
        retained_tail_count += min(rc.retained_tail_tokens, max(0, sp.length - eff_head))
        if skip_lo >= skip_hi:
            telemetry.append({"source_id": sp.source_id, "skipped_candidates": 0, "reason": "guard_covered"})
            continue

        # Check optional L2-boundary JL-sketch divergence on candidate interior [skip_lo, skip_hi)
        span_aborted = False
        extra_keep_abs: list[int] = []
        div_info: dict[str, Any] = {}
        if tgt_sketch is not None and donor_view is not None and (
            rc.selective_recompute_ratio > 0.0
            or rc.span_divergence_threshold > 0.0
            or rc.block_divergence_threshold > 0.0
        ):
            don_lo = sp.target_to_donor(skip_lo)
            don_hi = sp.target_to_donor(skip_hi)
            don_sk = donor_view.get_boundary_sketch(don_lo, don_hi, source_id=sp.source_id)
            if don_sk is not None and don_sk.shape[0] == (skip_hi - skip_lo):
                rel_keep, div_info = score_span_divergence(
                    tgt_sketch[skip_lo:skip_hi],
                    don_sk,
                    block_size=rc.selective_block_size,
                    select_ratio=rc.selective_recompute_ratio,
                    block_threshold=rc.block_divergence_threshold,
                )
                if rc.span_divergence_threshold > 0.0 and div_info["med_div"] > rc.span_divergence_threshold:
                    span_aborted = True
                else:
                    extra_keep_abs = [skip_lo + r for r in rel_keep]

        if span_aborted:
            telemetry.append({"source_id": sp.source_id, "aborted_by_span_threshold": True, **div_info})
            continue

        for p in range(skip_lo, skip_hi):
            keep[p] = False
        for p in extra_keep_abs:
            keep[p] = True
        divergent_rows_count += len(extra_keep_abs)
        telemetry.append(
            {
                "source_id": sp.source_id,
                "skip_lo": skip_lo,
                "skip_hi": skip_hi,
                "divergent_retained": len(extra_keep_abs),
                **div_info,
            }
        )

    # Always preserve the final decode-ring tail (`native_tail_tokens`) and final sampler token
    tail_guard_lo = max(0, seq_len - max(1, rc.native_tail_tokens))
    for p in range(tail_guard_lo, seq_len):
        keep[p] = True

    live = tuple(i for i, k in enumerate(keep) if k)
    skipped = seq_len - len(live)
    skip_ratio = skipped / max(1, seq_len)

    profitable = True
    if enforce_profitability_gate:
        profitable = (skipped >= rc.min_compaction_skip_rows) and (skip_ratio >= rc.min_compaction_skip_ratio)
    else:
        profitable = skipped > 0

    if not profitable:
        return CompactionPlan(
            seq_len=seq_len,
            live_rows=tuple(range(seq_len)),
            skipped_rows=0,
            retained_head_rows=retained_head_count,
            retained_tail_rows=retained_tail_count,
            divergent_rows=0,
            profitable=False,
            spans=ordered_spans,
            span_telemetry=tuple(telemetry),
        )

    return CompactionPlan(
        seq_len=seq_len,
        live_rows=live,
        skipped_rows=skipped,
        retained_head_rows=retained_head_count,
        retained_tail_rows=retained_tail_count,
        divergent_rows=divergent_rows_count,
        profitable=True,
        spans=ordered_spans,
        span_telemetry=tuple(telemetry),
    )


def compact_rows(tensor: torch.Tensor, plan: CompactionPlan) -> torch.Tensor:
    """Gather surviving live rows L_i from `[seq_len, ...]` -> `[live_count, ...]`."""
    if not plan.profitable or plan.live_count == plan.seq_len:
        return tensor
    idx = plan.live_rows_tensor(tensor.device)
    return tensor.index_select(0, idx).contiguous()


def scatter_rows(compact: torch.Tensor, plan: CompactionPlan, fill_base: torch.Tensor | None = None) -> torch.Tensor:
    """Scatter `[live_count, ...]` outputs back into full `[seq_len, ...]` sequence coordinates."""
    if not plan.profitable or plan.live_count == plan.seq_len:
        return compact
    if fill_base is not None:
        out = fill_base.clone()
    else:
        out = compact.new_zeros((plan.seq_len, *compact.shape[1:]))
    idx = plan.live_rows_tensor(compact.device)
    out.index_copy_(0, idx, compact)
    return out
