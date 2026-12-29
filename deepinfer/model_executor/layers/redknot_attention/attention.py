"""Standalone Selectable RedKnotAttention & StandardV41Attention for DeepSeek-V4.1-Flash.

Provides a clean, pluggable Attention backend registry (`build_attention("redknot" | "standard")`)
with ZERO dependency on `multi_agents/`, HTTP serving, SSD I/O, or `capsule/` internals:

  - `StandardV41Attention` ("standard"):
      Dense DeepSeek-V4.1-Flash hybrid SWA (W=128) + C2/C1 MLA + Top-512 Sparse Indexer baseline.
  - `RedKnotAttention` ("redknot"):
      Drop-in head-decoupled cross-prefix reuse backend (identical weights & `state_dict()`):
        * L0..L2  : Dense warmup (identical to StandardV41Attention) + optional donor capture.
        * L3..L39 : Executes strictly on compacted live rows L_i:
            - Global C2 (r=2 at L8/L14) & C1 (r=1 at L20) MLA bank:
                * Phase-aligned unchanged donor groups -> zero-projection bulk slice copy (Eq. 5).
                * Live-touched & odd-parity shifted C2 pairs -> exact pairwise reconstruction.
                * Non-source layers -> zero-cost reuse of `ctx.global_kv_banks[source]` with band eviction.
            - Sparse Indexer routing (top-512) on `index_source_layer_ids` over repaired global keys.
            - Local SWA bank: live SWA KV + at most W-1 (<=127) pre-RoPE donor halo rows rotated to
              exact target absolute positions, with layer-invariant halo/index plan caching.
            - Single online-softmax dual-bank sparse MLA kernel (`triton_sm90` / `ascend_950dt` / `torch`).
"""
from __future__ import annotations

from typing import Any, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepinfer.npu_ops.redknot_ascend_backend import ascend_mqa_logits_fp32
from .compaction import compact_rows, compute_jl_sketch, plan_l3_compaction, scatter_rows
from .config import DeepSeekV41FlashConfig, RedKnotConfig
from .kernels import apply_rope_tail, dual_bank_sparse_attention, rms_norm
from .protocol import AttentionContext, AttentionOutput, InMemoryDonorKVView, ReuseSpan


class BaseV41Attention(nn.Module):
    """Shared DeepSeek-V4.1-Flash parameter layout so 'standard' and 'redknot' share exact weights."""

    backend_name: str = "base"

    def __init__(
        self,
        config: DeepSeekV41FlashConfig,
        layer_idx: int,
        *,
        redknot_config: RedKnotConfig | None = None,
    ) -> None:
        super().__init__()
        config.validate_layer(layer_idx)
        self.config = config
        self.layer_idx = int(layer_idx)
        self.redknot_cfg = redknot_config if redknot_config is not None else RedKnotConfig()

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.window_size = config.sliding_window
        self.softmax_scale = config.softmax_scale
        self.ratio = config.compress_ratio(layer_idx)
        self.has_global = config.has_global_kv(layer_idx)
        self.is_kv_source = config.is_kv_source(layer_idx)
        self.global_source_layer = config.global_kv_source_for(layer_idx)
        self.has_local_indexer = config.has_local_indexer(layer_idx)
        self.indexer_source_layer = config.indexer_source_for(layer_idx)

        # Query low-rank projections (LoRA)
        self.q_a_proj = nn.Linear(self.hidden_size, config.q_lora_rank, bias=False)
        self.q_a_norm_weight = nn.Parameter(torch.ones(config.q_lora_rank))
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)

        # Local SWA KV projection (num_kv_heads = 1)
        self.kv_swa_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.kv_swa_norm_weight = nn.Parameter(torch.ones(self.head_dim))

        # Global MLA KV projections — allocated ONLY on global KV source layers (L2, L8, L14, L20)
        if self.is_kv_source:
            raw_dim = self.head_dim if self.ratio == 1 else self.ratio * self.head_dim
            self.kv_global_raw_proj: nn.Linear | None = nn.Linear(self.hidden_size, raw_dim, bias=False)
            self.kv_global_norm_weight: nn.Parameter | None = nn.Parameter(torch.ones(self.head_dim))
        else:
            self.kv_global_raw_proj = None
            self.kv_global_norm_weight = None

        # Sparse Indexer projections — allocated ONLY on index_source_layer_ids
        if self.has_local_indexer:
            self.index_q_proj: nn.Linear | None = nn.Linear(
                config.q_lora_rank, config.index_n_heads * config.index_head_dim, bias=False
            )
            self.index_k_proj: nn.Linear | None = nn.Linear(self.head_dim, config.index_head_dim, bias=False)
            self.index_w_proj: nn.Linear | None = nn.Linear(self.hidden_size, config.index_n_heads, bias=False)
        else:
            self.index_q_proj = None
            self.index_k_proj = None
            self.index_w_proj = None

        # Learnable per-head attention sink (single sink across dual-bank joint online softmax)
        self.attn_sink = nn.Parameter(torch.zeros(self.num_heads))

        # Low-rank output projection
        self.o_a_proj = nn.Linear(self.num_heads * self.head_dim, config.o_lora_rank, bias=False)
        self.o_b_proj = nn.Linear(config.o_lora_rank, self.hidden_size, bias=False)

    # ------------------------------------------------------------------
    # Shared mathematical primitives (identical across Standard & RedKnot)
    # ------------------------------------------------------------------

    def project_q(self, hidden: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(q_a_norm [M, q_lora_rank], q_rotated [M, H, D])`."""
        q_a = rms_norm(self.q_a_proj(hidden), self.q_a_norm_weight, eps=self.config.rms_norm_eps)
        q = self.q_b_proj(q_a).view(-1, self.num_heads, self.head_dim)
        q = apply_rope_tail(q, positions, self.rope_dim, theta=self.config.rope_theta)
        return q_a, q

    def project_swa_normalized(self, hidden: torch.Tensor) -> torch.Tensor:
        """Compute pre-RoPE RMSNorm'd SWA KV `[M, D]` (canonical donor storage format)."""
        raw = self.kv_swa_proj(hidden)
        return rms_norm(raw, self.kv_swa_norm_weight, eps=self.config.rms_norm_eps)

    def rotate_swa(self, swa_norm: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply target-position RoPE to pre-RoPE SWA KV -> `[M, 1, D]`."""
        rot = apply_rope_tail(swa_norm, positions, self.rope_dim, theta=self.config.rope_theta)
        return rot.unsqueeze(1)

    def compress_global_pairs(self, raw: torch.Tensor) -> torch.Tensor:
        """Compress contiguous raw global rows `[G * r, raw_dim]` -> `[G, D]` pre-norm latents.

        For C1 (`r == 1`, L20): identity (`global_prenorm === global_raw`).
        For C2 (`r == 2`, L2/L8/L14): exact pairwise learned-score weighted pooling matching
        DeepSeek-V4.1-Flash's `[score_vec | latent_vec]` width-`2D` compressor ABI.
        """
        if self.ratio == 1:
            return raw
        n = raw.shape[0]
        if n % self.ratio != 0:
            raise ValueError(f"C{self.ratio} compression requires complete groups; got {n} rows")
        g = n // self.ratio
        if g == 0:
            return raw.new_empty((0, self.head_dim))
        # Split [G, r, 2, D] into gating scores and candidate latents, softmax-pool across the pair.
        paired = raw.view(g, self.ratio, 2, self.head_dim).float()
        gate_logits = paired[:, :, 0, :].mean(dim=-1, keepdim=True)  # [G, r, 1]
        weights = torch.softmax(gate_logits, dim=1)  # [G, r, 1]
        latents = paired[:, :, 1, :]  # [G, r, D]
        return (weights * latents).sum(dim=1).to(raw.dtype)

    def finalize_global_kv(self, prenorm: torch.Tensor, group_positions: torch.Tensor) -> torch.Tensor:
        """Apply global RMSNorm + compressed RoPE (`compress_rope_theta`) -> `[G, 1, D]`."""
        assert self.kv_global_norm_weight is not None
        normed = rms_norm(prenorm, self.kv_global_norm_weight, eps=self.config.rms_norm_eps)
        rot = apply_rope_tail(normed, group_positions, self.rope_dim, theta=self.config.compress_rope_theta)
        return rot.unsqueeze(1)

    def compute_sparse_indexer_topk(
        self,
        hidden: torch.Tensor,
        q_a: torch.Tensor,
        query_positions: torch.Tensor,
        global_kv: torch.Tensor,
        *,
        ratio: int,
    ) -> torch.Tensor:
        """Score causal global slots with DeepSeek-V4.1-Flash ReLU-weighted MQA indexer -> `[M, K]`."""
        assert self.index_q_proj is not None and self.index_k_proj is not None and self.index_w_proj is not None
        m = hidden.shape[0]
        g = global_kv.shape[0]
        topk = min(self.config.index_topk, g)
        if m == 0 or g == 0 or topk == 0:
            return torch.full((m, 0), -1, dtype=torch.int32, device=hidden.device)

        iq = self.index_q_proj(q_a).view(m, self.config.index_n_heads, self.config.index_head_dim)
        ik = self.index_k_proj(global_kv.reshape(g, self.head_dim))  # [G, D_idx]
        iw = self.index_w_proj(hidden)  # [M, H_idx]

        # ReLU-weighted MQA logits: exact FP32 accumulation (Ascend 950DT SIMD MQA parity)
        if self.redknot_cfg.kernel_backend == "ascend_950dt" or hidden.device.type == "npu":
            scores = ascend_mqa_logits_fp32(iq, ik, iw, use_relu=True, out_dtype=torch.float32)
        else:
            dots = torch.einsum("mhd,gd->mhg", iq.float(), ik.float())
            scores = (F.relu(dots) * iw.float().unsqueeze(-1)).sum(dim=1)  # [M, G]

        # Strict causal visibility: compressed group g covers tokens [g*r, (g+1)*r - 1]
        group_end_pos = (torch.arange(g, device=hidden.device, dtype=torch.long) + 1) * int(ratio) - 1
        causal_mask = group_end_pos.unsqueeze(0) <= query_positions.to(torch.long).unsqueeze(1)
        scores = scores.masked_fill(~causal_mask, float("-inf"))

        vals, idx = torch.topk(scores, k=topk, dim=-1, largest=True, sorted=True)
        idx = torch.where(torch.isinf(vals), torch.full_like(idx, -1), idx).to(torch.int32)
        return idx

    def project_output(self, context: torch.Tensor) -> torch.Tensor:
        """Project dual-bank attention context `[M, H, D]` -> `[M, hidden_size]`."""
        flat = context.reshape(context.shape[0], self.num_heads * self.head_dim)
        return self.o_b_proj(self.o_a_proj(flat))

    def _build_dense_swa_indices(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Build `[N, W]` causal local SWA index table for dense execution."""
        w = self.window_size
        rows = torch.arange(seq_len, device=device, dtype=torch.int32).unsqueeze(1)
        offsets = torch.arange(-(w - 1), 1, device=device, dtype=torch.int32).unsqueeze(0)
        idx = rows + offsets
        return torch.where(idx >= 0, idx, torch.full_like(idx, -1)).contiguous()

    def _forward_dense(self, hidden_states: torch.Tensor, ctx: AttentionContext, *, backend_label: str) -> AttentionOutput:
        """Exact dense DeepSeek-V4.1-Flash attention pass (used by Standard & RedKnot L0-L2)."""
        n = hidden_states.shape[0]
        device = hidden_states.device
        positions = ctx.positions

        q_a, q = self.project_q(hidden_states, positions)
        swa_norm = self.project_swa_normalized(hidden_states)
        swa_kv = self.rotate_swa(swa_norm, positions)

        if ctx.capture_view is not None:
            ctx.capture_view.put_swa_normalized(self.layer_idx, swa_norm, source_id=ctx.capture_source_id)

        # Global KV source layers (L2, L8, L14, L20)
        global_kv: torch.Tensor | None = None
        global_idx: torch.Tensor | None = None
        if self.has_global:
            assert self.global_source_layer is not None
            if self.is_kv_source:
                assert self.kv_global_raw_proj is not None
                ctx.clear_expired_global_banks(self.layer_idx)
                raw = self.kv_global_raw_proj(hidden_states)
                usable = (n // self.ratio) * self.ratio
                prenorm = self.compress_global_pairs(raw[:usable])
                g = prenorm.shape[0]
                if g > 0:
                    group_pos = positions[:usable : self.ratio]
                    global_kv = self.finalize_global_kv(prenorm, group_pos)
                else:
                    global_kv = swa_kv.new_empty((0, 1, self.head_dim))
                ctx.global_kv_banks[self.layer_idx] = global_kv
                if ctx.capture_view is not None:
                    ctx.capture_view.put_global_raw(self.layer_idx, raw, source_id=ctx.capture_source_id)
                    # At L20 (C1, r=1), global_prenorm aliases global_raw directly!
                    ctx.capture_view.put_global_prenorm(
                        self.layer_idx,
                        raw if self.ratio == 1 else prenorm,
                        ratio=self.ratio,
                        source_id=ctx.capture_source_id,
                    )
            else:
                global_kv = ctx.global_kv_banks.get(self.global_source_layer)

            if self.has_local_indexer and global_kv is not None:
                global_idx = self.compute_sparse_indexer_topk(
                    hidden_states, q_a, positions, global_kv, ratio=self.ratio
                )
                ctx.indexer_topk_by_source[self.layer_idx] = global_idx
            elif self.indexer_source_layer is not None:
                global_idx = ctx.indexer_topk_by_source.get(self.indexer_source_layer)

        swa_idx = self._build_dense_swa_indices(n, device)
        context, k_backend = dual_bank_sparse_attention(
            q,
            swa_kv,
            swa_idx,
            global_kv,
            global_idx,
            self.softmax_scale,
            attn_sink=self.attn_sink,
            is_sparse=True,
            backend=self.redknot_cfg.kernel_backend,
        )
        out = self.project_output(context)
        return AttentionOutput(
            output=out,
            backend=backend_label,
            layer_idx=self.layer_idx,
            stats={
                "mode": "dense",
                "live_rows": n,
                "skipped_rows": 0,
                "swa_halo_rows": 0,
                "global_reused_groups": 0,
                "global_repaired_groups": int(global_kv.shape[0]) if (self.is_kv_source and global_kv is not None) else 0,
                "global_phase_shift_repairs": 0,
                "kernel_backend": k_backend,
            },
        )

    def forward(self, hidden_states: torch.Tensor, ctx: AttentionContext) -> AttentionOutput:
        raise NotImplementedError


class StandardV41Attention(BaseV41Attention):
    """Standard dense DeepSeek-V4.1-Flash attention baseline (no L3 compaction or donor reuse)."""

    backend_name = "standard"

    def forward(self, hidden_states: torch.Tensor, ctx: AttentionContext) -> AttentionOutput:
        return self._forward_dense(hidden_states, ctx, backend_label="standard")


class RedKnotAttention(BaseV41Attention):
    """Standalone selectable RedKnot-MLA Attention for DeepSeek-V4.1-Flash."""

    backend_name = "redknot"

    @staticmethod
    def _find_span(spans: tuple[ReuseSpan, ...], pos: int) -> ReuseSpan | None:
        for sp in spans:
            if sp.target_start <= pos < sp.target_end:
                return sp
        return None

    def _build_reused_global_bank(
        self,
        live_hidden: torch.Tensor,
        ctx: AttentionContext,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        """Build canonical Global C2/C1 MLA bank on source layers L8/L14/L20 from compacted live rows.

        Two paths (Technical Report Section 2.2, Eq. 5):
          1. Aligned donor fast path: unchanged groups with `(phi(rg) - p_0) % r == 0` bulk-copy
             donor `global_prenorm` with zero projection or C2 compression.
          2. Shifted / live repair path: groups containing live rows OR odd-parity shifted C2 pairs
             assemble `[online_raw | donor global_raw]` and compress in one vectorized batch.
        """
        assert self.kv_global_raw_proj is not None and ctx.compaction_plan is not None and ctx.donor_view is not None
        plan = ctx.compaction_plan
        r = self.ratio
        n = plan.seq_len
        num_groups = n // r
        device = live_hidden.device
        dtype = live_hidden.dtype
        raw_dim = self.head_dim if r == 1 else r * self.head_dim

        # Project global raw strictly on surviving live rows L_i!
        online_raw = self.kv_global_raw_proj(live_hidden)  # [M, raw_dim]
        live_lookup = {orig: idx for idx, orig in enumerate(plan.live_rows)}

        if num_groups == 0:
            return live_hidden.new_empty((0, 1, self.head_dim)), {
                "global_reused_groups": 0,
                "global_repaired_groups": 0,
                "global_phase_shift_repairs": 0,
            }

        canonical_prenorm = online_raw.new_zeros((num_groups, self.head_dim))
        reused_groups = 0
        phase_shift_repairs = 0

        # Track contiguous aligned donor fast-path intervals & affected repair groups
        repaired_group_ids: list[int] = []
        repaired_raw_chunks: list[torch.Tensor] = []

        g = 0
        while g < num_groups:
            pos_a = g * r
            pos_z = pos_a + r
            sp = self._find_span(plan.spans, pos_a)
            within_span = sp is not None and pos_z <= sp.target_end
            touches_live = any(p in live_lookup for p in range(pos_a, pos_z))

            if within_span and not touches_live:
                assert sp is not None
                # Extend maximal contiguous unchanged run inside this span for bulk slice copy
                g_run_end = g + 1
                while g_run_end < num_groups:
                    pa = g_run_end * r
                    pz = pa + r
                    if pz > sp.target_end or any(p in live_lookup for p in range(pa, pz)):
                        break
                    g_run_end += 1
                run_groups = g_run_end - g
                don_a = sp.target_to_donor(g * r)
                don_z = sp.target_to_donor(g_run_end * r)

                # Fast path (Eq. 5): check phase-aligned donor global_prenorm bulk slice
                aligned_slice = ctx.donor_view.get_global_prenorm(
                    self.layer_idx, don_a, don_z, ratio=r, source_id=sp.source_id
                )
                if aligned_slice is not None and aligned_slice.shape[0] == run_groups:
                    canonical_prenorm[g:g_run_end].copy_(aligned_slice.to(device=device, dtype=dtype))
                    reused_groups += run_groups
                    g = g_run_end
                    continue

                # Odd-parity C2 phase shift fast vectorized repair from contiguous donor global_raw
                donor_raw_run = ctx.donor_view.get_global_raw(
                    self.layer_idx, don_a, don_z, source_id=sp.source_id
                )
                if donor_raw_run is None or donor_raw_run.shape[0] != run_groups * r:
                    raise RuntimeError(
                        f"Missing donor global_raw at layer {self.layer_idx} [{don_a}, {don_z}) for shifted C{r} repair"
                    )
                repaired_group_ids.extend(range(g, g_run_end))
                repaired_raw_chunks.append(donor_raw_run.to(device=device, dtype=dtype))
                phase_shift_repairs += run_groups
                g = g_run_end
                continue

            # Boundary or live-touched group: assemble per-slot from online_raw or donor global_raw
            slot_rows: list[torch.Tensor] = []
            for p in range(pos_a, pos_z):
                l_idx = live_lookup.get(p)
                if l_idx is not None:
                    slot_rows.append(online_raw[l_idx : l_idx + 1])
                else:
                    p_sp = self._find_span(plan.spans, p)
                    if p_sp is None:
                        raise RuntimeError(f"Skipped position {p} outside any ReuseSpan at layer {self.layer_idx}")
                    dp = p_sp.target_to_donor(p)
                    d_raw = ctx.donor_view.get_global_raw(self.layer_idx, dp, dp + 1, source_id=p_sp.source_id)
                    if d_raw is None:
                        raise RuntimeError(f"Missing donor global_raw at layer {self.layer_idx} pos {dp}")
                    slot_rows.append(d_raw.to(device=device, dtype=dtype))
            repaired_group_ids.append(g)
            repaired_raw_chunks.append(torch.cat(slot_rows, dim=0))
            g += 1

        if repaired_group_ids:
            grouped_raw = torch.cat(repaired_raw_chunks, dim=0)
            assert grouped_raw.shape == (len(repaired_group_ids) * r, raw_dim)
            compressed = self.compress_global_pairs(grouped_raw)
            dst_idx = torch.tensor(repaired_group_ids, dtype=torch.long, device=device)
            canonical_prenorm.index_copy_(0, dst_idx, compressed)

        usable = num_groups * r
        group_positions = ctx.positions[:usable:r]
        global_kv = self.finalize_global_kv(canonical_prenorm, group_positions)
        ctx.clear_expired_global_banks(self.layer_idx)
        ctx.global_kv_banks[self.layer_idx] = global_kv
        return global_kv, {
            "global_reused_groups": reused_groups,
            "global_repaired_groups": len(repaired_group_ids),
            "global_phase_shift_repairs": phase_shift_repairs,
        }

    def _get_or_build_swa_halo_plan(self, ctx: AttentionContext, device: torch.device) -> dict[str, Any]:
        """Compute layer-invariant SWA halo geometry and remapped indices ONCE across all 37 deep layers."""
        cached = ctx.swa_halo_plan_cache.get(self.window_size)
        if cached is not None:
            return cached

        assert ctx.compaction_plan is not None
        plan = ctx.compaction_plan
        w = self.window_size
        live_set = set(plan.live_rows)
        live_count = plan.live_count

        # Identify exact skipped donor halo positions:
        #   H = { p not in L_i : exists q in L_i with 0 < q - p < W }
        needed_halo: set[int] = set()
        for q_pos in plan.live_rows:
            lo = max(0, q_pos - w + 1)
            for p in range(lo, q_pos):
                if p not in live_set:
                    needed_halo.add(p)

        halo_positions = sorted(needed_halo)
        # Group contiguous halo positions per ReuseSpan for vectorized donor fetches
        halo_runs: list[tuple[ReuseSpan, int, int, int, int]] = []  # (span, tgt_a, tgt_z, don_a, don_z)
        i = 0
        while i < len(halo_positions):
            p0 = halo_positions[i]
            sp0 = self._find_span(plan.spans, p0)
            if sp0 is None:
                raise RuntimeError(f"SWA halo position {p0} is skipped but outside any ReuseSpan")
            j = i + 1
            while j < len(halo_positions) and halo_positions[j] == halo_positions[j - 1] + 1 and halo_positions[j] < sp0.target_end:
                j += 1
            tgt_a = p0
            tgt_z = halo_positions[j - 1] + 1
            halo_runs.append((sp0, tgt_a, tgt_z, sp0.target_to_donor(tgt_a), sp0.target_to_donor(tgt_z)))
            i = j

        # Build compact SWA bank slot map: [0..M-1] = live rows L_i, [M..M+|H|-1] = rotated halo H
        orig_to_compact = torch.full((plan.seq_len,), -1, dtype=torch.int32, device=device)
        live_t = plan.live_rows_tensor(device)
        orig_to_compact[live_t] = torch.arange(live_count, dtype=torch.int32, device=device)
        if halo_positions:
            halo_t = torch.tensor(halo_positions, dtype=torch.long, device=device)
            orig_to_compact[halo_t] = torch.arange(live_count, live_count + len(halo_positions), dtype=torch.int32, device=device)
            halo_pos_tensor = ctx.positions.index_select(0, halo_t)
        else:
            halo_pos_tensor = None

        # Precompute remapped causal [M, W] local SWA index table once for all 37 deep layers
        q_rows = live_t.unsqueeze(1)  # [M, 1]
        win_offs = torch.arange(-(w - 1), 1, dtype=torch.long, device=device).unsqueeze(0)  # [1, W]
        cand = q_rows + win_offs  # [M, W]
        in_bounds = (cand >= 0) & (cand < plan.seq_len)
        safe = cand.clamp(0, plan.seq_len - 1)
        remapped_swa_idx = torch.where(in_bounds, orig_to_compact[safe], torch.full_like(orig_to_compact[safe], -1)).contiguous()

        result = {
            "halo_positions": tuple(halo_positions),
            "halo_runs": tuple(halo_runs),
            "halo_pos_tensor": halo_pos_tensor,
            "remapped_swa_idx": remapped_swa_idx,
        }
        ctx.swa_halo_plan_cache[self.window_size] = result
        return result

    def _build_reused_swa_bank(
        self,
        live_hidden: torch.Tensor,
        live_positions: torch.Tensor,
        ctx: AttentionContext,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Compute live SWA KV + gather/rotate only <= 127 pre-RoPE donor halo rows."""
        assert ctx.donor_view is not None
        device = live_hidden.device
        dtype = live_hidden.dtype

        live_swa_norm = self.project_swa_normalized(live_hidden)
        live_swa_kv = self.rotate_swa(live_swa_norm, live_positions)  # [M, 1, D]

        hplan = self._get_or_build_swa_halo_plan(ctx, device)
        halo_runs = hplan["halo_runs"]
        if not halo_runs:
            return live_swa_kv, hplan["remapped_swa_idx"], 0

        # Gather pre-RoPE normalized donor halo rows and rotate to exact target positions in one batch
        halo_norm_parts: list[torch.Tensor] = []
        for sp, _ta, _tz, don_a, don_z in halo_runs:
            part = ctx.donor_view.get_swa_normalized(self.layer_idx, don_a, don_z, source_id=sp.source_id)
            if part is None or part.shape[0] != (don_z - don_a):
                raise RuntimeError(
                    f"Missing donor swa_normalized at layer {self.layer_idx} [{don_a}, {don_z})"
                )
            halo_norm_parts.append(part.to(device=device, dtype=dtype))

        halo_norm_all = torch.cat(halo_norm_parts, dim=0)
        halo_kv_rotated = self.rotate_swa(halo_norm_all, hplan["halo_pos_tensor"])  # [|H|, 1, D]
        swa_bank = torch.cat([live_swa_kv, halo_kv_rotated], dim=0).contiguous()
        return swa_bank, hplan["remapped_swa_idx"], int(halo_kv_rotated.shape[0])

    def forward(self, hidden_states: torch.Tensor, ctx: AttentionContext) -> AttentionOutput:
        plan = ctx.compaction_plan
        compacted_active = (
            self.layer_idx >= self.redknot_cfg.compaction_start_layer
            and plan is not None
            and plan.profitable
            and ctx.donor_view is not None
        )
        if not compacted_active:
            return self._forward_dense(hidden_states, ctx, backend_label="redknot")

        assert plan is not None
        if hidden_states.shape[0] != plan.live_count:
            raise ValueError(
                f"RedKnotAttention layer {self.layer_idx} expected compacted live_rows={plan.live_count}, "
                f"got hidden_states.shape[0]={hidden_states.shape[0]}"
            )

        live_idx = plan.live_rows_tensor(hidden_states.device)
        live_positions = ctx.positions.index_select(0, live_idx)

        # 1. Project Q strictly on compacted live rows L_i
        q_a, q_live = self.project_q(hidden_states, live_positions)

        # 2. Global C2/C1 MLA Bank (only source layers L8/L14/L20 build; consumers reuse zero-copy)
        global_kv: torch.Tensor | None = None
        global_idx: torch.Tensor | None = None
        g_stats = {"global_reused_groups": 0, "global_repaired_groups": 0, "global_phase_shift_repairs": 0}
        if self.has_global:
            assert self.global_source_layer is not None
            if self.is_kv_source:
                global_kv, g_stats = self._build_reused_global_bank(hidden_states, ctx)
            else:
                global_kv = ctx.global_kv_banks.get(self.global_source_layer)

            # 3. Sparse Indexer top-512 routing strictly on live queries L_i
            if self.has_local_indexer and global_kv is not None:
                global_idx = self.compute_sparse_indexer_topk(
                    hidden_states, q_a, live_positions, global_kv, ratio=self.ratio
                )
                ctx.indexer_topk_by_source[self.layer_idx] = global_idx
            elif self.indexer_source_layer is not None:
                global_idx = ctx.indexer_topk_by_source.get(self.indexer_source_layer)
                # If the owning indexer ran densely before L3 compaction (e.g., L2 -> L3..L7),
                # slice down to surviving live rows L_i once.
                if global_idx is not None and global_idx.shape[0] == plan.seq_len:
                    global_idx = global_idx.index_select(0, live_idx).contiguous()

        # 4. Local SWA Bank: live SWA + <= 127 target-rotated pre-RoPE donor halo rows
        swa_bank, swa_idx, halo_rows = self._build_reused_swa_bank(hidden_states, live_positions, ctx)

        # 5. Mask-free Dual-Bank Sparse MLA kernel (single online softmax + single attn_sink)
        context, k_backend = dual_bank_sparse_attention(
            q_live,
            swa_bank,
            swa_idx,
            global_kv,
            global_idx,
            self.softmax_scale,
            attn_sink=self.attn_sink,
            is_sparse=True,
            backend=self.redknot_cfg.kernel_backend,
        )
        out = self.project_output(context)
        return AttentionOutput(
            output=out,
            backend="redknot",
            layer_idx=self.layer_idx,
            stats={
                "mode": "compacted_reuse",
                "live_rows": plan.live_count,
                "skipped_rows": plan.skipped_rows,
                "swa_halo_rows": halo_rows,
                **g_stats,
                "kernel_backend": k_backend,
            },
        )


# ==============================================================================
# Pluggable Attention Backend Registry & Factory
# ==============================================================================

ATTENTION_BACKEND_REGISTRY: dict[str, Type[BaseV41Attention]] = {
    "redknot": RedKnotAttention,
    "standard": StandardV41Attention,
}


def register_attention_backend(name: str, cls: Type[BaseV41Attention]) -> None:
    """Register a custom selectable DeepSeek-V4.1-Flash attention backend."""
    key = str(name).strip().lower()
    if not key or not issubclass(cls, BaseV41Attention):
        raise ValueError("Backend name must be nonempty and class must inherit BaseV41Attention")
    ATTENTION_BACKEND_REGISTRY[key] = cls


def list_attention_backends() -> list[str]:
    return sorted(ATTENTION_BACKEND_REGISTRY.keys())


def build_attention(
    backend: str = "redknot",
    *,
    config: DeepSeekV41FlashConfig | None = None,
    layer_idx: int = 0,
    redknot_config: RedKnotConfig | None = None,
) -> BaseV41Attention:
    """Instantiate a standalone selectable DeepSeek-V4.1-Flash attention layer."""
    key = str(backend).strip().lower()
    if key not in ATTENTION_BACKEND_REGISTRY:
        raise KeyError(f"Unknown attention backend {backend!r}. Available: {list_attention_backends()}")
    cfg = config if config is not None else DeepSeekV41FlashConfig()
    return ATTENTION_BACKEND_REGISTRY[key](cfg, layer_idx, redknot_config=redknot_config)


class V41AttentionStack(nn.Module):
    """Lightweight multi-layer DeepSeek-V4.1-Flash attention stack for standalone A/B evaluation.

    Demonstrates the exact L0..L2 dense warmup -> L3 JL-sketch compaction -> L3..L39 deep
    dual-bank reuse -> L39 scatter lifecycle with zero model/runtime/serving coupling.
    """

    def __init__(
        self,
        *,
        backend: str = "redknot",
        config: DeepSeekV41FlashConfig | None = None,
        redknot_config: RedKnotConfig | None = None,
        layer_ids: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.backend = str(backend).strip().lower()
        self.config = config if config is not None else DeepSeekV41FlashConfig()
        self.redknot_cfg = redknot_config if redknot_config is not None else RedKnotConfig()
        self.layer_ids = (
            tuple(layer_ids)
            if layer_ids is not None
            else tuple(range(self.config.num_hidden_layers))
        )
        self.layers = nn.ModuleDict(
            {
                str(lid): build_attention(
                    self.backend,
                    config=self.config,
                    layer_idx=lid,
                    redknot_config=self.redknot_cfg,
                )
                for lid in self.layer_ids
            }
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        reuse_spans: tuple[ReuseSpan, ...] = (),
        donor_view: Any = None,
        capture_donor: bool = False,
        capture_source_id: str = "",
        enforce_profitability_gate: bool = True,
    ) -> tuple[torch.Tensor, AttentionContext, list[dict[str, Any]]]:
        """Run the configured DeepSeek-V4.1-Flash attention layers end-to-end."""
        seq_len = hidden_states.shape[0]
        pos = (
            positions
            if positions is not None
            else torch.arange(seq_len, dtype=torch.long, device=hidden_states.device)
        )
        capture_view = InMemoryDonorKVView() if capture_donor else None
        ctx = AttentionContext(
            seq_len=seq_len,
            positions=pos,
            reuse_spans=tuple(reuse_spans),
            donor_view=donor_view,
            capture_view=capture_view,
            capture_source_id=capture_source_id,
        )

        h = hidden_states
        h_before_compact = hidden_states
        layer_stats: list[dict[str, Any]] = []
        compacted = False

        for lid in self.layer_ids:
            # At Layer-3 boundary (right before compaction_start_layer):
            #   - If capturing fresh donor: store 64-D Rademacher JL sketch.
            #   - If backend == "redknot" and reuse_spans provided: plan & apply L3 compaction!
            if lid >= self.redknot_cfg.compaction_start_layer and not compacted:
                sketch = compute_jl_sketch(h, sketch_dim=self.redknot_cfg.boundary_sketch_dim)
                if capture_view is not None:
                    capture_view.put_boundary_sketch(sketch, source_id=capture_source_id)
                if self.backend == "redknot" and reuse_spans and donor_view is not None:
                    plan = plan_l3_compaction(
                        seq_len,
                        reuse_spans,
                        cfg=self.redknot_cfg,
                        tgt_sketch=sketch,
                        donor_view=donor_view,
                        enforce_profitability_gate=enforce_profitability_gate,
                    )
                    ctx.compaction_plan = plan
                    if plan.profitable:
                        h_before_compact = h
                        h = compact_rows(h, plan)
                compacted = True

            attn_mod = self.layers[str(lid)]
            res: AttentionOutput = attn_mod(h, ctx)
            # Residual connection (keeps layer-to-layer hidden representations realistic)
            h = h + res.output
            layer_stats.append({"layer_idx": lid, **res.stats})

        # Scatter surviving live rows back to full [seq_len, hidden_size] at stack exit
        if ctx.compaction_plan is not None and ctx.compaction_plan.profitable:
            h = scatter_rows(h, ctx.compaction_plan, fill_base=h_before_compact)

        return h, ctx, layer_stats
