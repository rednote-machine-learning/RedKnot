"""Comprehensive unit, numerical-alignment, and GPU kernel tests for `redknot_attention`.

Verifies:
  1. Complete isolation: imports cleanly with zero dependency on `multi_agents` or `capsule`.
  2. Exact DeepSeek-V4.1-Flash 40-layer topology (`L0-L1` SWA-only, `L2/L8/L14` C2, `L20` C1, 8 Indexers).
  3. L3 Rademacher JL-sketch divergence (Eq. 4), symmetric 128 guards, top-6% 256-row blocks, profitability gate.
  4. Exact mathematical equivalence (`max_abs_diff < 1e-4`) between `RedKnotAttention` and
     `StandardV41Attention` on live rows under:
       - Case A: EVEN-shifted cross-prefix reuse (hits C2 aligned zero-copy fast path + SWA halo rotation!)
       - Case B: ODD-shifted cross-prefix reuse (hits C2 odd-parity phase-shift repair + SWA halo rotation!)
       - Case C: L20 C1 uncompressed reuse (aliases global_prenorm === global_raw!)
  5. Pluggable backend switching (`build_attention("redknot")` vs `build_attention("standard")`)
     and full `V41AttentionStack` A/B run across SWA-only, C2, and C1 bands.
  6. Storage-agnostic `InMemoryDonorKVView.export_flat_tensors` / `from_flat_tensors` round-trip.
  7. Live GPU SM90 Triton zero-concat dynamic kernel (`triton_sm90`) vs FP32 `torch` exact reference
     at full DeepSeek-V4.1-Flash dimensions (`H=64, D=512, W=128, topk=512`) across multiple shapes!
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepinfer.model_executor.layers.redknot_attention import (  # noqa: E402
    AttentionContext,
    DeepSeekV41FlashConfig,
    InMemoryDonorKVView,
    RedKnotAttention,
    RedKnotConfig,
    ReuseSpan,
    StandardV41Attention,
    V41AttentionStack,
    build_attention,
    compact_rows,
    compute_jl_sketch,
    dual_bank_sparse_attention,
    dual_bank_sparse_attention_torch,
    list_attention_backends,
    plan_l3_compaction,
    scatter_rows,
)


class TestDecouplingAndV41Topology(unittest.TestCase):
    def test_zero_coupling_to_harness_or_capsule(self) -> None:
        # Verify in a clean subprocess that importing redknot_attention pulls in zero Layer-1/eval/capsule modules
        import subprocess
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, deepinfer.model_executor.layers.redknot_attention; "
                    "bad = [m for m in sys.modules if m.startswith(("
                    "'deepinfer.redknot.TransparentModule', 'eval.redknot_multiagent', 'multi_agents', 'capsule'))]; "
                    "assert not bad, f'unexpected coupling: {bad}'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_deepseek_v41_flash_exact_40_layer_topology(self) -> None:
        cfg = DeepSeekV41FlashConfig()
        self.assertEqual(cfg.num_hidden_layers, 40)
        self.assertEqual(cfg.num_attention_heads, 64)
        self.assertEqual(cfg.head_dim, 512)
        self.assertEqual(cfg.qk_rope_head_dim, 64)
        self.assertEqual(cfg.sliding_window, 128)
        self.assertEqual(cfg.kv_source_layer_ids, (2, 8, 14, 20))
        self.assertEqual(cfg.index_source_layer_ids, (2, 8, 14, 20, 24, 28, 32, 36))

        # L0-L1: SWA-only
        for l in (0, 1):
            self.assertFalse(cfg.has_global_kv(l))
            self.assertIsNone(cfg.global_kv_source_for(l))
        # L2..L19: C2 r=2 mapped to 2, 8, 14
        for l in range(2, 8):
            self.assertEqual(cfg.compress_ratio(l), 2)
            self.assertEqual(cfg.global_kv_source_for(l), 2)
        for l in range(8, 14):
            self.assertEqual(cfg.compress_ratio(l), 2)
            self.assertEqual(cfg.global_kv_source_for(l), 8)
        for l in range(14, 20):
            self.assertEqual(cfg.compress_ratio(l), 2)
            self.assertEqual(cfg.global_kv_source_for(l), 14)
        # L20..L39: C1 r=1 all owned by L20
        for l in range(20, 40):
            self.assertEqual(cfg.compress_ratio(l), 1)
            self.assertEqual(cfg.global_kv_source_for(l), 20)

    def test_selectable_backend_registry(self) -> None:
        self.assertEqual(list_attention_backends(), ["redknot", "standard"])
        cfg = DeepSeekV41FlashConfig.tiny_for_test()
        a_rk = build_attention("redknot", config=cfg, layer_idx=8)
        a_st = build_attention("standard", config=cfg, layer_idx=8)
        self.assertIsInstance(a_rk, RedKnotAttention)
        self.assertIsInstance(a_st, StandardV41Attention)
        # Identical parameter structure -> drop-in state_dict compatibility
        self.assertEqual(set(a_rk.state_dict().keys()), set(a_st.state_dict().keys()))


class TestL3CompactionAndJLSketch(unittest.TestCase):
    def test_jl_sketch_divergence_selects_perturbed_block_and_enforces_gate(self) -> None:
        torch.manual_seed(42)
        seq_len = 1600
        d = 256
        donor_h = torch.randn(seq_len, d)
        tgt_h = donor_h.clone()
        # Perturb one interior 256-row block strongly (positions 768..1024)
        tgt_h[768:1024] += 5.0 * torch.randn(256, d)

        donor_sk = compute_jl_sketch(donor_h, sketch_dim=64)
        tgt_sk = compute_jl_sketch(tgt_h, sketch_dim=64)
        self.assertEqual(donor_sk.shape, (seq_len, 64))
        self.assertEqual(donor_sk.dtype, torch.bfloat16)

        donor_view = InMemoryDonorKVView()
        donor_view.put_boundary_sketch(donor_sk, source_id="doc1")
        span = ReuseSpan(target_start=100, target_end=1450, donor_start=100, donor_end=1450, source_id="doc1")

        rc = RedKnotConfig(
            retained_head_tokens=128,
            retained_tail_tokens=128,
            native_tail_tokens=128,
            selective_recompute_ratio=0.06,
            selective_block_size=256,
            min_compaction_skip_rows=256,
            min_compaction_skip_ratio=0.20,
        )
        plan = plan_l3_compaction(seq_len, [span], cfg=rc, tgt_sketch=tgt_sk, donor_view=donor_view)
        self.assertTrue(plan.profitable)
        self.assertGreater(plan.skipped_rows, 500)
        self.assertGreater(plan.divergent_rows, 0)
        # Perturbed interior block [768..1024) must have been retained in live_rows!
        live_set = set(plan.live_rows)
        overlap = sum(1 for p in range(768, 1024) if p in live_set)
        self.assertGreater(overlap, 150)

        # Compact / scatter round-trip exactness
        c = compact_rows(tgt_h, plan)
        self.assertEqual(c.shape, (plan.live_count, d))
        sc = scatter_rows(c, plan)
        self.assertTrue(torch.equal(sc[plan.live_rows_tensor(tgt_h.device)], c))

        # Profitability gate rejects tiny sequences
        tiny_span = ReuseSpan(target_start=10, target_end=300, donor_start=10, donor_end=300, source_id="doc1")
        plan_small = plan_l3_compaction(320, [tiny_span], cfg=rc)
        self.assertFalse(plan_small.profitable)
        self.assertEqual(plan_small.skipped_rows, 0)


class TestExactNumericalEquivalence(unittest.TestCase):
    """Prove RedKnotAttention matches StandardV41Attention on live rows for EVEN & ODD shifts."""

    def _verify_layer_equivalence(self, *, layer_idx: int, target_shift: int) -> dict:
        torch.manual_seed(100 + layer_idx + target_shift)
        cfg = DeepSeekV41FlashConfig.tiny_for_test(sliding_window=16, index_topk=64)
        rc = RedKnotConfig(
            compaction_start_layer=3,
            retained_head_tokens=16,
            retained_tail_tokens=16,
            native_tail_tokens=16,
            selective_recompute_ratio=0.0,
            min_compaction_skip_rows=16,
            min_compaction_skip_ratio=0.1,
            kernel_backend="torch",
        )
        std_attn = build_attention("standard", config=cfg, layer_idx=layer_idx, redknot_config=rc)
        rk_attn = build_attention("redknot", config=cfg, layer_idx=layer_idx, redknot_config=rc)
        rk_attn.load_state_dict(std_attn.state_dict())
        std_attn.eval()
        rk_attn.eval()

        # Construct donor sequence [prefix_d(20) | shared(128) | suffix_d(12)] -> len 160
        shared_h = torch.randn(128, cfg.hidden_size)
        donor_h = torch.cat([torch.randn(20, cfg.hidden_size), shared_h, torch.randn(12, cfg.hidden_size)], dim=0)
        donor_pos = torch.arange(donor_h.shape[0], dtype=torch.long)

        # Target sequence places identical shared block at a DIFFERENT offset (`target_shift` can be EVEN or ODD!)
        # [prefix_t(target_shift) | shared(128) | suffix_t(20)]
        target_h = torch.cat(
            [torch.randn(target_shift, cfg.hidden_size), shared_h.clone(), torch.randn(20, cfg.hidden_size)], dim=0
        )
        target_pos = torch.arange(target_h.shape[0], dtype=torch.long)

        with torch.no_grad():
            # 1. Capture donor KV states via StandardV41Attention
            donor_store = InMemoryDonorKVView()
            donor_ctx = AttentionContext(
                seq_len=donor_h.shape[0], positions=donor_pos, capture_view=donor_store, capture_source_id="d0"
            )
            _ = std_attn(donor_h, donor_ctx)

            # Verify flat-tensor export/import round-trip (storage-agnostic!)
            rehydrated_donor = InMemoryDonorKVView.from_flat_tensors(
                donor_store.export_flat_tensors(source_id="d0"), source_id="d0"
            )

            # 2. Ground-truth dense baseline on target_h
            std_ctx = AttentionContext(seq_len=target_h.shape[0], positions=target_pos)
            std_out = std_attn(target_h, std_ctx)

            # 3. RedKnotAttention compacted execution on live rows ONLY
            span = ReuseSpan(
                target_start=target_shift,
                target_end=target_shift + 128,
                donor_start=20,
                donor_end=20 + 128,
                source_id="d0",
            )
            plan = plan_l3_compaction(target_h.shape[0], [span], cfg=rc, enforce_profitability_gate=True)
            self.assertTrue(plan.profitable)
            self.assertGreater(plan.skipped_rows, 60)

            rk_ctx = AttentionContext(
                seq_len=target_h.shape[0],
                positions=target_pos,
                reuse_spans=(span,),
                donor_view=rehydrated_donor,
                compaction_plan=plan,
            )
            live_h = compact_rows(target_h, plan)
            rk_out = rk_attn(live_h, rk_ctx)

            # Compare RedKnot output on EVERY surviving live row against full dense Standard output!
            live_idx = plan.live_rows_tensor(target_h.device)
            expected_live = std_out.output.index_select(0, live_idx)
            max_diff = (rk_out.output - expected_live).abs().max().item()
            self.assertLess(
                max_diff,
                1e-4,
                f"Layer {layer_idx} (shift={target_shift}) diverged: max_diff={max_diff}, stats={rk_out.stats}",
            )
            return rk_out.stats

    def test_c2_even_shift_aligned_fast_path_exact(self) -> None:
        # donor_start=20 (even), target_shift=30 (even) -> hits Eq. (5) zero-copy C2 aligned fast path!
        stats = self._verify_layer_equivalence(layer_idx=8, target_shift=30)
        self.assertGreater(stats["global_reused_groups"], 30)
        self.assertEqual(stats["global_phase_shift_repairs"], 0)
        self.assertGreater(stats["swa_halo_rows"], 0)
        self.assertLessEqual(stats["swa_halo_rows"], 15)  # <= W - 1

    def test_c2_odd_shift_phase_repair_exact(self) -> None:
        # donor_start=20 (even), target_shift=31 (ODD!) -> forces C2 odd-parity phase-shift repair!
        stats = self._verify_layer_equivalence(layer_idx=8, target_shift=31)
        self.assertGreater(stats["global_phase_shift_repairs"], 30)
        self.assertGreater(stats["swa_halo_rows"], 0)
        self.assertLessEqual(stats["swa_halo_rows"], 15)

    def test_c1_l20_uncompressed_reuse_exact(self) -> None:
        # L20 (C1, r=1) always satisfies Eq. (5) regardless of odd/even shift!
        stats = self._verify_layer_equivalence(layer_idx=20, target_shift=31)
        self.assertGreater(stats["global_reused_groups"], 60)
        self.assertEqual(stats["global_phase_shift_repairs"], 0)

    def test_multi_layer_stack_ab_standard_vs_redknot(self) -> None:
        torch.manual_seed(7)
        cfg = DeepSeekV41FlashConfig.tiny_for_test(sliding_window=16, index_topk=32)
        rc = RedKnotConfig(
            compaction_start_layer=3,
            retained_head_tokens=16,
            retained_tail_tokens=16,
            native_tail_tokens=16,
            selective_recompute_ratio=0.06,
            selective_block_size=32,
            min_compaction_skip_rows=32,
            min_compaction_skip_ratio=0.15,
            kernel_backend="torch",
        )
        # Representative layers spanning all bands: L0(SWA), L2(C2 src), L3(C2 consumer), L8(C2 src), L14(C2 src), L20(C1 src), L24(C1 indexer)
        layers = (0, 2, 3, 8, 9, 14, 20, 24, 39)
        std_stack = V41AttentionStack(backend="standard", config=cfg, redknot_config=rc, layer_ids=layers)
        rk_stack = V41AttentionStack(backend="redknot", config=cfg, redknot_config=rc, layer_ids=layers)
        rk_stack.load_state_dict(std_stack.state_dict())

        shared = torch.randn(256, cfg.hidden_size)
        donor_h = torch.cat([torch.randn(24, cfg.hidden_size), shared, torch.randn(16, cfg.hidden_size)], dim=0)
        target_h = torch.cat([torch.randn(31, cfg.hidden_size), shared.clone(), torch.randn(24, cfg.hidden_size)], dim=0)

        with torch.no_grad():
            _, d_ctx, _ = std_stack(donor_h, capture_donor=True, capture_source_id="s1")
            span = ReuseSpan(target_start=31, target_end=31 + 256, donor_start=24, donor_end=24 + 256, source_id="s1")
            out_rk, rk_ctx, stats = rk_stack(target_h, reuse_spans=(span,), donor_view=d_ctx.capture_view)

        self.assertEqual(out_rk.shape, target_h.shape)
        self.assertTrue(torch.isfinite(out_rk).all())
        self.assertIsNotNone(rk_ctx.compaction_plan)
        self.assertTrue(rk_ctx.compaction_plan.profitable)  # type: ignore[union-attr]
        # L0 & L2 ran dense; L3..L39 ran compacted_reuse; expired global banks were evicted!
        by_l = {s["layer_idx"]: s for s in stats}
        self.assertEqual(by_l[0]["mode"], "dense")
        self.assertEqual(by_l[2]["mode"], "dense")
        for l in (3, 8, 9, 14, 20, 24, 39):
            self.assertEqual(by_l[l]["mode"], "compacted_reuse")
            self.assertGreater(by_l[l]["skipped_rows"], 100)
        # Only L20 global bank should remain at exit (L2, L8, L14 auto-evicted)
        self.assertEqual(list(rk_ctx.global_kv_banks.keys()), [20])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for SM90 Triton dual-bank alignment test")
class TestGPUTritonDualBankAlignment(unittest.TestCase):
    def test_triton_sm90_vs_torch_exact_at_v41_full_dimensions(self) -> None:
        torch.manual_seed(123)
        device = torch.device("cuda:0")
        h, d = 64, 512  # Exact DeepSeek-V4.1-Flash H=64, D=512!
        scale = d ** -0.5
        sink = torch.randn(h, device=device, dtype=torch.float32) * 0.2

        # Run across two distinct sequence/bank shapes to verify dynamic kernel handles varying shapes cleanly
        for m, swa_n, g_n, k_swa, k_g in [(32, 192, 512, 128, 256), (48, 256, 1024, 128, 512)]:
            q = torch.randn(m, h, d, device=device, dtype=torch.bfloat16) * 0.5
            swa_kv = torch.randn(swa_n, 1, d, device=device, dtype=torch.bfloat16) * 0.5
            g_kv = torch.randn(g_n, 1, d, device=device, dtype=torch.bfloat16) * 0.5
            swa_idx = torch.randint(-8, swa_n, (m, k_swa), device=device, dtype=torch.int32)
            g_idx = torch.randint(-8, g_n, (m, k_g), device=device, dtype=torch.int32)

            out_tri, kname = dual_bank_sparse_attention(
                q, swa_kv, swa_idx, g_kv, g_idx, scale, attn_sink=sink, backend="triton_sm90"
            )
            out_ref = dual_bank_sparse_attention_torch(q, swa_kv, swa_idx, g_kv, g_idx, scale, attn_sink=sink)

            self.assertEqual(kname, "triton_sm90_dual_bank_dyn")
            diff = (out_tri.float() - out_ref.float()).abs()
            self.assertLess(diff.max().item(), 2.5e-2, f"Max BF16 diff too large: {diff.max().item()}")
            self.assertLess(diff.mean().item(), 2e-3, f"Mean BF16 diff too large: {diff.mean().item()}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
