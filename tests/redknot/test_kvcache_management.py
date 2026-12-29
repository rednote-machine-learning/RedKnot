"""Comprehensive tests for `redknot_kvcache_management` + Real Multi-Rank P2P + 3-Layer E2E.

Verifies:
  1. Strict decoupling (imports neither `multi_agents`, `redknot_attention`, nor `capsule`).
  2. Head-Level Paging: separate SWA/Global bank accounting, lease-protected LRU, 0-byte release_run.
  3. Sparse Page-Level CoW: untouched pages zero-copy shared, canonical pages strictly immutable.
  4. Static TP Head Permutation (eliminates stragglers to 0.0 imbalance across 8 ranks) &
     Dynamic Cost-Aware TP Scheduler (deduplicates shared remote page transfers per rank).
  5. Analytical Benefit-Cost Transfer Router (rho* skip, P1..P4 tiers, deadline fallback) &
     CompactionAwareAdmissionQueue.
  6. REAL 2-Rank Multi-Process `torch.distributed` (Gloo) P2P KV Page Transfer via
     `DistributedKVTransferEngine` (`dist.batch_isend_irecv`).
  7. Full 3-Layer Closed-Loop Integration:
       Layer 1 (`multi_agents` HackID + SSD Safetensors prefetch)
         -> Layer 3 (`redknot_kvcache_management` HeadPagePool + SSDBackedPagePoolBridge)
         -> Layer 2 (`redknot_attention` RedKnotAttention vs StandardV41Attention exact match!)
"""
from __future__ import annotations

import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest

import torch
import torch.multiprocessing as mp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepinfer.redknot.KVCacheManager import (  # noqa: E402
    DEEPSEEK_V41_FLASH_MEMORY_LAYOUT,
    BenefitCostTransferRouter,
    BrickDescriptor,
    CapacityError,
    CompactionAwareAdmissionQueue,
    DistributedKVTransferEngine,
    DynamicTPHeadScheduler,
    HeadPagePool,
    HeadWorkItem,
    PageKey,
    PeerTransferOp,
    RankBudget,
    SSDBackedPagePoolBridge,
    apply_head_permutation,
    compute_balanced_tp_permutation,
    tp_load_imbalance_report,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _p2p_worker(rank: int, world_size: int, port: int, result_queue) -> None:
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        pool = HeadPagePool(budget_bytes=64 << 20, page_tokens=128, device="cpu")
        k_swa = PageKey(run_id="r-p2p", source_id="docA", bank="swa_normalized", layer_idx=8, page_idx=0, ratio=1)
        k_glb = PageKey(run_id="r-p2p", source_id="docA", bank="global_prenorm", layer_idx=8, page_idx=0, ratio=2)

        # Deterministic ground-truth payloads
        torch.manual_seed(999)
        expected_swa = torch.randn(128, 64, dtype=torch.bfloat16)
        expected_glb = torch.randn(64, 64, dtype=torch.bfloat16)

        if rank == 0:
            pool.admit_page(k_swa, expected_swa, token_start=0, token_end=128)
            pool.admit_page(k_glb, expected_glb, token_start=0, token_end=128)

        ops = [
            PeerTransferOp(k_swa, src_rank=0, dst_rank=1, shape=(128, 64), dtype=torch.bfloat16, token_start=0, token_end=128),
            PeerTransferOp(k_glb, src_rank=0, dst_rank=1, shape=(64, 64), dtype=torch.bfloat16, token_start=0, token_end=128),
        ]
        engine = DistributedKVTransferEngine(pool)
        receipt = engine.execute_batch(ops)

        exact_ok = True
        if rank == 1:
            rec_swa = pool.get_page(k_swa)
            rec_glb = pool.get_page(k_glb)
            exact_ok = (
                rec_swa is not None
                and rec_glb is not None
                and torch.equal(rec_swa.tensor, expected_swa)
                and torch.equal(rec_glb.tensor, expected_glb)
            )
        # Verify zero leaked leases on both ranks!
        leaks = pool.stats()["active_leases"]
        result_queue.put((rank, receipt, exact_ok, leaks))
    finally:
        dist.destroy_process_group()


class TestDecouplingAndPagingCoW(unittest.TestCase):
    def test_zero_circular_coupling_on_import(self) -> None:
        loaded = set(sys.modules.keys())
        self.assertFalse(any(m == "multi_agents" or m.startswith("multi_agents.") for m in loaded))
        self.assertFalse(any(m == "redknot_attention" or m.startswith("redknot_attention.") for m in loaded))
        self.assertFalse(any(m == "capsule" or m.startswith("capsule.") for m in loaded))

    def test_head_level_paging_lru_lease_protection_and_zero_leak(self) -> None:
        # Budget = 20 KB -> holds 2 pages of 8 KB each; 3rd triggers LRU eviction unless leased!
        pool = HeadPagePool(budget_bytes=20 * 1024, page_tokens=32, device="cpu")
        t1 = torch.ones((32, 64), dtype=torch.float32)  # 8192 B
        t2 = torch.ones((32, 64), dtype=torch.float32) * 2.0
        t3 = torch.ones((32, 64), dtype=torch.float32) * 3.0

        k1 = PageKey("run1", "src1", "swa_normalized", layer_idx=5, page_idx=0)
        k2 = PageKey("run1", "src1", "global_prenorm", layer_idx=8, page_idx=0, ratio=2)
        k3 = PageKey("run1", "src1", "swa_normalized", layer_idx=6, page_idx=0)

        pool.admit_page(k1, t1, token_start=0, token_end=32)
        pool.admit_page(k2, t2, token_start=0, token_end=64)
        self.assertEqual(pool.stats()["bytes_by_bank"]["swa_normalized"], 8192)
        self.assertEqual(pool.stats()["bytes_by_bank"]["global_prenorm"], 8192)

        # Pin BOTH pages with a read lease -> admitting k3 must fail with CapacityError
        lease = pool.acquire_lease([k1, k2], purpose="test_pin")
        with self.assertRaises(CapacityError):
            pool.admit_page(k3, t3, token_start=0, token_end=32)
        pool.release_lease(lease.lease_id)

        # Now touch k1 so k2 is LRU, admit k3 -> k2 evicted!
        _ = pool.get_page(k1)
        pool.admit_page(k3, t3, token_start=0, token_end=32)
        self.assertIsNone(pool.get_page(k2, touch=False))
        self.assertIsNotNone(pool.get_page(k1, touch=False))
        self.assertEqual(pool.stats()["pages_evicted_lru"], 1)

        # Release entire run -> strictly 0 bytes remaining
        rel = pool.release_run("run1")
        self.assertEqual(rel["freed_pages"], 2)
        self.assertEqual(pool.stats()["used_bytes"], 0)
        self.assertEqual(pool.stats()["resident_pages"], 0)

    def test_sparse_page_level_cow_immutability_and_cleanup(self) -> None:
        pool = HeadPagePool(budget_bytes=1 << 20, page_tokens=32, device="cpu")
        seq = torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8)
        keys = pool.admit_sequence(run_id="r-cow", source_id="doc0", bank="global_prenorm", layer_idx=8, tensor=seq, ratio=1)
        self.assertEqual(len(keys), 2)

        orig_p0 = pool.get_page(keys[0]).tensor.clone()  # type: ignore[union-attr]
        orig_p1_ptr = pool.get_page(keys[1]).tensor.untyped_storage().data_ptr()  # type: ignore[union-attr]

        cow = pool.create_cow_view("req-A", run_id="r-cow")
        # Modify ONLY page 0; page 1 stays zero-copy shared!
        cow.write_page(keys[0], lambda buf: buf.mul_(10.0))

        # Canonical donor page 0 must be completely untouched
        self.assertTrue(torch.equal(pool.get_page(keys[0]).tensor, orig_p0))  # type: ignore[union-attr]
        # Private view sees modified page 0 AND exact same storage pointer for untouched page 1!
        self.assertTrue(torch.equal(cow.read_page(keys[0]), orig_p0 * 10.0))
        self.assertEqual(cow.read_page(keys[1]).untyped_storage().data_ptr(), orig_p1_ptr)
        self.assertEqual(pool.stats()["cow_clones"], 1)

        # Releasing req-A frees ONLY private page 0; canonical pages remain intact
        rel_req = cow.release()
        self.assertEqual(rel_req["freed_pages"], 1)
        self.assertEqual(pool.stats()["resident_pages"], 2)


class TestTPBalancerAndTransferRouter(unittest.TestCase):
    def test_static_tp_permutation_eliminates_global_head_stragglers(self) -> None:
        # Skewed worst-case: all 16 global heads concentrated on Ranks 0 & 1 out of 8 TP ranks!
        skewed = {l: list(range(0, 16)) for l in (8, 14, 20)}
        perms = compute_balanced_tp_permutation(skewed, num_heads=64, tp_size=8)
        report = tp_load_imbalance_report(skewed, num_heads=64, tp_size=8, permutations=perms)
        self.assertGreater(report["before_imbalance"], 2.0)  # Severe straggler before permutation
        self.assertEqual(report["after_imbalance"], 0.0)  # Perfect 0.0 imbalance after permutation!
        self.assertEqual(report["after_rank_loads"], [6] * 8)

        # Weight permutation preserves exact row set
        w = torch.arange(64 * 4, dtype=torch.float32).reshape(64, 4)
        wp = apply_head_permutation(w, perms[8], head_dim_axis=0)
        self.assertEqual(wp.shape, w.shape)
        self.assertTrue(torch.equal(wp[0], w[perms[8][0]]))

    def test_dynamic_tp_scheduler_balances_and_deduplicates_shared_pages(self) -> None:
        budgets = [RankBudget(rank=r, peer_bytes_per_cost_unit=1e9) for r in range(4)]
        sched = DynamicTPHeadScheduler(budgets)
        shared_pk = PageKey("r1", "s1", "global_prenorm", layer_idx=8, page_idx=0, ratio=2)

        # 8 heads all need the SAME shared page owned only by rank 0
        works = [
            HeadWorkItem(f"w{h}", layer_idx=8, bank="global", head_idx=h, token_start=0, token_end=128,
                         compute_cost=1.0, required_pages=(shared_pk,), page_nbytes=10_000_000)
            for h in range(8)
        ]
        plan = sched.plan(works, page_owners={shared_pk: {0}}, page_sizes={shared_pk: 10_000_000})
        self.assertLessEqual(plan.imbalance_ratio, 0.05)
        # Each destination rank != 0 transfers shared_pk AT MOST ONCE (not once per head!)
        dst_ranks = [xf.dst_rank for xf in plan.transfers]
        self.assertEqual(len(dst_ranks), len(set(dst_ranks)))

    def test_benefit_cost_router_and_admission_queue(self) -> None:
        self.assertGreater(DEEPSEEK_V41_FLASH_MEMORY_LAYOUT.local_memory_fraction, 0.75)
        router = BenefitCostTransferRouter(bandwidth_gbps=64.0)  # 64 GB/s
        bricks = [
            # High overwrite ratio (0.95) -> skip transfer, rebuild locally!
            BrickDescriptor("b_skip", "c1", True, 64_000_000, overwrite_ratio=0.95, rebuild_time_s=0.005, layer_idx=8, deadline_s=0.02, is_critical_path=True),
            # Critical local (P1) -> transferred first
            BrickDescriptor("b_p1", "c1", True, 64_000_000, overwrite_ratio=0.10, rebuild_time_s=0.010, layer_idx=8, deadline_s=0.005, is_critical_path=True),
            # Critical global (P2) -> transferred second
            BrickDescriptor("b_p2", "c1", False, 64_000_000, overwrite_ratio=0.05, rebuild_time_s=0.010, layer_idx=8, deadline_s=0.005, is_critical_path=True),
            # Non-critical global (P4) with tight deadline -> hits deadline fallback!
            BrickDescriptor("b_dead", "c2", False, 64_000_000, overwrite_ratio=0.05, rebuild_time_s=0.010, layer_idx=8, deadline_s=0.0025, is_critical_path=False),
        ]
        decisions, summary = router.schedule_bricks(bricks)
        by_id = {d.brick_id: d for d in decisions}
        self.assertEqual(by_id["b_skip"].action, "local_rebuild_benefit")
        self.assertEqual(by_id["b_p1"].action, "transfer")
        self.assertEqual(by_id["b_p1"].priority_tier, 1)
        self.assertEqual(by_id["b_p2"].action, "transfer")
        self.assertEqual(by_id["b_p2"].priority_tier, 2)
        self.assertEqual(by_id["b_dead"].action, "local_rebuild_deadline")
        self.assertEqual(summary["transferred_bricks"], 2)

        q = CompactionAwareAdmissionQueue(max_age_boost_s=10.0)
        q.push({"id": "noncrit", "context": {"run_id": "cold", "critical_path": False}})
        q.push({"id": "crit", "context": {"run_id": "warm", "critical_path": True}})
        best = q.pop_best(active_runs=set(), warm_runs={"warm"})
        self.assertEqual(best["id"], "crit")


class TestDistributedP2PTransfer(unittest.TestCase):
    def test_real_two_rank_gloo_p2p_kv_brick_transfer(self) -> None:
        port = _find_free_port()
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [ctx.Process(target=_p2p_worker, args=(r, 2, port, q)) for r in range(2)]
        for p in procs:
            p.start()
        results = [q.get(timeout=30) for _ in range(2)]
        for p in procs:
            p.join(timeout=30)
            self.assertEqual(p.exitcode, 0)

        by_rank = {r: (rec, ok, leaks) for r, rec, ok, leaks in results}
        self.assertEqual(by_rank[0][0]["pages_sent"], 2)
        self.assertEqual(by_rank[1][0]["pages_received"], 2)
        self.assertTrue(by_rank[1][1], "Rank 1 received KV pages must match Rank 0 bit-exactly!")
        self.assertEqual(by_rank[0][2], 0)
        self.assertEqual(by_rank[1][2], 0)


class TestThreeLayerClosedLoopIntegration(unittest.TestCase):
    def test_harness_ssd_to_page_pool_to_redknot_attention_exact_e2e(self) -> None:
        """Closed-loop test across ALL 3 decoupled layers (Layer 1 -> Layer 3 -> Layer 2)."""
        from deepinfer.redknot.TransparentModule.hack_id_registry import make_hack_id
        from deepinfer.redknot.TransparentModule.ssd_kv_cache import SSDHBMKVCacheManager
        from deepinfer.model_executor.layers.redknot_attention import (
            AttentionContext,
            DeepSeekV41FlashConfig,
            InMemoryDonorKVView,
            RedKnotConfig,
            ReuseSpan,
            build_attention,
            compact_rows,
            plan_l3_compaction,
        )

        torch.manual_seed(2026)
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
        std_l8 = build_attention("standard", config=cfg, layer_idx=8, redknot_config=rc)
        rk_l8 = build_attention("redknot", config=cfg, layer_idx=8, redknot_config=rc)
        rk_l8.load_state_dict(std_l8.state_dict())

        shared = torch.randn(128, cfg.hidden_size)
        donor_h = torch.cat([torch.randn(20, cfg.hidden_size), shared, torch.randn(12, cfg.hidden_size)], dim=0)
        # Odd shift (31) forces BOTH C2 odd-parity repair AND SWA halo rotation!
        target_h = torch.cat([torch.randn(31, cfg.hidden_size), shared.clone(), torch.randn(20, cfg.hidden_size)], dim=0)

        with tempfile.TemporaryDirectory() as ssd_dir, torch.no_grad():
            # Step 1 (Layer 2 donor capture -> Layer 3 HeadPagePool -> Layer 1 SSD .safetensors)
            cap = InMemoryDonorKVView()
            std_l8(donor_h, AttentionContext(seq_len=donor_h.shape[0], positions=torch.arange(donor_h.shape[0]), capture_view=cap, capture_source_id="repo0"))

            producer_pool = HeadPagePool(budget_bytes=64 << 20, page_tokens=32, device="cpu")
            SSDBackedPagePoolBridge.admit_flat_tensors_to_pool(
                producer_pool, cap.export_flat_tensors(source_id="repo0"), run_id="run-3layer", source_id="repo0"
            )
            ssd_mgr = SSDHBMKVCacheManager(ssd_dir, hbm_budget_bytes=64 << 20, target_device="cpu")
            try:
                hack_id = make_hack_id("shared-repo-content", kind="repo", run_id="run-3layer")
                offload_rec = SSDBackedPagePoolBridge.offload_to_ssd(
                    producer_pool, ssd_mgr, run_id="run-3layer", source_id="repo0", hack_id=hack_id
                )
                self.assertTrue(Path(offload_rec["blob_path"]).is_file())

                # Step 2 (Layer 1 async lookahead prefetch -> Layer 3 consumer HeadPagePool)
                tickets = ssd_mgr.prefetch_batch([hack_id])
                self.assertEqual(tickets[0].status, "prefetching")

                consumer_pool = HeadPagePool(budget_bytes=64 << 20, page_tokens=32, device="cpu")
                donor_view, counts = SSDBackedPagePoolBridge.load_prefetched_into_pool(
                    consumer_pool, ssd_mgr, run_id="run-3layer", source_id="repo0", hack_id=hack_id
                )
                self.assertGreater(counts["swa_pages"], 0)
                self.assertGreater(counts["global_raw_pages"], 0)

                # Step 3 (Layer 2 RedKnotAttention consuming Layer-3 PagedDonorKVView vs Standard baseline)
                std_out = std_l8(target_h, AttentionContext(seq_len=target_h.shape[0], positions=torch.arange(target_h.shape[0])))
                span = ReuseSpan(target_start=31, target_end=31 + 128, donor_start=20, donor_end=20 + 128, source_id="repo0")
                plan = plan_l3_compaction(target_h.shape[0], [span], cfg=rc)
                rk_ctx = AttentionContext(
                    seq_len=target_h.shape[0],
                    positions=torch.arange(target_h.shape[0]),
                    reuse_spans=(span,),
                    donor_view=donor_view,
                    compaction_plan=plan,
                )
                rk_out = rk_l8(compact_rows(target_h, plan), rk_ctx)
                expected_live = std_out.output.index_select(0, plan.live_rows_tensor(target_h.device))
                max_diff = (rk_out.output - expected_live).abs().max().item()
                self.assertLess(max_diff, 1e-4, f"3-layer closed-loop diverged: max_diff={max_diff}")

                # Step 4: Deterministic 0-byte reclamation across all pools
                consumer_pool.release_run("run-3layer")
                producer_pool.release_run("run-3layer")
                self.assertEqual(consumer_pool.stats()["used_bytes"], 0)
                self.assertEqual(producer_pool.stats()["used_bytes"], 0)
            finally:
                ssd_mgr.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
