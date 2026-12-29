"""Multi-rank Gloo regression test for asymmetric sharded HBM eviction lockstep.

Reproduces the exact 8-rank B=16 crash pattern where:
  - Under sharded_capture=True, one rank (e.g. rank world-1) holds slightly more
    sharded HBM bytes than peers.
  - On a fresh-only step (has_reuse=False, has_fresh=True) with _directory_dirty=True,
    only that rank's local free_bytes crosses below est_need.
  - Before the fix, only that rank entered evict_lru_to_free() -> cp_page_store.evict()
    and deadlocked permanently on Gloo all_gather_object while peer ranks proceeded to
    NCCL capture_boundary_sketch / DeepEP dispatch.
"""
from __future__ import annotations

import os
from pathlib import Path
import socket
import sys
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT),):
    if p not in sys.path:
        sys.path.insert(0, p)

from deepinfer.redknot.runtime.head_pic.native.cp_page_store import CPPageStore
from deepinfer.redknot.runtime.head_pic.native.full_compute_registry import FullComputeRegistry
from deepinfer.redknot.runtime.head_pic.native.cow_store import CowTensorPageStore
from deepinfer.redknot.runtime.head_pic.pages import HeadPageAllocator


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_doc(doc_id: str, start: int = 0, end: int = 128) -> dict:
    return {
        "mechanism_material_key": f"doc-{doc_id}",
        "material_version": "v1",
        "source_event_ref": f"ev-{doc_id}",
        "material_start": start,
        "material_end": end,
        "input_start": start,
        "input_end": end,
    }


def _make_frame(req_id: str, run_id: str, doc: dict) -> dict:
    return {
        "request_uid": req_id,
        "native_request_id": req_id,
        "run_id": run_id,
        "q_start": doc["input_start"],
        "q_end": doc["input_end"],
        "input_ids": list(range(100, 100 + doc["input_end"])),
        "documents": [doc],
    }


def _worker(rank: int, world: int, port: int, ssd_base: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    try:
        # Tight uniform capacity: 128 KiB per rank
        cap = 128 * 1024
        alloc = HeadPageAllocator({r: cap for r in range(world)})
        local_store = CowTensorPageStore(alloc, {r: "cpu" for r in range(world)}, {})
        cp_store = CPPageStore(local_store, group=dist.group.WORLD)
        reg = FullComputeRegistry(
            alloc,
            cp_store,
            model_id="deepseek-v4.1-flash-test",
            rank=rank,
            first_layer=3,
            last_layer=5,
            window_size=128,
            retained_tail_tokens=16,
            global_sources={4: 1},
            sharded_capture=True,
            ssd_dir=os.path.join(ssd_base, f"rank_{rank}"),
            device=torch.device("cpu"),
        )

        # Publish 4 bundles where rank 3 (the heaviest shard!) owns EXTRA sharded pages
        # so ONLY rank 3 crosses the HBM pressure threshold, WITHOUT syncing directory!
        # Each tensor [128, 32] bfloat16 = 8192 bytes (8 KiB).
        for b_idx in range(4):
            run_id = f"run-{b_idx}"
            req_id = f"req-{b_idx}"
            doc = _make_doc(f"b{b_idx}", 0, 128)
            frame = _make_frame(req_id, run_id, doc)
            pos = torch.arange(128, dtype=torch.int64)
            # Replicated global_raw (8 KiB on every rank)
            reg.publish(
                frame=frame, document=doc, kind="global_raw", layer=4,
                payload=torch.ones((128, 32), dtype=torch.bfloat16) * (b_idx + 1),
                row_material_positions=range(128), source_positions=pos,
                producer_event_ref=f"ev-g-{b_idx}", owner_rank=None,
            )
            # Skewed sharded swa_normalized: owned ONLY by rank (world - 1) = rank 3!
            # Adds +16 KiB ONLY on rank 3 per bundle (total on rank 3 = 96 KiB vs 32 KiB on ranks 0..2).
            for lyr in (3, 5):
                if rank == world - 1:
                    reg.publish(
                        frame=frame, document=doc, kind="swa_normalized", layer=lyr,
                        payload=torch.ones((128, 32), dtype=torch.bfloat16) * (b_idx + 10),
                        row_material_positions=range(128), source_positions=pos,
                        producer_event_ref=f"ev-s-{b_idx}-{lyr}", owner_rank=world - 1,
                    )
                else:
                    reg.publish_sharded_remote(
                        frame=frame, document=doc, kind="swa_normalized", layer=lyr,
                        material_start=0, material_end=128,
                        producer_event_ref=f"ev-s-{b_idx}-{lyr}",
                        owner_rank=world - 1, nbytes_per_row=64,
                    )
            reg.apply_completions({"completed_requests": [
                {"request_uid": req_id, "native_request_id": req_id, "finished_epoch_ns": 1000 + b_idx}
            ]})

        # Intentionally DO NOT call synchronize_directory() yet!
        # Check asymmetry: rank 3 has free=32 KiB, ranks 0..2 have local free=96 KiB.
        local_free = alloc.rank_budgets()[rank]["free_bytes"]
        if rank == world - 1:
            assert local_free == 32 * 1024, f"rank 3 expected 32KiB free, got {local_free}"
        else:
            assert local_free == 96 * 1024, f"rank {rank} expected 96KiB free, got {local_free}"

        # TEST 1: global_min_free_bytes() MUST return 32 KiB identically on ALL ranks!
        gmin = reg.global_min_free_bytes()
        assert gmin == 32 * 1024, f"rank {rank} global_min_free_bytes={gmin} != 32768"

        # TEST 2: Multi-iteration evict_lru_to_free(target=72 KiB) while _directory_dirty=True!
        # Ranks 0..2 ALREADY have 96 KiB >= 72 KiB locally, while rank 3 needs 2 bundles evicted
        # (32 KiB + 24 KiB + 24 KiB = 80 KiB >= 72 KiB).
        # Must NOT deadlock and ALL ranks must evict the EXACT same 2 bundles!
        evicted = reg.evict_lru_to_free(72 * 1024, active_run_ids=("run-3",))
        assert len(evicted) == 2, f"rank {rank} expected 2 evicted bundles, got {len(evicted)}"
        all_ev = [None] * world
        dist.all_gather_object(all_ev, evicted)
        assert len(set(all_ev)) == 1, f"Ranks evicted different bundles: {all_ev}"
        assert reg.global_min_free_bytes() >= 72 * 1024

        # TEST 3: Publish a new unsynced skewed bundle in run-99, then call evict_run("run-99")
        # directly WITHOUT prior synchronize_directory() -> must NOT deadlock!
        doc99 = _make_doc("b99", 0, 128)
        frame99 = _make_frame("req-99", "run-99", doc99)
        if rank == world - 1:
            reg.publish(
                frame=frame99, document=doc99, kind="swa_normalized", layer=3,
                payload=torch.ones((128, 32), dtype=torch.bfloat16),
                row_material_positions=range(128), source_positions=torch.arange(128),
                producer_event_ref="ev-s-99", owner_rank=world - 1,
            )
        else:
            reg.publish_sharded_remote(
                frame=frame99, document=doc99, kind="swa_normalized", layer=3,
                material_start=0, material_end=128,
                producer_event_ref="ev-s-99", owner_rank=world - 1, nbytes_per_row=64,
            )
        rec99 = reg.evict_run("run-99", include_uncompleted=True)
        assert rec99["evicted_bundles"] == 1

        # TEST 4: Offload run-2 to SSD (skewed shard on rank 3), fill HBM back up,
        # then restore_bundle_from_ssd -> triggers lockstep eviction across all 4 ranks!
        reg.ensure_directory_synced()
        off = reg.offload_run_to_ssd("run-2", evict_from_hbm=True, async_write=True)
        assert off["offloaded_bundles"] == 1
        bid2 = off["offloaded_bundle_ids"][0]
        # Fill rank 3 to 16 KiB free (while ranks 0..2 have >80 KiB free)
        for k in range(2):
            dk = _make_doc(f"fill{k}", 0, 128)
            fk = _make_frame(f"req-fill{k}", f"run-fill{k}", dk)
            for lyr in (3, 5):
                if rank == world - 1:
                    reg.publish(
                        frame=fk, document=dk, kind="swa_normalized", layer=lyr,
                        payload=torch.ones((128, 32), dtype=torch.bfloat16),
                        row_material_positions=range(128), source_positions=torch.arange(128),
                        producer_event_ref=f"ev-fill-{k}-{lyr}", owner_rank=world - 1,
                    )
                else:
                    reg.publish_sharded_remote(
                        frame=fk, document=dk, kind="swa_normalized", layer=lyr,
                        material_start=0, material_end=128,
                        producer_event_ref=f"ev-fill-{k}-{lyr}", owner_rank=world - 1, nbytes_per_row=64,
                    )
            reg.apply_completions({"completed_requests": [
                {"request_uid": f"req-fill{k}", "native_request_id": f"req-fill{k}", "finished_epoch_ns": 2000 + k}
            ]})
        restored = reg.restore_bundle_from_ssd(bid2, target_device=torch.device("cpu"))
        assert restored is not None, f"rank {rank} restore failed"
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_cp_asymmetric_shard_eviction_lockstep() -> None:
    port = _free_port()
    with tempfile.TemporaryDirectory(prefix="rk-cp-lockstep-") as ssd_base:
        mp.spawn(_worker, args=(4, port, ssd_base), nprocs=4, join=True)


if __name__ == "__main__":
    test_cp_asymmetric_shard_eviction_lockstep()
    print("PASS: 4-rank CP asymmetric-shard eviction lockstep (all 4 scenarios verified)")
