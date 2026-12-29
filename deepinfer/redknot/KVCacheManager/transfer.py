"""Analytical Benefit-Cost KV Brick Router & Real Distributed P2P KV Transfer Engine.

Combines:
  1. **Hardware Link Profiles & DeepSeek-V4.1-Flash Memory Layout** (`ascend950dt`, `h200`, `h800_l20y`)
  2. **BenefitCostTransferRouter**:
       - Analytical overwrite threshold: rho* = 1 - S_b / (BW * T_rebuild(b))
       - 4-tier critical-path priority queue (P1: critical local, P2: critical global,
         P3: non-critical local, P4: non-critical global) + layer-deadline local-rebuild fallback.
  3. **CompactionAwareAdmissionQueue**:
       - DAG critical-path + warm-run affinity + bounded starvation prevention.
  4. **DistributedKVTransferEngine**:
       - Real cross-rank asynchronous P2P KV page transfer via `torch.distributed.batch_isend_irecv`
         (supports Gloo CPU, NCCL NVIDIA CUDA, and HCCL Ascend NPU) with lease pinning on source
         ranks and atomic admission into destination `HeadPagePool`.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import time
from typing import Any

import torch

from .paging import HeadPagePool, PageKey, PagingError


@dataclass(frozen=True)
class HardwareLinkProfile:
    name: str
    accelerator: str
    intra_node_bw_gbps: float
    inter_node_bw_gbps: float
    prefill_tflops_eff: float
    hbm_bw_gbps: float
    allreduce_latency_us: float


HARDWARE_PROFILES: dict[str, HardwareLinkProfile] = {
    "ascend950dt": HardwareLinkProfile(
        name="8x Huawei Ascend 950DT (CANN 9.3)",
        accelerator="ascend",
        intra_node_bw_gbps=220.0,
        inter_node_bw_gbps=64.0,
        prefill_tflops_eff=540.0,
        hbm_bw_gbps=3200.0,
        allreduce_latency_us=22.0,
    ),
    "h200": HardwareLinkProfile(
        name="8x NVIDIA H200 (SM90)",
        accelerator="nvidia",
        intra_node_bw_gbps=450.0,
        inter_node_bw_gbps=64.0,
        prefill_tflops_eff=600.0,
        hbm_bw_gbps=4800.0,
        allreduce_latency_us=12.0,
    ),
    "h800_l20y": HardwareLinkProfile(
        name="8x NVIDIA L20Y / H800 (SM90)",
        accelerator="nvidia",
        intra_node_bw_gbps=256.0,
        inter_node_bw_gbps=64.0,
        prefill_tflops_eff=320.0,
        hbm_bw_gbps=2400.0,
        allreduce_latency_us=18.0,
    ),
}


@dataclass(frozen=True)
class ModelKVMemoryLayout:
    model_name: str
    num_layers: int
    shallow_layers: int
    global_source_layers: tuple[int, ...]
    local_deep_layers: tuple[int, ...]
    global_bytes_per_token: int
    local_bytes_per_token: int
    swa_window: int = 128

    @property
    def local_memory_fraction(self) -> float:
        tot = self.global_bytes_per_token + self.local_bytes_per_token
        return self.local_bytes_per_token / max(1, tot)


DEEPSEEK_V41_FLASH_MEMORY_LAYOUT = ModelKVMemoryLayout(
    model_name="DeepSeek-V4.1-Flash",
    num_layers=40,
    shallow_layers=3,
    global_source_layers=(8, 14, 20),
    local_deep_layers=tuple(range(3, 40)),
    # L8/14 (C2 r=2: 512 B/tok prenorm + 4096 B/tok raw) + L20 (C1: 1024 B/tok shared)
    global_bytes_per_token=10240,
    # 37 SWA layers x 512 dim x 2B BF16 = 37,888 B/tok (~78.7% of deep KV state)
    local_bytes_per_token=37 * 512 * 2,
    swa_window=128,
)


@dataclass(frozen=True)
class BrickDescriptor:
    brick_id: str
    chunk_id: str
    is_local: bool
    size_bytes: int
    overwrite_ratio: float
    rebuild_time_s: float
    layer_idx: int
    deadline_s: float
    is_critical_path: bool = False
    src_rank: int = 0
    dst_rank: int = 0


@dataclass(frozen=True)
class TransferDecision:
    brick_id: str
    action: str  # "transfer" | "local_rebuild_benefit" | "local_rebuild_deadline"
    priority_tier: int  # 1=P1(crit,local), 2=P2(crit,global), 3=P3(noncrit,local), 4=P4(noncrit,global), 5=skip
    rho_star: float
    benefit: float
    transfer_time_s: float
    bytes_transferred: int


class BenefitCostTransferRouter:
    """Analytical RedKnot-MLA Transfer Router (rho* threshold + P1..P4 priority + deadline fallback)."""

    def __init__(self, bandwidth_gbps: float = 64.0) -> None:
        if bandwidth_gbps <= 0.0:
            raise ValueError("bandwidth_gbps must be positive")
        self.bandwidth_bytes_per_s = float(bandwidth_gbps) * 1e9

    def transfer_time_s(self, size_bytes: int) -> float:
        return float(size_bytes) / self.bandwidth_bytes_per_s

    def overwrite_threshold(self, size_bytes: int, rebuild_time_s: float) -> float:
        if rebuild_time_s <= 0.0:
            return 0.0
        return 1.0 - (self.transfer_time_s(size_bytes) / rebuild_time_s)

    def benefit(self, size_bytes: int, rebuild_time_s: float, overwrite_ratio: float) -> float:
        t_xfer = self.transfer_time_s(size_bytes)
        if t_xfer <= 0.0:
            return float("inf")
        return ((1.0 - overwrite_ratio) * rebuild_time_s) / t_xfer - 1.0

    @staticmethod
    def priority_tier(is_critical: bool, is_local: bool) -> int:
        if is_critical and is_local:
            return 1
        if is_critical and not is_local:
            return 2
        if not is_critical and is_local:
            return 3
        return 4

    def schedule_bricks(
        self,
        bricks: list[BrickDescriptor] | tuple[BrickDescriptor, ...],
        *,
        overlap_budget_s: float = 0.0,
    ) -> tuple[list[TransferDecision], dict[str, Any]]:
        """Schedule remote KV brick transfers in P1 -> P4 order with layer-deadline fallback."""
        queue_heap: list[tuple[int, float, int, BrickDescriptor, float, float, float]] = []
        decisions: list[TransferDecision] = []
        skipped_bytes = 0

        for seq, b in enumerate(bricks):
            t_xfer = self.transfer_time_s(b.size_bytes)
            rho_star = self.overwrite_threshold(b.size_bytes, b.rebuild_time_s)
            ben = self.benefit(b.size_bytes, b.rebuild_time_s, b.overwrite_ratio)
            if b.overwrite_ratio >= rho_star or ben <= 0.0:
                decisions.append(
                    TransferDecision(
                        brick_id=b.brick_id,
                        action="local_rebuild_benefit",
                        priority_tier=5,
                        rho_star=round(rho_star, 4),
                        benefit=round(ben, 4),
                        transfer_time_s=t_xfer,
                        bytes_transferred=0,
                    )
                )
                skipped_bytes += b.size_bytes
                continue
            tier = self.priority_tier(b.is_critical_path, b.is_local)
            heapq.heappush(queue_heap, (tier, b.deadline_s, seq, b, rho_star, ben, t_xfer))

        clock_s = 0.0
        transferred_bytes = 0
        deadline_fallbacks = 0
        while queue_heap:
            tier, _, _, b, rho_star, ben, t_xfer = heapq.heappop(queue_heap)
            effective_finish = max(0.0, clock_s + t_xfer - overlap_budget_s)
            if b.deadline_s > 0.0 and effective_finish > b.deadline_s:
                deadline_fallbacks += 1
                decisions.append(
                    TransferDecision(
                        brick_id=b.brick_id,
                        action="local_rebuild_deadline",
                        priority_tier=tier,
                        rho_star=round(rho_star, 4),
                        benefit=round(ben, 4),
                        transfer_time_s=t_xfer,
                        bytes_transferred=0,
                    )
                )
                skipped_bytes += b.size_bytes
                continue
            clock_s += t_xfer
            transferred_bytes += b.size_bytes
            decisions.append(
                TransferDecision(
                    brick_id=b.brick_id,
                    action="transfer",
                    priority_tier=tier,
                    rho_star=round(rho_star, 4),
                    benefit=round(ben, 4),
                    transfer_time_s=t_xfer,
                    bytes_transferred=b.size_bytes,
                )
            )

        total_bytes = sum(b.size_bytes for b in bricks)
        summary = {
            "total_bricks": len(bricks),
            "transferred_bricks": sum(1 for d in decisions if d.action == "transfer"),
            "local_rebuild_benefit": sum(1 for d in decisions if d.action == "local_rebuild_benefit"),
            "local_rebuild_deadline": deadline_fallbacks,
            "total_candidate_bytes": total_bytes,
            "transferred_bytes": transferred_bytes,
            "saved_bytes": skipped_bytes,
            "traffic_reduction_pct": round(100.0 * skipped_bytes / max(1, total_bytes), 2),
            "total_transfer_time_s": round(clock_s, 6),
        }
        return decisions, summary


class CompactionAwareAdmissionQueue:
    """DAG critical-path & warm-run affinity scheduler with bounded starvation prevention."""

    def __init__(self, *, max_age_boost_s: float = 15.0) -> None:
        self.max_age_boost_s = float(max_age_boost_s)
        self._buffer: list[tuple[float, Any]] = []
        self.stats = {
            "enqueued": 0,
            "admitted": 0,
            "critical_path_admitted": 0,
            "affinity_hits": 0,
        }

    def push(self, item: Any) -> None:
        self._buffer.append((time.monotonic(), item))
        self.stats["enqueued"] += 1

    def __len__(self) -> int:
        return len(self._buffer)

    def pop_best(self, *, active_runs: set[str], warm_runs: set[str]) -> Any | None:
        if not self._buffer:
            return None
        now = time.monotonic()
        best_idx = 0
        best_key = None
        for idx, (enq_t, item) in enumerate(self._buffer):
            ctx = item.get("context", item) if isinstance(item, dict) else (getattr(item, "context", {}) or {})
            run_id = ctx.get("run_id") or "global"
            is_crit = 1 if ctx.get("critical_path") else 0
            in_active = 1 if run_id in active_runs else 0
            in_warm = 1 if run_id in warm_runs else 0
            starved = 1 if (now - enq_t) >= self.max_age_boost_s else 0
            key = (starved, is_crit, in_active, in_warm, -enq_t)
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx
        _, chosen = self._buffer.pop(best_idx)
        ctx = chosen.get("context", chosen) if isinstance(chosen, dict) else (getattr(chosen, "context", {}) or {})
        run_id = ctx.get("run_id") or "global"
        self.stats["admitted"] += 1
        if ctx.get("critical_path"):
            self.stats["critical_path_admitted"] += 1
        if run_id in active_runs or run_id in warm_runs:
            self.stats["affinity_hits"] += 1
        return chosen


@dataclass(frozen=True)
class PeerTransferOp:
    """One concrete cross-rank KV page transfer executed by `DistributedKVTransferEngine`."""

    page_key: PageKey
    src_rank: int
    dst_rank: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    token_start: int
    token_end: int


class DistributedKVTransferEngine:
    """Real multi-rank asynchronous P2P KV page transfer engine (`batch_isend_irecv`).

    Works identically across Gloo (CPU), NCCL (NVIDIA CUDA), and HCCL (Ascend NPU):
      - Pins source pages via `HeadPagePool.acquire_lease` for the entire in-flight window.
      - Issues coalesced `dist.batch_isend_irecv` P2P operations across all participating ranks.
      - Atomically admits received tensors into the destination rank's `HeadPagePool`.
      - Guarantees lease cleanup in `finally:`.
    """

    def __init__(self, local_pool: HeadPagePool, *, group: Any = None) -> None:
        import torch.distributed as dist

        if not dist.is_initialized():
            raise PagingError("torch.distributed must be initialized before creating DistributedKVTransferEngine")
        self.pool = local_pool
        self.group = group
        self.rank = int(dist.get_rank(group))
        self.world_size = int(dist.get_world_size(group))
        self.backend = str(dist.get_backend(group))

    def execute_batch(self, ops: list[PeerTransferOp] | tuple[PeerTransferOp, ...]) -> dict[str, Any]:
        """Execute a globally ordered batch of cross-rank KV page transfers synchronously."""
        import torch.distributed as dist

        t0 = time.perf_counter()
        send_keys: list[PageKey] = []
        active_ops = [op for op in ops if op.src_rank != op.dst_rank]
        for op in active_ops:
            if op.src_rank == self.rank:
                send_keys.append(op.page_key)

        lease = self.pool.acquire_lease(send_keys, purpose="dist_p2p_send") if send_keys else None
        p2p_ops: list[Any] = []
        recv_buffers: list[tuple[PeerTransferOp, torch.Tensor]] = []
        bytes_sent = 0
        bytes_recv = 0

        try:
            for op in active_ops:
                src_global = op.src_rank if self.group is None else dist.get_global_rank(self.group, op.src_rank)
                dst_global = op.dst_rank if self.group is None else dist.get_global_rank(self.group, op.dst_rank)
                if op.src_rank == self.rank:
                    rec = self.pool.get_page(op.page_key, touch=True)
                    if rec is None:
                        raise PagingError(f"Rank {self.rank} missing source page {op.page_key} for P2P send")
                    t = rec.tensor.contiguous()
                    if tuple(t.shape) != tuple(op.shape) or t.dtype != op.dtype:
                        raise PagingError(
                            f"Source page {op.page_key} geometry {tuple(t.shape)}/{t.dtype} "
                            f"differs from transfer spec {op.shape}/{op.dtype}"
                        )
                    p2p_ops.append(dist.P2POp(dist.isend, t, dst_global, group=self.group))
                    bytes_sent += rec.nbytes
                elif op.dst_rank == self.rank:
                    buf = torch.empty(op.shape, dtype=op.dtype, device=self.pool.device)
                    p2p_ops.append(dist.P2POp(dist.irecv, buf, src_global, group=self.group))
                    recv_buffers.append((op, buf))
                    bytes_recv += int(buf.numel()) * int(buf.element_size())

            if p2p_ops:
                reqs = dist.batch_isend_irecv(p2p_ops)
                for req in reqs:
                    req.wait()

            # Atomically admit every received KV page into local destination pool
            for op, buf in recv_buffers:
                self.pool.admit_page(
                    op.page_key,
                    buf,
                    token_start=op.token_start,
                    token_end=op.token_end,
                )
        finally:
            if lease is not None:
                self.pool.release_lease(lease.lease_id)

        elapsed = max(1e-9, time.perf_counter() - t0)
        total_bytes = bytes_sent + bytes_recv
        return {
            "rank": self.rank,
            "world_size": self.world_size,
            "backend": self.backend,
            "active_ops": len(active_ops),
            "pages_sent": len(send_keys),
            "pages_received": len(recv_buffers),
            "bytes_sent": bytes_sent,
            "bytes_received": bytes_recv,
            "elapsed_s": round(elapsed, 6),
            "effective_bw_gbps": round((total_bytes / elapsed) / 1e9, 4),
        }
