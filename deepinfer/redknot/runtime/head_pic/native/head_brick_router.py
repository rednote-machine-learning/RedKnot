"""HeadBrick Router: permutation-balanced TP, critical-path scheduling & benefit-cost KV routing.

Implements Section 4.4 of LegoCache (OSDI 2027) uniformly for NVIDIA H800/L20Y (NVLink/RDMA)
and Huawei Ascend 950DT (HCCS/RoCE) deployments:
  1. Static load-time channel permutation to eliminate global-head TP stragglers.
  2. Analytical transfer benefit-cost threshold rho* = 1 - S_b / (BW * T_rebuild(b))
     with 4-tier critical-path priority queue (P1..P4) and layer-deadline fallback.
  3. Compaction-aware, run-affinity admission scheduler for multi-agent DAG concurrency.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import time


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
    "h800_l20y": HardwareLinkProfile(
        name="8x NVIDIA L20Y / H800 (SM90)",
        accelerator="nvidia",
        intra_node_bw_gbps=256.0,
        inter_node_bw_gbps=64.0,
        prefill_tflops_eff=320.0,
        hbm_bw_gbps=2400.0,
        allreduce_latency_us=18.0,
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
    "ascend950dt": HardwareLinkProfile(
        name="8x Huawei Ascend 950DT (CANN 9.3)",
        accelerator="ascend",
        intra_node_bw_gbps=220.0,
        inter_node_bw_gbps=64.0,
        prefill_tflops_eff=540.0,
        hbm_bw_gbps=3200.0,
        allreduce_latency_us=22.0,
    ),
}


@dataclass(frozen=True)
class ModelHeadLayout:
    model_name: str
    num_layers: int
    shallow_layers: int
    global_layers: tuple[int, ...]
    local_layers: tuple[int, ...]
    global_bytes_per_token: int
    local_bytes_per_token: int
    swa_window: int = 128

    @property
    def local_memory_fraction(self) -> float:
        tot = self.global_bytes_per_token + self.local_bytes_per_token
        return self.local_bytes_per_token / max(1, tot)


DEEPSEEK_V41_FLASH_LAYOUT = ModelHeadLayout(
    model_name="DeepSeek-V4.1-Flash-1017",
    num_layers=40,
    shallow_layers=3,
    global_layers=(8, 14, 20),
    local_layers=tuple(range(3, 40)),
    # L8/14 (C2 ratio=2: 512 B/tok prenorm + 4096 B/tok raw) + L20 (C1: 1024 B/tok shared)
    global_bytes_per_token=10240,
    # 37 SWA layers x 512 dim x 2B BF16 = 37,888 B/tok (~78.7% of total deep state)
    local_bytes_per_token=37 * 512 * 2,
    swa_window=128,
)


def compute_balanced_tp_permutation(global_heads_by_layer: dict[int, list[int]],
                                    num_kv_heads: int, tp_size: int) -> dict[int, list[int]]:
    """Compute zero-runtime-overhead load-time KV head permutation across TP ranks.

    Assigns global heads round-robin across `tp_size` ranks first, then fills
    remaining slots evenly with local heads so per-rank recovery work is balanced.
    """
    if tp_size <= 0 or num_kv_heads % tp_size != 0:
        raise ValueError("num_kv_heads must be divisible by positive tp_size")
    slots_per_rank = num_kv_heads // tp_size
    perms: dict[int, list[int]] = {}
    rank_global_load = [0] * tp_size
    for layer in sorted(global_heads_by_layer):
        g_set = sorted(set(int(h) for h in global_heads_by_layer[layer]))
        l_set = [h for h in range(num_kv_heads) if h not in g_set]
        buckets: list[list[int]] = [[] for _ in range(tp_size)]
        for h in g_set:
            # Pick the least-loaded rank with remaining capacity.
            r = min(
                (i for i in range(tp_size) if len(buckets[i]) < slots_per_rank),
                key=lambda i: (len(buckets[i]), rank_global_load[i], i),
            )
            buckets[r].append(h)
            rank_global_load[r] += 1
        l_iter = iter(l_set)
        for r in range(tp_size):
            while len(buckets[r]) < slots_per_rank:
                buckets[r].append(next(l_iter))
        perms[layer] = [h for bucket in buckets for h in bucket]
    return perms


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
    peer_rank: int = 0


@dataclass(frozen=True)
class TransferDecision:
    brick_id: str
    action: str          # "transfer", "local_rebuild_benefit", "local_rebuild_deadline"
    priority_tier: int   # 1=P1(crit,local), 2=P2(crit,global), 3=P3(noncrit,local), 4=P4(noncrit,global), 5=skip
    rho_star: float
    benefit: float
    transfer_time_s: float
    bytes_transferred: int


class BenefitCostTransferRouter:
    """Analytical HeadBrick Router (LegoCache Algorithm 2, Eqs. 1-2)."""

    def __init__(self, bandwidth_gbps: float = 64.0):
        if bandwidth_gbps <= 0:
            raise ValueError("bandwidth_gbps must be positive")
        self.bandwidth_bytes_per_s = float(bandwidth_gbps) * 1e9

    def transfer_time_s(self, size_bytes: int) -> float:
        return float(size_bytes) / self.bandwidth_bytes_per_s

    def overwrite_threshold(self, size_bytes: int, rebuild_time_s: float) -> float:
        if rebuild_time_s <= 0:
            return 0.0
        t_xfer = self.transfer_time_s(size_bytes)
        return 1.0 - (t_xfer / rebuild_time_s)

    def benefit(self, size_bytes: int, rebuild_time_s: float, overwrite_ratio: float) -> float:
        t_xfer = self.transfer_time_s(size_bytes)
        if t_xfer <= 0:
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

    def schedule_bricks(self, bricks: list[BrickDescriptor] | tuple[BrickDescriptor, ...],
                        *, overlap_budget_s: float = 0.0) -> tuple[list[TransferDecision], dict]:
        """Schedule remote KV brick transfers in P1->P4 order with deadline fallback."""
        queue_heap: list[tuple[int, float, int, BrickDescriptor, float, float, float]] = []
        decisions: list[TransferDecision] = []
        skipped_bytes = 0
        for seq, b in enumerate(bricks):
            t_xfer = self.transfer_time_s(b.size_bytes)
            rho_star = self.overwrite_threshold(b.size_bytes, b.rebuild_time_s)
            ben = self.benefit(b.size_bytes, b.rebuild_time_s, b.overwrite_ratio)
            if b.overwrite_ratio >= rho_star or ben <= 0.0:
                decisions.append(TransferDecision(
                    brick_id=b.brick_id,
                    action="local_rebuild_benefit",
                    priority_tier=5,
                    rho_star=round(rho_star, 4),
                    benefit=round(ben, 4),
                    transfer_time_s=t_xfer,
                    bytes_transferred=0,
                ))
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
                decisions.append(TransferDecision(
                    brick_id=b.brick_id,
                    action="local_rebuild_deadline",
                    priority_tier=tier,
                    rho_star=round(rho_star, 4),
                    benefit=round(ben, 4),
                    transfer_time_s=t_xfer,
                    bytes_transferred=0,
                ))
                skipped_bytes += b.size_bytes
                continue
            clock_s += t_xfer
            transferred_bytes += b.size_bytes
            decisions.append(TransferDecision(
                brick_id=b.brick_id,
                action="transfer",
                priority_tier=tier,
                rho_star=round(rho_star, 4),
                benefit=round(ben, 4),
                transfer_time_s=t_xfer,
                bytes_transferred=b.size_bytes,
            ))

        total_bytes = sum(b.size_bytes for b in bricks)
        summary = dict(
            total_bricks=len(bricks),
            transferred_bricks=sum(1 for d in decisions if d.action == "transfer"),
            local_rebuild_benefit=sum(1 for d in decisions if d.action == "local_rebuild_benefit"),
            local_rebuild_deadline=deadline_fallbacks,
            total_candidate_bytes=total_bytes,
            transferred_bytes=transferred_bytes,
            saved_bytes=skipped_bytes,
            traffic_reduction_pct=round(100.0 * skipped_bytes / max(1, total_bytes), 2),
            total_transfer_time_s=round(clock_s, 6),
        )
        return decisions, summary


class CompactionAwareAdmissionQueue:
    """DAG critical-path & run-affinity priority selector for queued requests.

    Avoids starving older tasks via bounded age promotion while keeping sibling
    subagents sharing warm HBM segments clustered together to prevent LRU thrashing.
    """

    def __init__(self, *, max_age_boost_s: float = 15.0):
        self.max_age_boost_s = float(max_age_boost_s)
        self._buffer: list[tuple[float, object]] = []
        self.stats = dict(
            enqueued=0,
            admitted=0,
            critical_path_admitted=0,
            affinity_hits=0,
        )

    def push(self, item) -> None:
        self._buffer.append((time.monotonic(), item))
        self.stats["enqueued"] += 1

    def __len__(self) -> int:
        return len(self._buffer)

    def pop_best(self, *, active_runs: set[str], warm_runs: set[str]) -> object | None:
        if not self._buffer:
            return None
        now = time.monotonic()
        best_idx = 0
        best_key = None
        for idx, (enq_t, item) in enumerate(self._buffer):
            ctx = getattr(item, "context", {}) or {}
            req = getattr(item, "request", None)
            run_id = ctx.get("run_id") or (getattr(req, "prefix_scope", None) if req is not None else None) or "global"
            is_crit = 1 if ctx.get("critical_path") else 0
            in_active = 1 if run_id in active_runs else 0
            in_warm = 1 if run_id in warm_runs else 0
            age = now - enq_t
            starved = 1 if age >= self.max_age_boost_s else 0
            # Higher tuple wins: prevent starvation first, then critical path, then warm-cache affinity, then FIFO.
            key = (starved, is_crit, in_active, in_warm, -enq_t)
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx
        _, chosen = self._buffer.pop(best_idx)
        ctx = getattr(chosen, "context", {}) or {}
        req = getattr(chosen, "request", None)
        run_id = ctx.get("run_id") or (getattr(req, "prefix_scope", None) if req is not None else None) or "global"
        self.stats["admitted"] += 1
        if ctx.get("critical_path"):
            self.stats["critical_path_admitted"] += 1
        if run_id in active_runs or run_id in warm_runs:
            self.stats["affinity_hits"] += 1
        return chosen
