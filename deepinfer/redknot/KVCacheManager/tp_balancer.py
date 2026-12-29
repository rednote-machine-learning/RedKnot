"""Head-Level Tensor-Parallel (TP) Load Balancing for RedKnot-MLA.

Unifies both static and dynamic TP head balancing mechanisms from the Technical Report:
  1. **Static Load-Time Head Permutation** (`compute_balanced_tp_permutation`):
       Zero-runtime-overhead channel permutation distributing global-attention heads evenly
       across all `tp_size` ranks first, then filling remaining slots with local heads,
       eliminating global-head TP stragglers across Ascend 950DT / NVIDIA H200 / L20Y nodes.
  2. **Dynamic Cost-Aware Head Scheduler** (`DynamicTPHeadScheduler`):
       Assigns `(bank, query_head, token_span)` work items across TP ranks minimizing makespan
       while accounting for shared physical-page transfer deduplication (a remote page needed
       by multiple heads assigned to the same destination rank is transferred AT MOST ONCE!).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch

from .paging import PageKey


def compute_balanced_tp_permutation(
    global_heads_by_layer: dict[int, list[int] | tuple[int, ...]],
    *,
    num_heads: int = 64,
    tp_size: int = 8,
) -> dict[int, list[int]]:
    """Compute zero-runtime-overhead load-time head permutation balancing global heads across TP ranks."""
    if tp_size <= 0 or num_heads <= 0 or num_heads % tp_size != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by positive tp_size ({tp_size})")
    slots_per_rank = num_heads // tp_size
    perms: dict[int, list[int]] = {}
    cumulative_global_load = [0] * tp_size

    for layer in sorted(global_heads_by_layer):
        g_set = sorted(set(int(h) for h in global_heads_by_layer[layer]))
        if any(h < 0 or h >= num_heads for h in g_set):
            raise ValueError(f"Head index out of [0, {num_heads}) at layer {layer}")
        l_set = [h for h in range(num_heads) if h not in g_set]
        buckets: list[list[int]] = [[] for _ in range(tp_size)]
        for h in g_set:
            # Greedy least-loaded rank with remaining slot capacity (balances both per-layer & cumulative load)
            r = min(
                (i for i in range(tp_size) if len(buckets[i]) < slots_per_rank),
                key=lambda i: (len(buckets[i]), cumulative_global_load[i], i),
            )
            buckets[r].append(h)
            cumulative_global_load[r] += 1
        l_iter = iter(l_set)
        for r in range(tp_size):
            while len(buckets[r]) < slots_per_rank:
                buckets[r].append(next(l_iter))
        perms[layer] = [h for bucket in buckets for h in bucket]
    return perms


def tp_load_imbalance_report(
    global_heads_by_layer: dict[int, list[int] | tuple[int, ...]],
    *,
    num_heads: int = 64,
    tp_size: int = 8,
    permutations: dict[int, list[int]] | None = None,
) -> dict[str, Any]:
    """Compare per-rank global-head load before vs. after static TP head permutation."""
    slots = num_heads // tp_size
    before = [0] * tp_size
    after = [0] * tp_size
    for layer, g_heads in global_heads_by_layer.items():
        g_set = set(int(h) for h in g_heads)
        for h in g_set:
            before[h // slots] += 1
        perm = permutations[layer] if (permutations and layer in permutations) else list(range(num_heads))
        for new_pos, orig_h in enumerate(perm):
            if orig_h in g_set:
                after[new_pos // slots] += 1

    def _imbalance(loads: list[int]) -> float:
        avg = sum(loads) / max(1, len(loads))
        return round((max(loads) - avg) / max(1e-9, avg), 4) if avg > 0 else 0.0

    return {
        "tp_size": tp_size,
        "num_heads": num_heads,
        "before_rank_loads": before,
        "after_rank_loads": after,
        "before_imbalance": _imbalance(before),
        "after_imbalance": _imbalance(after),
    }


def apply_head_permutation(tensor: torch.Tensor, permutation: list[int] | tuple[int, ...], *, head_dim_axis: int = 0) -> torch.Tensor:
    """Permute weight/projection head slices at model load time (ACLNN-safe for Ascend NPU & FP8)."""
    idx = torch.tensor(permutation, dtype=torch.long, device=tensor.device)
    src = tensor.contiguous() if tensor.storage_offset() != 0 else tensor
    if src.dtype.itemsize == 1 and src.dtype not in (torch.uint8, torch.int8, torch.bool):
        orig_dtype = src.dtype
        return src.contiguous().view(torch.uint8).index_select(head_dim_axis, idx).contiguous().view(orig_dtype)
    return src.index_select(head_dim_axis, idx).contiguous()


@dataclass(frozen=True)
class RankBudget:
    rank: int
    initial_cost: float = 0.0
    load_bytes_per_cost_unit: float = 1e9
    peer_bytes_per_cost_unit: float = 1e9

    def __post_init__(self) -> None:
        if (
            self.rank < 0
            or not math.isfinite(self.initial_cost)
            or self.initial_cost < 0.0
            or self.load_bytes_per_cost_unit <= 0.0
            or self.peer_bytes_per_cost_unit <= 0.0
        ):
            raise ValueError("RankBudget requires nonnegative rank/initial_cost and positive bandwidth")


@dataclass(frozen=True)
class HeadWorkItem:
    """One schedulable attention unit `(layer, bank, head_idx, span)` with page dependencies."""

    work_id: str
    layer_idx: int
    bank: str  # "swa" | "global"
    head_idx: int
    token_start: int
    token_end: int
    compute_cost: float
    required_pages: tuple[PageKey, ...] = ()
    page_nbytes: int = 0


@dataclass(frozen=True)
class ScheduledPageTransfer:
    key: PageKey
    src_rank: int
    dst_rank: int
    nbytes: int


@dataclass(frozen=True)
class TPWorkPlan:
    """Balanced TP head assignment and deduplicated page transfer schedule."""

    assignments: dict[int, tuple[HeadWorkItem, ...]]
    transfers: tuple[ScheduledPageTransfer, ...]
    rank_costs: dict[int, float]
    makespan: float
    imbalance_ratio: float


class DynamicTPHeadScheduler:
    """Cost-aware LPT (Longest-Processing-Time) TP head balancer with page-transfer deduplication."""

    def __init__(self, rank_budgets: list[RankBudget] | tuple[RankBudget, ...]) -> None:
        if not rank_budgets:
            raise ValueError("At least one RankBudget is required")
        self.budgets = {b.rank: b for b in rank_budgets}
        if len(self.budgets) != len(rank_budgets):
            raise ValueError("Duplicate rank IDs in RankBudget list")

    def plan(
        self,
        works: list[HeadWorkItem] | tuple[HeadWorkItem, ...],
        *,
        page_owners: dict[PageKey, set[int]] | None = None,
        page_sizes: dict[PageKey, int] | None = None,
    ) -> TPWorkPlan:
        """Assign works to TP ranks minimizing makespan; count shared page transfers once per rank."""
        owners = page_owners or {}
        sizes = page_sizes or {}

        rank_costs = {r: float(b.initial_cost) for r, b in self.budgets.items()}
        rank_works: dict[int, list[HeadWorkItem]] = {r: [] for r in self.budgets}
        # Pages already resident or already scheduled to be transferred to each rank
        rank_resident: dict[int, set[PageKey]] = {r: set() for r in self.budgets}
        for pk, rset in owners.items():
            for r in rset:
                if r in rank_resident:
                    rank_resident[r].add(pk)

        scheduled_transfers: dict[tuple[PageKey, int], ScheduledPageTransfer] = {}

        # Sort heaviest work items first (LPT heuristic guarantees tight makespan bound)
        ordered = sorted(works, key=lambda w: (-w.compute_cost, w.layer_idx, w.bank, w.head_idx, w.work_id))

        for item in ordered:
            best_rank: int | None = None
            best_total_cost = float("inf")
            best_new_transfers: list[ScheduledPageTransfer] = []

            for rank, budget in sorted(self.budgets.items()):
                extra_xfer_cost = 0.0
                new_xfers: list[ScheduledPageTransfer] = []
                for pk in item.required_pages:
                    if pk in rank_resident[rank]:
                        continue
                    src_candidates = sorted(owners.get(pk, ()))
                    nbytes = int(sizes.get(pk, item.page_nbytes))
                    if src_candidates:
                        # Pick lowest-ID source rank (deterministic)
                        src = src_candidates[0]
                        extra_xfer_cost += nbytes / budget.peer_bytes_per_cost_unit
                        new_xfers.append(ScheduledPageTransfer(key=pk, src_rank=src, dst_rank=rank, nbytes=nbytes))
                    else:
                        extra_xfer_cost += nbytes / budget.load_bytes_per_cost_unit

                cand_cost = rank_costs[rank] + float(item.compute_cost) + extra_xfer_cost
                if cand_cost < best_total_cost:
                    best_total_cost = cand_cost
                    best_rank = rank
                    best_new_transfers = new_xfers

            assert best_rank is not None
            rank_costs[best_rank] = best_total_cost
            rank_works[best_rank].append(item)
            for xf in best_new_transfers:
                rank_resident[best_rank].add(xf.key)
                scheduled_transfers.setdefault((xf.key, best_rank), xf)

        makespan = max(rank_costs.values()) if rank_costs else 0.0
        avg = sum(rank_costs.values()) / max(1, len(rank_costs))
        imbalance = round((makespan - avg) / max(1e-9, avg), 4) if avg > 0 else 0.0
        return TPWorkPlan(
            assignments={r: tuple(ws) for r, ws in rank_works.items()},
            transfers=tuple(scheduled_transfers.values()),
            rank_costs={r: round(c, 6) for r, c in rank_costs.items()},
            makespan=round(makespan, 6),
            imbalance_ratio=imbalance,
        )
