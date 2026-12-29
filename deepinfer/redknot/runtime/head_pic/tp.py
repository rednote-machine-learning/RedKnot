"""Cost-aware TP scheduling of (bank, query-head, span) work.

The plan accounts for shared physical-page loads once per destination rank.
It changes neither Qhead ownership in an existing DP engine nor GPU residency:
the execution adapter must perform every declared transfer and head operation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Tuple

from .model import HeadWork, PhysicalPageKey, digest


@dataclass(frozen=True)
class RankBudget:
    rank: int
    initial_cost: float = 0.0
    load_bytes_per_cost_unit: float = 1e9
    peer_bytes_per_cost_unit: float = 1e9

    def __post_init__(self):
        if (type(self.rank) is not int or self.rank < 0
                or not math.isfinite(self.initial_cost) or self.initial_cost < 0
                or any(not math.isfinite(x) or x <= 0 for x in
                       (self.load_bytes_per_cost_unit, self.peer_bytes_per_cost_unit))):
            raise ValueError("Explicit rank work and calibrated positive bandwidth required")


@dataclass(frozen=True)
class PageTransfer:
    key: PhysicalPageKey
    src_rank: int
    dst_rank: int
    nbytes: int


@dataclass(frozen=True)
class HeadAssignment:
    work: HeadWork
    rank: int
    mode: str
    estimated_cost: float
    first_load_pages: Tuple[PhysicalPageKey, ...]
    transfers: Tuple[PageTransfer, ...]


@dataclass(frozen=True)
class TPHeadPlan:
    assignments: Tuple[HeadAssignment, ...]
    rank_costs: Tuple[Tuple[int, float], ...]
    rank_new_page_bytes: Tuple[Tuple[int, int], ...]
    transfers: Tuple[PageTransfer, ...]
    cost_unit: str
    actual_GPU_execution: bool = False

    @property
    def estimated_makespan(self):
        return max((value for _, value in self.rank_costs), default=0.0)

    def batches(self):
        """Each batch contains exact logical Qhead IDs, without padding."""
        groups = {}
        for assignment in self.assignments:
            w = assignment.work
            key = (assignment.rank, w.layer, w.bank, w.token_start, w.token_end,
                   assignment.mode, tuple(sorted(w.required_pages)))
            groups.setdefault(key, []).append(w.query_head)
        return tuple(dict(rank=k[0], layer=k[1], bank=k[2], token_start=k[3], token_end=k[4],
                          mode=k[5], page_signature=digest([asdict(p) for p in k[6]]),
                          query_heads=tuple(sorted(v)))
                     for k, v in sorted(groups.items()))


class TPHeadScheduler:
    def __init__(self, ranks, allocator, *, cost_unit="seconds", page_correction_cost=None):
        self.ranks = tuple(sorted(ranks, key=lambda r: r.rank))
        if not self.ranks or len({r.rank for r in self.ranks}) != len(self.ranks):
            raise ValueError("Distinct actual TP rank budgets required")
        self.allocator, self.cost_unit = allocator, cost_unit
        self.page_correction_cost = dict(page_correction_cost or {})
        if any(not math.isfinite(v) or v < 0 for v in self.page_correction_cost.values()):
            raise ValueError("Page correction costs must be finite and nonnegative")

    def plan(self, works):
        works = tuple(works)
        if len({w.work_id for w in works}) != len(works):
            raise ValueError("One logical head work item cannot be scheduled twice")
        identities = [(w.layer, w.bank, w.query_head, w.token_start, w.token_end) for w in works]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate bank/head/span under different work IDs")
        snapshot = self.allocator.rank_budgets() if hasattr(self.allocator, "rank_budgets") else self.allocator.snapshot()["by_rank"]
        if any(r.rank not in snapshot for r in self.ranks):
            raise ValueError("TP ranks must have physical-page admission budgets")
        costs = {r.rank: r.initial_cost for r in self.ranks}
        imported = {r.rank: set() for r in self.ranks}
        loaded = {r.rank: set() for r in self.ranks}
        new_bytes = {r.rank: 0 for r in self.ranks}
        ready = {}
        for key in {p for w in works for p in w.required_pages}:
            copies = {r.rank: self.allocator.peek(r.rank, key) for r in self.ranks}
            ready[key] = {rank: value for rank, value in copies.items() if value is not None}
            if len({v.nbytes for v in ready[key].values()}) > 1:
                raise ValueError("Physical page replicas disagree on their byte size")

        assignments, all_transfers = [], {}
        # Large miss work is assigned first. Placement uses projected *cost*,
        # never an equal-head-count assumption or a fictional TP=DP mapping.
        for work in sorted(works, key=lambda w: (-w.dense_compute_cost, w.work_id)):
            choices = []
            for rank in self.ranks:
                options = [("compute", work.dense_compute_cost, (), (), 0)]
                if work.allow_reuse and work.required_pages and all(ready[p] for p in work.required_pages):
                    transfers, first, extra_bytes, page_cost = [], [], 0, 0.0
                    for key in work.required_pages:
                        resident = ready[key].get(rank.rank)
                        if resident is None and key not in imported[rank.rank]:
                            src = min(ready[key])
                            size = ready[key][src].nbytes
                            extra_bytes += size
                            transfers.append(PageTransfer(key, src, rank.rank, size))
                            page_cost += size / rank.peer_bytes_per_cost_unit
                        if key not in loaded[rank.rank]:
                            size = next(iter(ready[key].values())).nbytes
                            first.append(key)
                            page_cost += size / rank.load_bytes_per_cost_unit
                            page_cost += self.page_correction_cost.get(key, 0.0)
                    if new_bytes[rank.rank] + extra_bytes <= snapshot[rank.rank]["free_bytes"]:
                        options.append(("reuse", work.reuse_compute_cost + work.correction_cost + page_cost,
                                        tuple(first), tuple(transfers), extra_bytes))
                for mode, cost, first, transfers, extra in options:
                    projected = dict(costs);projected[rank.rank] += cost
                    score = (max(projected.values()), sum(projected.values()), extra,
                             0 if mode == "reuse" else 1, rank.rank)
                    choices.append((score, rank.rank, mode, cost, first, transfers, extra))
            _, rank, mode, cost, first, transfers, extra = min(choices, key=lambda x: x[0])
            assignment = HeadAssignment(work, rank, mode, cost, first, transfers)
            assignments.append(assignment);costs[rank] += cost;new_bytes[rank] += extra
            if mode == "reuse":
                loaded[rank].update(work.required_pages)
                for item in transfers:
                    imported[rank].add(item.key)
                    all_transfers[item.dst_rank, item.key] = item
        return TPHeadPlan(tuple(assignments), tuple(sorted(costs.items())), tuple(sorted(new_bytes.items())),
                          tuple(all_transfers.values()), self.cost_unit)


def verify_execution_receipt(plan, receipt):
    """Accept actual narrow-head execution, not padded work or page readiness.

    Does not compare floating-point model outputs or execute a reference pass.
    The backend reports the exact work IDs/head counts actually submitted.
    """
    if not isinstance(receipt, dict) or receipt.get("backend_kind") not in ("cpu_fixture", "real_backend"):
        raise ValueError("Explicit execution backend receipt required")
    if receipt.get("tp_collective_executed") is not True:
        raise ValueError("An assignment plan is not a TP execution receipt")
    actual = receipt.get("work", [])
    by_id = {row.get("work_id"): row for row in actual}
    if len(by_id) != len(actual) or set(by_id) != {a.work.work_id for a in plan.assignments}:
        raise ValueError("TP execution omitted or duplicated logical head work")
    batches = receipt.get("execution_batches", [])
    batch_by_id = {row.get("batch_id"): row for row in batches}
    if len(batch_by_id) != len(batches) or not batches:
        raise ValueError("Distinct actual execution batch receipts required")
    seen = set()
    assignments = {a.work.work_id:a for a in plan.assignments}
    for batch in batches:
        ids = tuple(batch.get("work_ids", ()))
        if not ids or len(set(ids)) != len(ids) or any(i in seen or i not in assignments for i in ids):
            raise ValueError("Execution batches omit or duplicate work ownership")
        rows = [assignments[i] for i in ids]
        heads = tuple(sorted(a.work.query_head for a in rows))
        if len(set(heads)) != len(heads) or tuple(batch.get("query_heads", ())) != heads or batch.get("kernel_query_heads") != len(heads):
            raise ValueError("Actual kernel executes padded or different heads")
        expected = rows[0]
        for a in rows:
            w = a.work
            if (a.rank != expected.rank or w.layer != expected.work.layer or w.bank != expected.work.bank
                    or w.token_start != expected.work.token_start or w.token_end != expected.work.token_end
                    or batch.get("rank") != a.rank or batch.get("layer") != w.layer
                    or batch.get("bank") != w.bank or batch.get("token_start") != w.token_start
                    or batch.get("token_end") != w.token_end):
                raise ValueError("Actual TP execution batch mixes different bank/head spans")
        seen.update(ids)
    if seen != set(assignments):
        raise ValueError("Actual TP batches do not cover every assigned work item")
    for assignment in plan.assignments:
        row, work = by_id[assignment.work.work_id], assignment.work
        if (row.get("rank") != assignment.rank or row.get("layer") != work.layer
                or row.get("bank") != work.bank or row.get("query_head") != work.query_head
                or row.get("mode") != assignment.mode
                or row.get("execution_batch_id") not in batch_by_id
                or work.work_id not in batch_by_id[row["execution_batch_id"]]["work_ids"]):
            raise ValueError("Actual bank/head/rank work differs or executes padded heads")
    return dict(verified=True, actual_work_items=len(actual),
                actual_GPU_execution=receipt.get("actual_GPU_execution") is True,
                numeric_reference_passes=0)
