"""Transactional coordinator for physical-page admission and actual TP execution.

Callbacks are explicit synchronous completion boundaries. The controller does
not call a model, copy a tensor, create a process group, or infer GPU completion.
All TP processes must participate inside the injected execution/abort dispatch.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import json
from threading import RLock
from types import MappingProxyType
from typing import Any, Protocol
from uuid import uuid4

from .model import PhysicalPageKey
from .pages import HeadPageAllocator, PageError, Residency, TransferPlan, ViewLease
from .tp import TPHeadPlan, TPHeadScheduler, verify_execution_receipt


class TransferCallback(Protocol):
    def __call__(self, plan: TransferPlan, source: Residency) -> tuple[str, dict]:
        """Retain a completed destination allocation; do not ack the allocator.

        Receipt: backend_kind, transfer_id, src_rank, dst_rank, physical_nbytes,
        and transfer_complete=True. Return only after its device copy is done.
        """
        ...


class TransferCleanupCallback(Protocol):
    def __call__(self, plan: TransferPlan, source: Residency, error: BaseException) -> dict:
        """Synchronize failed work and release its retained destination allocation.

        Receipt: backend_kind, transfer_id, transfer_quiescent=True, and
        destination_allocation_released=True. Do not change allocator state.
        """
        ...


class ExecuteCallback(Protocol):
    def __call__(self, plan: TPHeadPlan, leases_by_rank: Mapping[int, ViewLease], inputs: Any) -> dict:
        """Dispatch *all* actual TP workers and join/synchronize their execution.

        Transfer lists are drained because controller transfers already finished.
        Supply execution_complete=True plus the actual per-head batch/collective
        receipt required by verify_execution_receipt. Retain model results in
        the caller's explicit result sink; this callback returns only a receipt.
        """
        ...


class ExecutionAbortCallback(Protocol):
    def __call__(self, plan: TPHeadPlan, leases_by_rank: Mapping[int, ViewLease],
                 inputs: Any, error: BaseException) -> dict:
        """Join/terminate dispatched workers and synchronize outstanding consumers.

        Return backend_kind and execution_quiescent=True only after no worker
        can consume the leased pages. This is lifecycle cleanup, not inference.
        """
        ...


@dataclass(frozen=True)
class ExecutionResult:
    operation_id: str
    plan: TPHeadPlan
    execution_plan: TPHeadPlan
    execution_receipt: dict
    verification: dict
    transfer_receipts: tuple[dict, ...]
    execution_complete: bool = True
    status: str = "completed"

    @property
    def actual_GPU_execution(self):
        return self.verification["actual_GPU_execution"]


class ExecutionFailed(RuntimeError):
    """No success was certified; recovery_id identifies deliberately retained pins."""
    def __init__(self, operation_id, cause, cleanup_errors=(), recovery_id=None):
        self.operation_id = operation_id
        self.cause = cause
        self.cleanup_errors = tuple(cleanup_errors)
        self.recovery_id = recovery_id
        suffix = "" if recovery_id is None else "; cleanup recovery required: " + recovery_id
        super().__init__(type(cause).__name__ + ": " + str(cause) + suffix)


@dataclass
class _TransferState:
    plan: TransferPlan
    source: Residency
    issued: bool = False
    acknowledged: bool = False
    cleaned: bool = False


@dataclass
class _ExecutionState:
    operation_id: str
    plan: TPHeadPlan
    execution_plan: TPHeadPlan
    inputs: Any
    transfers: list[_TransferState] = field(default_factory=list)
    leases: dict[int, ViewLease] = field(default_factory=dict)
    transfer_receipts: list[dict] = field(default_factory=list)
    execution_issued: bool = False
    execution_verified: bool = False
    execution_quiescent: bool = False
    error: BaseException | None = None


def _receipt(value):
    if not isinstance(value, dict):
        raise ValueError("An explicit backend completion receipt is required")
    try:
        copied = json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("Backend receipt must contain JSON metadata only") from error
    if copied.get("backend_kind") not in ("cpu_fixture", "real_backend"):
        raise ValueError("Backend receipt must distinguish CPU fixtures from real backend work")
    if copied.get("actual_GPU_execution") is True and copied["backend_kind"] != "real_backend":
        raise ValueError("A CPU fixture cannot certify actual GPU execution")
    return copied


def _check_transfer_receipt(plan, receipt):
    copied = _receipt(receipt)
    if (copied.get("transfer_complete") is not True
            or copied.get("transfer_id") != plan.transfer_id
            or copied.get("src_rank") != plan.src_rank
            or copied.get("dst_rank") != plan.dst_rank
            or copied.get("physical_nbytes") != plan.nbytes):
        raise ValueError("Transfer requires actual completion bound to its ranks, ID and physical bytes")
    return copied


class HeadExecutionController:
    """One synchronous coordinator for an allocator and its TP scheduler.

    ``run`` schedules and executes once. ``recover`` retries resource cleanup
    only; it never retries a model request. Failed/uncertain cleanup retains
    reservations and pins, with a visible recovery handle. Callbacks must not
    acknowledge or release allocator state themselves.
    """
    def __init__(self, allocator: HeadPageAllocator, scheduler: TPHeadScheduler, *,
                 transfer: TransferCallback, cleanup_transfer: TransferCleanupCallback,
                 execute: ExecuteCallback, abort_execution: ExecutionAbortCallback):
        if scheduler.allocator is not allocator:
            raise ValueError("Scheduler and execution controller must share the same allocator")
        if any(not callable(callback) for callback in
               (transfer, cleanup_transfer, execute, abort_execution)):
            raise ValueError("Explicit transfer, cleanup, execution and abort callbacks required")
        self.allocator, self.scheduler = allocator, scheduler
        self.transfer, self.cleanup_transfer = transfer, cleanup_transfer
        self.execute_callback, self.abort_execution = execute, abort_execution
        self._lock = RLock()
        self._recoveries: dict[str, _ExecutionState] = {}

    def plan(self, works):
        """Pure placement; this creates no page reservation or backend operation."""
        with self._lock:
            return self.scheduler.plan(works)

    def run(self, works, inputs=None):
        with self._lock:
            return self.execute_plan(self.scheduler.plan(works), inputs)

    @staticmethod
    def _execution_plan(plan):
        if type(plan) is not TPHeadPlan or (not plan.assignments and plan.transfers):
            raise ValueError("A typed TP placement plan with actual transfer consumers is required")
        if any(a.work.bank not in ("global", "swa") or a.mode not in ("reuse", "compute")
               for a in plan.assignments):
            raise ValueError("Only explicit global/SWA attention assignments can execute")
        return replace(plan, transfers=(),
                       assignments=tuple(replace(a, transfers=()) for a in plan.assignments))

    def _reserve_transfers(self, state):
        seen = {}
        for request in state.plan.transfers:
            identity = (request.dst_rank, request.key)
            if identity in seen:
                if seen[identity] != request:
                    raise ValueError("Conflicting duplicate physical transfer in TP plan")
                continue
            seen[identity] = request
            if not any(a.mode == "reuse" and a.rank == request.dst_rank
                       and request.key in a.work.required_pages for a in state.plan.assignments):
                raise ValueError("Planned transfer is not consumed by a reuse assignment")
            source = self.allocator.peek(request.src_rank, request.key)
            if source is None or source.nbytes != request.nbytes:
                raise PageError("Scheduled transfer no longer has its exact ready physical source")
            plan = self.allocator.plan_transfer(request.src_rank, request.dst_rank, request.key,
                                                owner_id=state.operation_id)
            item = _TransferState(plan, source)
            state.transfers.append(item)
            if plan.status == "ALREADY_RESIDENT":
                item.acknowledged = True
            elif plan.status != "PLANNED" or plan.nbytes != request.nbytes:
                raise PageError("Transfer admission differs from the scheduled physical page")

    def _transfer_pages(self, state):
        # Admission for *all* unique imports happens first. No tensor copy starts
        # if a later rank cannot reserve its required capacity.
        for item in state.transfers:
            if item.acknowledged:
                continue
            source = self.allocator.peek(item.plan.src_rank, item.plan.key)
            if source is None or source.backend_handle != item.source.backend_handle:
                raise PageError("Transfer source invalidated or changed before issue")
            self.allocator.validate_lease(item.plan.source_lease_id)
            item.issued = True  # Even a raising callback may have issued work.
            result = self.transfer(item.plan, source)
            if not isinstance(result, tuple) or len(result) != 2:
                raise ValueError("Transfer callback must return (backend_handle, completion_receipt)")
            handle, receipt = result
            copied = _check_transfer_receipt(item.plan, receipt)
            ready = self.allocator.ack_transfer(item.plan.transfer_id, handle, copied)
            item.acknowledged = True
            state.transfer_receipts.append(copied)
            if ready.status != "ACKNOWLEDGED":
                raise PageError("Completed transfer became stale; it is cached but cannot execute")

    def _acquire_execution_views(self, state):
        by_rank: dict[int, dict[int, set[PhysicalPageKey]]] = {}
        for assignment in state.execution_plan.assignments:
            if assignment.mode == "reuse":
                work = assignment.work
                if not work.required_pages:
                    raise PageError("A reuse assignment must have physical page dependencies")
                by_rank.setdefault(assignment.rank, {}).setdefault(work.query_head, set()).update(work.required_pages)
        for rank, views in sorted(by_rank.items()):
            # Same Qhead across global/SWA banks or layers receives the union;
            # allocator pins each physical page once for this rank's lease.
            state.leases[rank] = self.allocator.acquire_view(rank,
                {head: tuple(sorted(keys)) for head, keys in views.items()},
                state.operation_id + "-rank-" + str(rank))

    def _release_execution_views(self, state):
        errors = []
        for rank, lease in tuple(state.leases.items()):
            try:
                self.allocator.release_lease(lease.lease_id)
                del state.leases[rank]
            except BaseException as error:
                errors.append(error)
        return errors

    def _cleanup(self, state):
        errors = []
        # Successful copies remain cache entries, including version-invalidated
        # entries that still require a real backend eviction acknowledgement.
        for item in state.transfers:
            if item.acknowledged or item.cleaned:
                continue
            try:
                if item.issued:
                    receipt = _receipt(self.cleanup_transfer(item.plan, item.source, state.error))
                    if (receipt.get("transfer_id") != item.plan.transfer_id
                            or receipt.get("transfer_quiescent") is not True
                            or receipt.get("destination_allocation_released") is not True):
                        raise ValueError("Failed transfer cleanup needs a bound quiescent/free acknowledgement")
                    self.allocator.fail_transfer(item.plan.transfer_id, receipt)
                else:
                    self.allocator.cancel_transfer(item.plan.transfer_id)
                item.cleaned = True
            except BaseException as error:
                errors.append(error)
        if state.execution_issued and not state.execution_verified and not state.execution_quiescent:
            try:
                receipt = _receipt(self.abort_execution(state.execution_plan,
                    MappingProxyType(dict(state.leases)), state.inputs, state.error))
                if receipt.get("execution_quiescent") is not True:
                    raise ValueError("Failed execution workers have not acknowledged quiescence")
                state.execution_quiescent = True
            except BaseException as error:
                errors.append(error)
        if not state.execution_issued or state.execution_verified or state.execution_quiescent:
            errors.extend(self._release_execution_views(state))
        return errors

    @staticmethod
    def _pending(state):
        return bool(state.leases
                    or any(not (item.acknowledged or item.cleaned) for item in state.transfers)
                    or (state.execution_issued and not state.execution_verified and not state.execution_quiescent))

    def execute_plan(self, plan, inputs=None):
        """Execute one plan once; no model/reference pass is retried on failure."""
        with self._lock:
            state = _ExecutionState("execution-" + uuid4().hex, plan,
                                    self._execution_plan(plan), inputs)
            if not plan.assignments:
                # Native prefix/no-PIC work belongs to the caller's normal path.
                # No fake TP collective or backend receipt is manufactured.
                return ExecutionResult(state.operation_id, plan, state.execution_plan,
                    dict(status="no_head_work", execution_complete=False,
                         tp_collective_executed=False, actual_GPU_execution=False,
                         backend_operations_executed=False),
                    dict(verified=False, actual_GPU_execution=False, reason="no_head_work"),
                    (), execution_complete=False, status="no_head_work")
            try:
                self._reserve_transfers(state)
                self._transfer_pages(state)
                self._acquire_execution_views(state)
                for lease in state.leases.values():
                    self.allocator.validate_lease(lease)
                state.execution_issued = True
                receipt = _receipt(self.execute_callback(state.execution_plan,
                    MappingProxyType(dict(state.leases)), inputs))
                if receipt.get("execution_complete") is not True or receipt.get("tp_collective_executed") is not True:
                    raise ValueError("Actual completed TP execution and collective receipt required")
                verification = verify_execution_receipt(state.execution_plan, receipt)
                if verification.get("verified") is not True:
                    raise ValueError("Actual TP execution could not be verified")
                state.execution_verified = True
                release_errors = self._release_execution_views(state)
                if release_errors:
                    raise release_errors[0]
                return ExecutionResult(state.operation_id, state.plan, state.execution_plan,
                    receipt, verification, tuple(state.transfer_receipts))
            except BaseException as error:
                state.error = error
                errors = self._cleanup(state)
                pending = self._pending(state)
                recovery_id = state.operation_id if pending else None
                if pending:
                    self._recoveries[recovery_id] = state
                raise ExecutionFailed(state.operation_id, error, errors, recovery_id) from error

    def recover(self, recovery_id):
        """Retry cleanup only, preserving pins until explicit quiescent receipts."""
        with self._lock:
            state = self._recoveries.get(recovery_id)
            if state is None:
                raise PageError("Unknown or already completed cleanup recovery")
            errors = self._cleanup(state)
            pending = self._pending(state)
            if pending:
                raise ExecutionFailed(state.operation_id, state.error, errors, recovery_id)
            del self._recoveries[recovery_id]
            return dict(operation_id=state.operation_id, cleanup_complete=True,
                        inference_retried=False, actual_execution_certified=False)

    def pending_recoveries(self):
        with self._lock:
            return tuple(dict(recovery_id=state.operation_id,
                error=type(state.error).__name__ + ": " + str(state.error),
                lease_ids=tuple(lease.lease_id for lease in state.leases.values()),
                pending_transfer_ids=tuple(item.plan.transfer_id for item in state.transfers
                                          if not (item.acknowledged or item.cleaned)))
                for state in self._recoveries.values())
