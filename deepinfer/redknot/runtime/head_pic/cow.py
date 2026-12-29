"""Request-local copy-on-write mappings for immutable physical KV pages.

This module only owns reservations and leases.  A native backend must clone,
modify, synchronize and seal its separately owned storage before commit.
Sharing is rank-local and requires explicit compatibility evidence per page.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
import json
from threading import RLock
from types import MappingProxyType
from uuid import uuid4

from .model import PhysicalPageKey, digest
from .pages import PageError, ViewLease


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(v) for v in value)
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _receipt(value):
    if not isinstance(value, Mapping):
        raise PageError("An explicit native CoW completion receipt is required")
    try:
        result = json.loads(json.dumps(_plain(value), allow_nan=False))
    except (ValueError, TypeError) as exc:
        raise PageError("CoW receipts contain JSON metadata only") from exc
    if result.get("backend_kind") not in ("cpu_fixture", "real_backend"):
        raise PageError("Explicit CoW backend kind required")
    return result


@dataclass(frozen=True)
class CowPolicy:
    shared_read_banks: tuple[str, ...] = ("swa",)
    copy_on_write_banks: tuple[str, ...] = ("global",)

    def __post_init__(self):
        a, b = self.shared_read_banks, self.copy_on_write_banks
        if (type(a) is not tuple or type(b) is not tuple
                or not a and not b or len(set(a)) != len(a) or len(set(b)) != len(b)
                or set(a) & set(b) or any(x not in ("global", "swa") for x in a + b)):
            raise ValueError("Explicit disjoint read-shared / CoW bank policy required")


BankCowPolicy = CowPolicy


@dataclass(frozen=True)
class CowRequestSnapshot:
    request_id: str
    rank: int
    views: Mapping[int, tuple[PhysicalPageKey, ...]]
    bindings: Mapping[PhysicalPageKey, PhysicalPageKey]
    page_banks: Mapping[PhysicalPageKey, str]
    private_keys: tuple[PhysicalPageKey, ...]
    status: str
    pending_write_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CowWritePlan:
    operation_id: str
    request_id: str
    rank: int
    logical_key: PhysicalPageKey
    source_key: PhysicalPageKey
    private_key: PhysicalPageKey
    nbytes: int
    reservation_id: str
    source_lease: ViewLease
    write_id: str
    status: str
    source_backend_handle: str
    backend_handle: str | None = None
    receipt: Mapping | None = None


@dataclass(frozen=True)
class CowRelease:
    request_id: str
    rank: int
    private_keys: tuple[PhysicalPageKey, ...]
    nbytes: int
    status: str = "RELEASED"
    physical_bytes_freed: int = 0


@dataclass
class _Request:
    request_id: str
    rank: int
    logical_views: dict
    banks: dict
    evidence: dict
    source_lease: ViewLease
    bindings: dict
    status: str = "ACTIVE"
    private_leases: dict = field(default_factory=dict)
    private_sizes: dict = field(default_factory=dict)
    readers: set = field(default_factory=set)
    pending: dict = field(default_factory=dict)
    writes: dict = field(default_factory=dict)


class CowPageManager:
    """Fork request mappings; publish only sealed, independently owned pages.

    ``views`` and ``page_banks`` use exact physical keys.  Evidence asserts that
    each initially shared page has compatible model, positions, masks, format
    and dependency state for this request; this class does not infer that from
    equal text.  A CoW bank initially aliases its source until its first write.
    A new write_id after seal creates another immutable generation.
    """

    def __init__(self, allocator, policy=None, *, distributed_private_namespace=None):
        self.allocator = allocator
        self.policy = CowPolicy() if policy is None else policy
        if not isinstance(self.policy, CowPolicy):
            raise ValueError("Typed explicit bank CoW policy required")
        self.manager_id = uuid4().hex
        if distributed_private_namespace is not None and (not isinstance(distributed_private_namespace,str) or not distributed_private_namespace):
            raise ValueError("Distributed private namespace must be an explicit shared request-group identity")
        self.distributed_private_namespace=distributed_private_namespace
        self._requests, self._plans, self._readers, self._private_owners = {}, {}, {}, {}
        self._lock = RLock()

    def _request(self, request_id, *, active=True):
        request = self._requests.get(request_id)
        if request is None or (active and request.status != "ACTIVE"):
            raise PageError("Unknown or released CoW request")
        return request

    @staticmethod
    def _views(request):
        return {head: tuple(request.bindings[key] for key in keys)
                for head, keys in request.logical_views.items()}

    def _snapshot(self, request):
        return CowRequestSnapshot(request.request_id, request.rank,
            _freeze(self._views(request)), _freeze(request.bindings),
            _freeze(request.banks), tuple(sorted(request.private_sizes)), request.status,
            tuple(sorted(request.pending.values())))

    def fork_request(self, request_id, rank, views, page_banks, sharing_evidence):
        with self._lock:
            if not isinstance(request_id, str) or not request_id or request_id in self._requests:
                raise PageError("Unique nonempty request identity required")
            if not isinstance(views, Mapping) or not views:
                raise PageError("Explicit logical Qhead views required")
            normalized = {h: tuple(ks) for h, ks in views.items()}
            keys = {k for ks in normalized.values() for k in ks}
            if (not keys or any(type(k) is not PhysicalPageKey for k in keys)
                    or not isinstance(page_banks, Mapping) or set(page_banks) != keys
                    or not isinstance(sharing_evidence, Mapping) or set(sharing_evidence) != keys
                    or any(not isinstance(v, str) or not v for v in sharing_evidence.values())):
                raise PageError("Exact per-page bank and sharing compatibility evidence required")
            if any(bank not in self.policy.shared_read_banks + self.policy.copy_on_write_banks
                   for bank in page_banks.values()):
                raise PageError("Every page bank must be explicitly admitted by policy")
            if any(key in self._private_owners or key.variant_id.startswith("cow-private-")
                   for key in keys):
                raise PageError("Request-private pages cannot be forked into another request")
            lease = self.allocator.acquire_view(rank, normalized,
                                               "cow-request-" + self.manager_id + "-" + uuid4().hex)
            request = _Request(request_id, rank, normalized, dict(page_banks),
                               dict(sharing_evidence), lease, {k: k for k in keys})
            self._requests[request_id] = request
            return self._snapshot(request)

    def get_request(self, request_id):
        with self._lock:
            return self._snapshot(self._request(request_id, active=False))

    def assert_no_pending(self, request_id):
        with self._lock:
            request = self._request(request_id)
            if request.pending:
                raise PageError("Unsealed CoW writes cannot be bound for execution")
            return self._snapshot(request)

    def acquire_read(self, request_id):
        with self._lock:
            request = self._request(request_id)
            lease = self.allocator.acquire_view(request.rank, self._views(request))
            request.readers.add(lease.lease_id)
            self._readers[lease.lease_id] = request_id
            return lease

    def acquire_execution_snapshot(self, request_id):
        """Atomically bind current views and pin exactly those execution pages."""
        with self._lock:
            snapshot = self.assert_no_pending(request_id)
            lease = self.acquire_read(request_id)
            return snapshot, lease

    def release_read(self, lease_or_id):
        with self._lock:
            lease_id = lease_or_id if isinstance(lease_or_id, str) else lease_or_id.lease_id
            request_id = self._readers.get(lease_id)
            if request_id is None:
                raise PageError("Unknown CoW read lease")
            self.allocator.validate_lease(lease_or_id)
            self.allocator.release_lease(lease_id)
            self._requests[request_id].readers.remove(lease_id)
            del self._readers[lease_id]

    def get_plan(self, operation_id):
        with self._lock:
            if operation_id not in self._plans:
                raise PageError("Unknown CoW operation")
            return self._plans[operation_id]

    def validate_plan(self, plan, statuses=("PREPARED", "ISSUED", "SEALED")):
        with self._lock:
            if type(plan) is not CowWritePlan:
                raise PageError("Typed CoW write plan required")
            active = self.get_plan(plan.operation_id)
            # The returned PREPARED value may be held across mark_write_issued.
            # All ownership/byte/source fields must still be identical.
            if replace(active, status=plan.status, backend_handle=plan.backend_handle,
                       receipt=plan.receipt) != plan or active.status not in statuses:
                raise PageError("CoW plan was forged, replaced, or already terminated")
            self._request(active.request_id)
            return active

    def prepare_write(self, request_id, logical_key, write_id):
        with self._lock:
            request = self._request(request_id)
            if logical_key not in request.bindings:
                raise PageError("Write must address a page in this request's original mapping")
            if request.banks[logical_key] not in self.policy.copy_on_write_banks:
                raise PageError("This bank is read-shared under the declared policy")
            if not isinstance(write_id, str) or not write_id:
                raise PageError("Exact nonempty write identity required")
            identity = logical_key, write_id
            if identity in request.writes:
                return self._plans[request.writes[identity]]
            if logical_key in request.pending:
                raise PageError("Another write is pending for this request/page")
            source_key = request.bindings[logical_key]
            resident = self.allocator.peek(request.rank, source_key)
            if resident is None:
                raise PageError("CoW source must still be ready and version-valid")
            operation_id = "cow-write-" + uuid4().hex
            source_lease = self.allocator.acquire_view(request.rank, {0: (source_key,)},
                                                       "source-" + operation_id)
            private_identity=dict(request_id=request_id,write_id=write_id,source=asdict(source_key))
            if self.distributed_private_namespace is None:
                private_identity.update(manager=self.manager_id,operation_id=operation_id)
            else:
                private_identity['distributed_private_namespace']=self.distributed_private_namespace
            private_key = replace(source_key, variant_id="cow-private-" + digest(private_identity))
            try:
                reservation_id = self.allocator.reserve(request.rank, private_key, resident.nbytes)
            except BaseException:
                self.allocator.release_lease(source_lease.lease_id)
                raise
            plan = CowWritePlan(operation_id, request_id, request.rank, logical_key,
                source_key, private_key, resident.nbytes, reservation_id, source_lease,
                write_id, "PREPARED", resident.backend_handle)
            self._plans[operation_id] = plan
            request.pending[logical_key] = operation_id
            request.writes[identity] = operation_id
            return plan

    def mark_write_issued(self, operation_id):
        with self._lock:
            plan = self.get_plan(operation_id)
            self._request(plan.request_id)
            if plan.status == "ISSUED":
                return plan
            if plan.status != "PREPARED":
                raise PageError("Only a prepared CoW operation may be issued")
            self.allocator.validate_lease(plan.source_lease)
            plan = replace(plan, status="ISSUED")
            self._plans[operation_id] = plan
            return plan

    @staticmethod
    def _bound_receipt(plan, receipt):
        copied = _receipt(receipt)
        if (copied.get("cow_operation_id") != plan.operation_id
                or copied.get("request_id") != plan.request_id
                or copied.get("rank") != plan.rank
                or copied.get("source_key") != asdict(plan.source_key)
                or copied.get("private_key") != asdict(plan.private_key)
                or copied.get("physical_nbytes") != plan.nbytes):
            raise PageError("CoW receipt does not bind the exact operation and physical bytes")
        return copied

    def commit_write(self, operation_id, backend_handle, receipt):
        with self._lock:
            plan = self.get_plan(operation_id)
            request = self._request(plan.request_id)
            copied = self._bound_receipt(plan, receipt)
            if plan.status == "SEALED":
                if backend_handle != plan.backend_handle or copied != _plain(plan.receipt):
                    raise PageError("Conflicting CoW seal acknowledgement")
                return plan
            if plan.status != "ISSUED" or any(copied.get(k) is not True for k in (
                    "clone_complete", "write_complete", "exclusive_private_storage",
                    "sealed", "source_unchanged")):
                raise PageError("Issued CoW needs an actual completed, exclusive and sealed clone")
            source = self.allocator.peek(plan.rank, plan.source_key)
            if source is None or source.backend_handle != plan.source_backend_handle:
                raise PageError("Source changed or was invalidated before CoW commit")
            # Publication and pin must be atomic against version invalidation.
            lease = self.allocator.mark_ready_and_acquire(plan.reservation_id,
                backend_handle, copied, {0: (plan.private_key,)},
                lease_id="private-owner-" + operation_id)
            old = request.bindings[plan.logical_key]
            request.bindings[plan.logical_key] = plan.private_key
            request.private_sizes[plan.private_key] = plan.nbytes
            request.private_leases[plan.private_key] = lease.lease_id
            self._private_owners[plan.private_key] = plan.request_id
            if old in request.private_leases:
                self.allocator.release_lease(request.private_leases.pop(old))
            self.allocator.release_lease(plan.source_lease.lease_id)
            del request.pending[plan.logical_key]
            plan = replace(plan, status="SEALED", backend_handle=backend_handle,
                           receipt=_freeze(copied))
            self._plans[operation_id] = plan
            return plan

    def abort_write(self, operation_id, cleanup_receipt=None):
        with self._lock:
            plan = self.get_plan(operation_id)
            request = self._request(plan.request_id)
            if plan.status == "ABORTED":
                return plan
            if plan.status not in ("PREPARED", "ISSUED"):
                raise PageError("A sealed page is released through request retirement")
            copied = None
            if cleanup_receipt is not None:
                copied = self._bound_receipt(plan, cleanup_receipt)
            if plan.status == "ISSUED" and (copied is None or any(
                    copied.get(k) is not True for k in
                    ("operation_quiescent", "private_allocation_released"))):
                raise PageError("Issued CoW retains its reservation and source pin until actual cleanup")
            self.allocator.cancel_reservation(plan.reservation_id, copied)
            self.allocator.release_lease(plan.source_lease.lease_id)
            del request.pending[plan.logical_key]
            plan = replace(plan, status="ABORTED", receipt=None if copied is None else _freeze(copied))
            self._plans[operation_id] = plan
            return plan

    def release_request(self, request_id):
        """Drop request pins, returning exact private keys; backend frees later."""
        with self._lock:
            request = self._request(request_id, active=False)
            if request.status == "RELEASED":
                return CowRelease(request_id, request.rank, tuple(sorted(request.private_sizes)),
                                  sum(request.private_sizes.values()))
            if request.pending or request.readers:
                raise PageError("Pending writers or active request readers prevent release")
            # A controller can independently hold the same private page. Do not
            # claim this request is quiescent while that execution still pins it.
            for key in request.private_sizes:
                row = self.allocator.inspect_page(request.rank, key)
                own = int(key in request.private_leases)
                if row is not None and row.refcount > own:
                    raise PageError("An external execution still holds this request's private page")
            for lease_id in request.private_leases.values():
                self.allocator.release_lease(lease_id)
            request.private_leases.clear()
            self.allocator.release_lease(request.source_lease.lease_id)
            request.status = "RELEASED"
            return CowRelease(request_id, request.rank, tuple(sorted(request.private_sizes)),
                              sum(request.private_sizes.values()))

    def snapshot(self):
        with self._lock:
            return dict(schema="request-copy-on-write-manager-v1",
                backend_operations_executed=False,
                requests=[dict(request_id=r.request_id, rank=r.rank, status=r.status,
                    logical_page_bindings=len(r.bindings), private_generation_count=len(r.private_sizes),
                    pending_write_count=len(r.pending), active_read_count=len(r.readers),
                    committed_private_generation_bytes=sum(r.private_sizes.values()),
                    pending_reserved_bytes=sum(self._plans[p].nbytes for p in r.pending.values()))
                    for r in self._requests.values()],
                pending_operations=[p.operation_id for p in self._plans.values()
                                    if p.status in ("PREPARED", "ISSUED")])
