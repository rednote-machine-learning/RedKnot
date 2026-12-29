"""Thread-safe physical head-page bookkeeping, with explicit backend receipts.

This allocator never allocates a tensor, runs a transfer, or frees device memory.
Reservations consume the rank's admission budget. Ready pages and retiring pages
retain that budget until a backend eviction acknowledgement. A ``cpu_fixture``
receipt is useful for contract tests and is never evidence of GPU execution.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import json
import math
from threading import RLock
from types import MappingProxyType
from typing import Any
from uuid import uuid4

from .model import PhysicalPageKey


class PageError(RuntimeError):
    """A physical-page state or identity contract failed."""


class CapacityError(PageError):
    """The rank cannot admit a reservation without acknowledged evictions."""


@dataclass(frozen=True)
class Residency:
    rank: int
    key: PhysicalPageKey
    nbytes: int
    reservation_id: str
    state: str
    backend_handle: str | None
    receipt: Mapping[str, Any] | None
    refcount: int
    valid: bool


@dataclass(frozen=True)
class ViewLease:
    lease_id: str
    rank: int
    views: Mapping[int, tuple[PhysicalPageKey, ...]]
    keys: tuple[PhysicalPageKey, ...]


@dataclass(frozen=True)
class EvictionPlan:
    plan_id: str
    rank: int
    residencies: tuple[Residency, ...]
    nbytes: int
    status: str
    receipt: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class TransferPlan:
    transfer_id: str
    src_rank: int
    dst_rank: int
    key: PhysicalPageKey
    nbytes: int
    reservation_id: str
    status: str
    source_lease_id: str | None
    receipt: Mapping[str, Any] | None = None
    owner_id: str | None = None


@dataclass
class _Page:
    rank: int
    key: PhysicalPageKey
    nbytes: int
    reservation_id: str
    state: str = "RESERVED"
    backend_handle: str | None = None
    receipt: dict | None = None
    frozen_receipt: Any = None
    leases: set[str] = field(default_factory=set)
    valid: bool = True
    last_use: int = 0
    eviction_plan_id: str | None = None
    transfer_id: str | None = None


def _plain_json(value):
    if isinstance(value, Mapping):
        return {key: _plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return value


def _validate_json_copy(value):
    """Fast pure-Python JSON validation and defensive copy (no json.dumps roundtrip)."""
    if value is None or type(value) is bool or type(value) is int or type(value) is str:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Backend receipt must contain finite JSON numbers only")
        return value
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            if type(k) is not str:
                raise ValueError("Backend receipt keys must be strings")
            out[k] = _validate_json_copy(v)
        return out
    if isinstance(value, (list, tuple)):
        return [_validate_json_copy(item) for item in value]
    raise ValueError("Backend receipt must contain JSON metadata only")


def _receipt(value):
    """Copy a small JSON receipt without inspecting any backend object."""
    if not isinstance(value, Mapping):
        raise ValueError("An explicit JSON backend receipt is required")
    result = _validate_json_copy(value)
    kind = result.get("backend_kind", result.get("kind", result.get("backend")))
    if kind not in ("cpu_fixture", "real_backend"):
        raise ValueError("Receipt must identify backend_kind as cpu_fixture or real_backend")
    return result


def _frozen_receipt(value):
    if value is None:
        return None
    def freeze(item):
        if isinstance(item, Mapping):
            return MappingProxyType({key: freeze(child) for key, child in item.items()})
        if isinstance(item, (list, tuple)):
            return tuple(freeze(child) for child in item)
        return item
    return freeze(_plain_json(value))


class HeadPageAllocator:
    """Own unique physical residencies separately from logical Qhead views.

    ``used_bytes`` is the admission budget: READY + RESERVED + RETIRING. It does
    not claim that reserved bytes have already been allocated on a GPU. Backend
    calls must finish before acknowledgement; an eviction plan alone frees zero
    bytes. A cancelled/failed transfer means the backend has not retained its
    destination allocation; the caller must supply a receipt if work was issued.
    """

    def __init__(self, capacity_bytes_by_rank: Mapping[int, int]):
        if (not isinstance(capacity_bytes_by_rank, Mapping) or not capacity_bytes_by_rank
                or any(type(rank) is not int or rank < 0 or type(size) is not int or size < 0
                       for rank, size in capacity_bytes_by_rank.items())):
            raise ValueError("Explicit nonnegative physical-byte capacity for each rank required")
        self._capacity = dict(capacity_bytes_by_rank)
        self._used_by_rank = {rank: 0 for rank in self._capacity}
        self._canonical_bytes_by_rank = {rank: 0 for rank in self._capacity}
        self._pages: dict[tuple[int, PhysicalPageKey], _Page] = {}
        self._reservations: dict[str, _Page] = {}
        self._leases: dict[str, ViewLease] = {}
        self._evictions: dict[str, EvictionPlan] = {}
        self._transfers: dict[str, TransferPlan] = {}
        self._versions: dict[tuple[str, str], str] = {}
        self._clock = 0
        self.mutation_epoch = 0
        self._lock = RLock()

    def _rank(self, rank):
        if type(rank) is not int or rank not in self._capacity:
            raise ValueError("Unknown rank")

    def _touch(self, page):
        self._clock += 1
        page.last_use = self._clock

    def _is_valid(self, key):
        keep = self._versions.get((key.model_id, key.material_id))
        return keep is None or key.material_version == keep

    def _used(self, rank):
        return self._used_by_rank[rank]

    @staticmethod
    def _view(page):
        return Residency(page.rank, page.key, page.nbytes, page.reservation_id,
                         page.state, page.backend_handle, page.frozen_receipt,
                         len(page.leases), page.valid)

    def _reserve(self, rank, key, nbytes):
        self._rank(rank)
        if type(key) is not PhysicalPageKey or type(nbytes) is not int or nbytes <= 0:
            raise ValueError("Typed physical-page key and positive physical nbytes required")
        if not self._is_valid(key):
            raise PageError("Material version has been invalidated")
        page = self._pages.get((rank, key))
        if page is not None:
            if page.nbytes != nbytes:
                raise PageError("Conflicting physical byte size for the same page")
            if not page.valid or page.state == "RETIRING":
                raise PageError("Page is invalid or awaiting backend eviction")
            self._touch(page)
            return page
        if self._used(rank) + nbytes > self._capacity[rank]:
            raise CapacityError("Rank capacity includes reserved and unacknowledged retiring bytes")
        page = _Page(rank, key, nbytes, "reservation-" + uuid4().hex)
        self._touch(page)
        self._pages[rank, key] = page
        self.mutation_epoch += 1
        self._reservations[page.reservation_id] = page
        self._used_by_rank[rank] += nbytes
        if not key.variant_id.startswith('cow-private'):
            self._canonical_bytes_by_rank[rank] += nbytes
        return page

    def reserve(self, rank, key, nbytes):
        """Reserve once per rank/key; callers must calculate physical nbytes."""
        with self._lock:
            return self._reserve(rank, key, nbytes).reservation_id

    def _mark_ready(self, page, backend_handle, receipt):
        if not isinstance(backend_handle, str) or not backend_handle:
            raise ValueError("An opaque nonempty backend handle is required")
        if page.state == "READY":
            if page.backend_handle != backend_handle or page.receipt != receipt:
                raise PageError("Ready page cannot be overwritten")
            return self._view(page)
        if page.state != "RESERVED":
            raise PageError("Only a reserved page can be acknowledged ready")
        page.backend_handle, page.receipt = backend_handle, receipt
        page.frozen_receipt = _frozen_receipt(receipt)
        page.state = "READY"
        page.valid = page.valid and self._is_valid(page.key)
        self.mutation_epoch += 1
        self._touch(page)
        return self._view(page)

    def mark_ready(self, reservation_id, backend_handle, receipt):
        """Publish only an explicitly acknowledged external backend allocation."""
        copied = _receipt(receipt)
        with self._lock:
            page = self._reservations.get(reservation_id)
            if page is None:
                raise PageError("Unknown reservation")
            if page.transfer_id is not None:
                raise PageError("Transfer-owned reservation requires ack_transfer")
            return self._mark_ready(page, backend_handle, copied)

    def mark_ready_and_acquire(self, reservation_id, backend_handle, receipt,
                               views, lease_id=None):
        """Atomically publish and pin a newly sealed request-private page.

        Validate all view dependencies first. Version invalidation cannot enter
        between READY publication and acquiring the owner's first read lease.
        """
        copied = _receipt(receipt)
        with self._lock:
            page = self._reservations.get(reservation_id)
            if (page is None or page.state != "RESERVED" or page.transfer_id is not None
                    or not page.valid or not self._is_valid(page.key)):
                raise PageError("A version-valid private build reservation is required")
            if not isinstance(backend_handle, str) or not backend_handle:
                raise ValueError("An opaque nonempty backend handle is required")
            if not isinstance(views, Mapping) or not views:
                raise ValueError("Nonempty Qhead-to-physical-page views required")
            normalized = {}
            for head, keys in views.items():
                keys = tuple(keys)
                if (type(head) is not int or head < 0 or not keys
                        or any(type(key) is not PhysicalPageKey for key in keys)):
                    raise ValueError("Typed private page views required")
                normalized[head] = keys
            keys = {key for group in normalized.values() for key in group}
            if page.key not in keys:
                raise PageError("The new private page must belong to its owner lease")
            for key in keys - {page.key}:
                other = self._pages.get((page.rank, key))
                if other is None or other.state != "READY" or not other.valid:
                    raise PageError("Private publication has an unavailable read dependency")
            lease_id = "lease-" + uuid4().hex if lease_id is None else lease_id
            if not isinstance(lease_id, str) or not lease_id or lease_id in self._leases:
                raise PageError("Unique nonempty lease ID required")
            self._mark_ready(page, backend_handle, copied)
            return self._acquire(page.rank, normalized, lease_id)

    def cancel_reservation(self, reservation_id, backend_receipt=None):
        """Release a build reservation after the caller guarantees no retained allocation.

        Without a receipt this cancels a plan before backend work was issued.
        After backend work has started, supply its failure/free receipt instead.
        READY/RETIRING allocations always use acknowledged eviction.
        """
        copied = None if backend_receipt is None else _receipt(backend_receipt)
        with self._lock:
            page = self._reservations.get(reservation_id)
            if page is None:
                return False
            if page.state != "RESERVED" or page.transfer_id is not None or page.leases:
                raise PageError("Only an unpinned build reservation may be cancelled")
            self._drop(page)
            return {"cancelled": True, "receipt": copied}

    def lookup(self, rank, key):
        with self._lock:
            self._rank(rank)
            page = self._pages.get((rank, key))
            if page is None or page.state != "READY" or not page.valid:
                return None
            self._touch(page)
            return self._view(page)

    def peek(self, rank, key):
        """Inspect candidate residency without changing execution/LRU history."""
        with self._lock:
            self._rank(rank)
            page = self._pages.get((rank, key))
            if page is None or page.state != "READY" or not page.valid:
                return None
            return self._view(page)

    def is_ready_handle(self, rank, key, expected_handle) -> bool:
        """Fast check that (rank, key) is READY, valid, and matches expected_handle without dataclass alloc."""
        with self._lock:
            page = self._pages.get((rank, key))
            return (
                page is not None
                and page.state == "READY"
                and page.valid
                and page.backend_handle == expected_handle
            )

    def all_ready_handles(self, pairs) -> bool:
        """Batch-check multiple (rank, key, expected_handle) under a single lock acquisition."""
        with self._lock:
            pages = self._pages
            for rank, key, expected_handle in pairs:
                page = pages.get((rank, key))
                if page is None or page.state != "READY" or not page.valid or page.backend_handle != expected_handle:
                    return False
            return True

    def _acquire(self, rank, views, lease_id=None):
        self._rank(rank)
        if not isinstance(views, Mapping) or not views:
            raise ValueError("Nonempty Qhead-to-physical-page views required")
        normalized = {}
        for head, keys in views.items():
            keys = tuple(keys)
            if type(head) is not int or head < 0 or not keys or any(type(k) is not PhysicalPageKey for k in keys):
                raise ValueError("Each logical Qhead must reference typed physical pages")
            normalized[head] = keys
        keys = tuple(sorted({key for pages in normalized.values() for key in pages}))
        pages = [self._pages.get((rank, key)) for key in keys]
        if any(page is None or page.state != "READY" or not page.valid for page in pages):
            raise PageError("A view requires every physical page to be ready and version-valid")
        lease_id = "lease-" + uuid4().hex if lease_id is None else lease_id
        if not isinstance(lease_id, str) or not lease_id or lease_id in self._leases:
            raise PageError("Unique nonempty lease ID required")
        lease = ViewLease(lease_id, rank, MappingProxyType(normalized), keys)
        for page in pages:
            page.leases.add(lease_id)
            self._touch(page)
        self._leases[lease_id] = lease
        return lease

    def acquire_view(self, rank, views, lease_id=None):
        with self._lock:
            return self._acquire(rank, views, lease_id)

    def validate_lease(self, lease_or_id):
        """Return the authoritative active lease, rejecting released/forged views.

        Existing pins survive version invalidation for safe in-flight cleanup;
        consumers must separately require ready/version-valid page provenance.
        This API does not touch LRU or expose allocator internals to a backend.
        """
        with self._lock:
            if isinstance(lease_or_id, str):
                lease_id = lease_or_id
            elif type(lease_or_id) is ViewLease:
                lease_id = lease_or_id.lease_id
            else:
                raise PageError("A typed active lease or lease ID is required")
            active = self._leases.get(lease_id)
            if active is None or (type(lease_or_id) is ViewLease and lease_or_id != active):
                raise PageError("Lease was released, is unknown, or differs from its authoritative views")
            for key in active.keys:
                page = self._pages.get((active.rank, key))
                if page is None or page.state != "READY" or lease_id not in page.leases:
                    raise PageError("Active lease lost its pinned physical residency")
            return active

    def _release(self, lease_id):
        lease = self._leases.pop(lease_id, None)
        if lease is None:
            return False
        for key in lease.keys:
            page = self._pages.get((lease.rank, key))
            if page is None or lease_id not in page.leases:
                raise PageError("Internal lease lost its physical residency")
            page.leases.remove(lease_id)
        return True

    def release_lease(self, lease_id):
        with self._lock:
            # Internal transfer pins are released with transfer termination only.
            if any(plan.source_lease_id == lease_id and plan.status == "PLANNED"
                   for plan in self._transfers.values()):
                raise PageError("Transfer pin requires transfer acknowledgement or cancellation")
            return self._release(lease_id)

    def invalidate_version(self, model_id, material_id, keep_version):
        if any(not isinstance(value, str) or not value for value in (model_id, material_id, keep_version)):
            raise ValueError("Exact model/material/version required")
        with self._lock:
            self._versions[model_id, material_id] = keep_version
            invalidated = []
            for page in self._pages.values():
                if (page.key.model_id, page.key.material_id) == (model_id, material_id):
                    # Invalidity is irreversible for an extant allocation. A
                    # later version switch must not silently revive old bytes.
                    if page.key.material_version != keep_version:
                        page.valid = False
                        self.mutation_epoch += 1
                        invalidated.append(self._view(page))
            return tuple(invalidated)

    def evict_unpinned(self, rank, bytes_needed):
        """Retire LRU pages; release zero capacity until backend acknowledges."""
        with self._lock:
            self._rank(rank)
            if type(bytes_needed) is not int or bytes_needed <= 0:
                raise ValueError("Positive eviction byte target required")
            candidates = sorted((page for page in self._pages.values()
                                 if page.rank == rank and page.state == "READY" and not page.leases),
                                key=lambda page: (page.valid, page.last_use, page.reservation_id))
            chosen, total = [], 0
            for page in candidates:
                chosen.append(page)
                total += page.nbytes
                if total >= bytes_needed:
                    break
            if total < bytes_needed:
                raise CapacityError("Insufficient unpinned pages; no eviction state changed")
            plan_id = "eviction-" + uuid4().hex
            for page in chosen:
                page.state, page.eviction_plan_id = "RETIRING", plan_id
                self.mutation_epoch += 1
            plan = EvictionPlan(plan_id, rank, tuple(self._view(page) for page in chosen), total, "PLANNED")
            self._evictions[plan_id] = plan
            return plan

    def evict_keys(self, rank, keys):
        """Retire exactly these unpinned pages, for request-private cleanup.

        Admission capacity stays charged until the backend acknowledges this
        plan. Validate the complete set before changing any page state: a live
        reader of one private page must not partially retire its siblings.
        """
        with self._lock:
            self._rank(rank)
            keys = tuple(keys)
            if (not keys or any(type(key) is not PhysicalPageKey for key in keys)
                    or len(set(keys)) != len(keys)):
                raise ValueError("Distinct exact physical-page keys required")
            pages = [self._pages.get((rank, key)) for key in sorted(keys)]
            if any(page is None or page.state != "READY" or page.leases for page in pages):
                raise PageError("Exact eviction requires every page ready and unpinned")
            plan_id = "eviction-" + uuid4().hex
            for page in pages:
                page.state, page.eviction_plan_id = "RETIRING", plan_id
                self.mutation_epoch += 1
            plan = EvictionPlan(plan_id, rank, tuple(self._view(page) for page in pages),
                                sum(page.nbytes for page in pages), "PLANNED")
            self._evictions[plan_id] = plan
            return plan

    def _drop(self, page):
        del self._pages[page.rank, page.key]
        self.mutation_epoch += 1
        del self._reservations[page.reservation_id]
        self._used_by_rank[page.rank] -= page.nbytes
        if not page.key.variant_id.startswith('cow-private'):
            self._canonical_bytes_by_rank[page.rank] -= page.nbytes

    def inspect_page(self, rank, key):
        """O(1) residency lookup for any page state without full snapshot serialization."""
        with self._lock:
            self._rank(rank)
            page = self._pages.get((rank, key))
            return None if page is None else self._view(page)

    def rank_budgets(self):
        """O(R) per-rank capacity/used/free summary without page-list serialization."""
        with self._lock:
            return {
                rank: {
                    "capacity_bytes": capacity,
                    "used_bytes": self._used_by_rank[rank],
                    "free_bytes": capacity - self._used_by_rank[rank],
                }
                for rank, capacity in sorted(self._capacity.items())
            }

    def set_rank_capacities(self, capacity_bytes_by_rank: Mapping[int, int]):
        """Atomically update per-rank HBM budgets after native warmup/profiling."""
        if (not isinstance(capacity_bytes_by_rank, Mapping)
                or set(capacity_bytes_by_rank) != set(self._capacity)
                or any(type(size) is not int or size < 0 for size in capacity_bytes_by_rank.values())):
            raise ValueError("Explicit nonnegative physical-byte capacity for every existing rank required")
        with self._lock:
            for rank, size in capacity_bytes_by_rank.items():
                if size < self._used_by_rank[rank]:
                    raise CapacityError(
                        f"Rank {rank} new capacity {size} is smaller than currently used {self._used_by_rank[rank]}"
                    )
            for rank, size in capacity_bytes_by_rank.items():
                self._capacity[rank] = size
            return self.rank_budgets()

    def canonical_resident_bytes(self, rank):
        """O(1) sum of non-CoW-private bytes on a rank without page scan."""
        with self._lock:
            self._rank(rank)
            return self._canonical_bytes_by_rank[rank]

    def acknowledge_eviction(self, plan_id, backend_receipt):
        copied = _receipt(backend_receipt)
        with self._lock:
            plan = self._evictions.get(plan_id)
            if plan is None:
                raise PageError("Unknown eviction plan")
            if plan.status == "ACKNOWLEDGED":
                if _receipt(plan.receipt) != copied:
                    raise PageError("Conflicting eviction acknowledgement")
                return plan
            if plan.status != "PLANNED":
                raise PageError("Eviction is no longer pending")
            pages = [self._reservations.get(item.reservation_id) for item in plan.residencies]
            if any(page is None or page.state != "RETIRING" or page.leases
                   or page.eviction_plan_id != plan_id for page in pages):
                raise PageError("Eviction residency changed before acknowledgement")
            for page in pages:
                self._drop(page)
            result = EvictionPlan(plan.plan_id, plan.rank, plan.residencies, plan.nbytes,
                                  "ACKNOWLEDGED", _frozen_receipt(copied))
            self._evictions[plan_id] = result
            return result

    def cancel_eviction(self, plan_id):
        """Cancel an unissued eviction plan; caller must not have freed its pages."""
        with self._lock:
            plan = self._evictions.get(plan_id)
            if plan is None or plan.status != "PLANNED":
                raise PageError("Eviction is not pending")
            for item in plan.residencies:
                page = self._reservations[item.reservation_id]
                page.state, page.eviction_plan_id = "READY", None
                self.mutation_epoch += 1
            result = EvictionPlan(plan.plan_id, plan.rank, plan.residencies, plan.nbytes, "CANCELLED")
            self._evictions[plan_id] = result
            return result

    def plan_transfer(self, src_rank, dst_rank, key, *, owner_id=None):
        with self._lock:
            self._rank(src_rank)
            self._rank(dst_rank)
            if owner_id is not None and (not isinstance(owner_id, str) or not owner_id):
                raise ValueError("Transfer owner ID must be a nonempty string")
            if src_rank == dst_rank:
                raise ValueError("Transfer requires distinct source and destination ranks")
            source = self._pages.get((src_rank, key))
            if source is None or source.state != "READY" or not source.valid:
                raise PageError("Transfer source must be ready and version-valid")
            destination = self._pages.get((dst_rank, key))
            if destination is not None:
                if destination.nbytes != source.nbytes:
                    raise PageError("Conflicting destination physical byte size")
                if destination.state == "READY" and destination.valid:
                    plan = TransferPlan("transfer-" + uuid4().hex, src_rank, dst_rank, key,
                                        source.nbytes, destination.reservation_id, "ALREADY_RESIDENT", None,
                                        owner_id=owner_id)
                    self._transfers[plan.transfer_id] = plan
                    return plan
                if destination.transfer_id is not None:
                    previous = self._transfers[destination.transfer_id]
                    if previous.src_rank == src_rank and previous.status == "PLANNED":
                        if previous.owner_id != owner_id:
                            raise PageError("Pending transfer belongs to another execution transaction")
                        return previous
                raise PageError("Destination already has an incompatible reservation")
            transfer_id = "transfer-" + uuid4().hex
            destination = self._reserve(dst_rank, key, source.nbytes)
            lease = self._acquire(src_rank, {0: (key,)}, "source-" + transfer_id)
            destination.transfer_id = transfer_id
            plan = TransferPlan(transfer_id, src_rank, dst_rank, key, source.nbytes,
                                destination.reservation_id, "PLANNED", lease.lease_id, owner_id=owner_id)
            self._transfers[transfer_id] = plan
            return plan

    def ack_transfer(self, transfer_id, backend_handle, receipt):
        copied = _receipt(receipt)
        with self._lock:
            plan = self._transfers.get(transfer_id)
            if plan is None:
                raise PageError("Unknown transfer")
            if plan.status in ("ACKNOWLEDGED", "ACKNOWLEDGED_STALE"):
                page = self._reservations.get(plan.reservation_id)
                if page is None or page.backend_handle != backend_handle or page.receipt != copied:
                    raise PageError("Conflicting transfer acknowledgement")
                return plan
            if plan.status != "PLANNED":
                raise PageError("Only a pending transfer can be acknowledged")
            page = self._reservations[plan.reservation_id]
            self._mark_ready(page, backend_handle, copied)
            page.transfer_id = None
            self._release(plan.source_lease_id)
            status = "ACKNOWLEDGED" if page.valid else "ACKNOWLEDGED_STALE"
            result = TransferPlan(plan.transfer_id, plan.src_rank, plan.dst_rank, plan.key,
                                  plan.nbytes, plan.reservation_id, status, plan.source_lease_id,
                                  _frozen_receipt(copied), plan.owner_id)
            self._transfers[transfer_id] = result
            return result

    acknowledge_transfer = ack_transfer

    def _terminate_transfer(self, transfer_id, status, backend_receipt):
        copied = None if backend_receipt is None else _receipt(backend_receipt)
        plan = self._transfers.get(transfer_id)
        if plan is None:
            raise PageError("Unknown transfer")
        if plan.status == status:
            return plan
        if plan.status != "PLANNED":
            raise PageError("Transfer is no longer pending")
        page = self._reservations[plan.reservation_id]
        if page.state != "RESERVED" or page.leases or page.transfer_id != transfer_id:
            raise PageError("Pending transfer reservation changed")
        self._drop(page)
        self._release(plan.source_lease_id)
        result = TransferPlan(plan.transfer_id, plan.src_rank, plan.dst_rank, plan.key,
                              plan.nbytes, plan.reservation_id, status, plan.source_lease_id,
                              _frozen_receipt(copied), plan.owner_id)
        self._transfers[transfer_id] = result
        return result

    def fail_transfer(self, transfer_id, backend_receipt=None):
        """Backend failure/copy cleanup, or an unissued plan failure."""
        with self._lock:
            return self._terminate_transfer(transfer_id, "FAILED", backend_receipt)

    def cancel_transfer(self, transfer_id, backend_receipt=None):
        """Cancel an unissued plan, or acknowledge backend cancellation cleanup."""
        with self._lock:
            return self._terminate_transfer(transfer_id, "CANCELLED", backend_receipt)

    def snapshot(self):
        with self._lock:
            ranks = {}
            for rank, capacity in sorted(self._capacity.items()):
                pages = [page for page in self._pages.values() if page.rank == rank]
                by_state = {state: sum(page.nbytes for page in pages if page.state == state)
                            for state in ("READY", "RESERVED", "RETIRING")}
                used = sum(by_state.values())
                ranks[rank] = {"capacity_bytes": capacity, "used_bytes": used,
                    "resident_bytes": by_state["READY"], "reserved_bytes": by_state["RESERVED"],
                    "retiring_bytes": by_state["RETIRING"], "free_bytes": capacity - used,
                    "physical_page_count": len(pages),
                    "pinned_page_count": sum(bool(page.leases) for page in pages),
                    "valid_ready_bytes": sum(page.nbytes for page in pages
                                             if page.state == "READY" and page.valid)}
            return {"schema": "physical-head-page-allocator-v1", "backend_operations_executed": False,
                "by_rank": ranks,
                "pages": [{"rank": page.rank, "key": asdict(page.key), "nbytes": page.nbytes,
                           "reservation_id": page.reservation_id, "state": page.state,
                           "backend_handle": page.backend_handle,
                           "receipt": None if page.receipt is None else json.loads(json.dumps(page.receipt)),
                           "refcount": len(page.leases), "valid": page.valid}
                          for page in sorted(self._pages.values(), key=lambda page: (page.rank, page.key))],
                "active_lease_count": len(self._leases),
                "pending_transfer_count": sum(p.status == "PLANNED" for p in self._transfers.values()),
                "pending_eviction_count": sum(p.status == "PLANNED" for p in self._evictions.values())}

    @property
    def by_rank(self):
        return self.snapshot()["by_rank"]
