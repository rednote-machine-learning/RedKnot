"""Bind request-private CoW generations to the existing head/TP sidecar.

Documents retain their original material/event identities. Physical bindings
are a separate layer; a private corrected KV page is not a new text retrieval
or evidence that the whole head's attention computation was skipped.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace

from ..model import PhysicalPageKey, digest
from ..pages import PageError, ViewLease
from .adapter import HeadRequestEnvelope, account_head_receipt, head_request_digest


@dataclass(frozen=True)
class CowPageBinding:
    logical_source: PhysicalPageKey
    physical_page: PhysicalPageKey
    bank: str
    request_private: bool


@dataclass(frozen=True)
class CowHeadBinding:
    envelope: HeadRequestEnvelope
    source_envelope_digest: str
    source_rank: int
    page_bindings: tuple
    owner_read_lease: ViewLease

    @property
    def binding_digest(self):
        return digest(dict(source_envelope_digest=self.source_envelope_digest,
            bound_envelope_digest=head_request_digest(self.envelope),
            source_rank=self.source_rank,
            owner_read_lease_id=self.owner_read_lease.lease_id,
            page_bindings=[asdict(x) for x in self.page_bindings]))


def bind_cow_request(envelope, manager, *, planner, replica_owner=None):
    """Use the manager's current sealed bindings, then replan actual head work.

    The returned binding owns a read lease; release it after controller
    execution, or use cow_head_request(). Snapshot and pin are atomic against
    a concurrent write. Old envelopes are never edited.
    """
    if not isinstance(envelope, HeadRequestEnvelope) or envelope.status != "head_sidecar_planned":
        raise PageError("A qualified event-bound head request is required")
    allocator = manager.allocator
    if getattr(planner, "allocator", None) is not allocator:
        raise PageError("CoW and TP placement must share one physical capacity budget")
    snapshot, lease = manager.acquire_execution_snapshot(envelope.request_uid)
    try:
        return _bind_cow_snapshot(envelope, snapshot, allocator, planner, lease, replica_owner)
    except BaseException:
        manager.release_read(lease)
        raise


def _bind_cow_snapshot(envelope, snapshot, allocator, planner, lease, replica_owner=None):
    if snapshot.request_id != envelope.request_uid or snapshot.status != "ACTIVE":
        raise PageError("CoW owner does not match this active logical request")
    bindings, rows = {}, []
    private = set(snapshot.private_keys)
    for page in envelope.pages:
        source = page.key
        target = snapshot.bindings.get(source)
        if (not isinstance(target, PhysicalPageKey)
                or snapshot.page_banks.get(source) != page.bank):
            raise PageError("CoW request is missing this material's bank/page binding")
        # A CoW generation changes ownership/variant, not its material geometry.
        if replace(target, variant_id=source.variant_id) != source:
            raise PageError("CoW binding changed model, material, layer or page geometry")
        if target != source and target not in private:
            raise PageError("A foreign request's private generation cannot supply this head")
        if allocator.peek(snapshot.rank, target) is None:
            raise PageError("CoW binding is not a sealed, ready and version-valid page")
        bindings[source] = target
        rows.append(CowPageBinding(source, target, page.bank, target in private))
    if len(set(bindings.values())) != len(bindings):
        raise PageError("Distinct source pages cannot alias one private generation")

    def view(v):
        return replace(v, required_pages=tuple(bindings.get(k, k) for k in v.required_pages))

    new_views = tuple(view(v) for v in envelope.views)
    new_view_ids = {old.view_id: new.view_id for old, new in zip(envelope.views, new_views)}
    works = tuple(replace(w, required_pages=tuple(bindings.get(k, k) for k in w.required_pages))
                  for w in envelope.head_works)
    tp_plan = planner.plan(works)
    # This CoW owner manages same-device private generations. A separate rank
    # would need its own request-private replica/retirement ownership tracker.
    foreign_private=any(a.mode == "reuse" and a.rank != snapshot.rank
           and any(k in private for k in a.work.required_pages)
           for a in tp_plan.assignments)
    if foreign_private:
        if replica_owner is None:
            raise PageError("Request-private CoW reuse is source-rank local; foreign replicas need an owner")
        replica_owner.authorize_plan(snapshot,tp_plan)
    bound = replace(envelope,
        views=new_views,
        pages=tuple(replace(p, key=bindings[p.key]) for p in envelope.pages),
        full_views=tuple(view(v) for v in envelope.full_views),
        execution_views=tuple(view(v) for v in envelope.execution_views),
        head_works=works,
        view_work_ids=tuple((new_view_ids[v], w) for v, w in envelope.view_work_ids),
        allocation_plan=allocator.snapshot(), tp_plan=tp_plan)
    return CowHeadBinding(bound, head_request_digest(envelope), snapshot.rank, tuple(rows), lease)


def release_cow_binding(binding, manager):
    manager.release_read(binding.owner_read_lease)


@contextmanager
def cow_head_request(envelope, manager, *, planner, replica_owner=None):
    binding = bind_cow_request(envelope, manager, planner=planner, replica_owner=replica_owner)
    try:
        yield binding
    finally:
        release_cow_binding(binding, manager)


def account_cow_receipt(binding, ack):
    """Split actual resident bytes by sharing/ownership, without compute credit."""
    result = account_head_receipt(binding.envelope, ack)
    result.update(cow_binding_digest=binding.binding_digest,
        cow_source_rank=binding.source_rank,
        cow_shared_resident_bytes=None, cow_private_resident_bytes=None,
        cow_clone_bytes=None, cow_prefill_compute_saved=None,
        cow_accounting_scope="actual_residency_only_clone_and_compute_costs_separate")
    if ack is None:
        return result
    pages = {p.key: p for p in binding.envelope.pages}
    ownership = {p.physical_page: p.request_private for p in binding.page_bindings}
    actual = {(p.owner_rank, p.resident_page_id): p.key for p in ack.loaded_pages}
    result["cow_private_resident_bytes"] = sum(pages[k].nbytes for k in actual.values()
                                                if ownership[k])
    result["cow_shared_resident_bytes"] = sum(pages[k].nbytes for k in actual.values()
                                               if not ownership[k])
    return result
