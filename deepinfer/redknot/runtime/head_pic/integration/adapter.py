"""Event-bound head/page sidecars. No prompt edits, inferred layout or GPU calls.

The earlier workflow binder owns native event -> API field -> token evidence.
This module accepts only that qualified token geometry and backend HeadLayout.
Allocator/planner callbacks operate on sidecars; their output is a plan, not a
load receipt. Only a completed native acknowledgement can supply load metrics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from typing import Any, Callable, Mapping, Optional, Protocol, Tuple

from ..model import HeadLayout, HeadWork, PhysicalPageKey, digest
from ..tp import verify_execution_receipt

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_KV_KINDS = frozenset(("kv", "latent"))


def token_digest(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def union_length(intervals):
    total = 0
    end = None
    for a, b in sorted(intervals):
        if not a < b:
            continue
        if end is None or a >= end:
            total += b - a
        elif b > end:
            total += b - end
        end = b if end is None else max(end, b)
    return total


def merge_intervals(intervals):
    merged=[]
    for a,b in sorted(intervals):
        if a>=b:
            continue
        if not merged or a>merged[-1][1]:
            merged.append([a,b])
        else:
            merged[-1][1]=max(merged[-1][1],b)
    return tuple(tuple(x) for x in merged)


@dataclass(frozen=True)
class EventBoundDocument:
    material_id: str
    material_version: str
    variant_id: str
    material_tokens: int
    material_start: int
    material_end: int
    input_start: int
    input_end: int
    span_token_ids_sha256: str
    model_id: str
    source_event_ref: str
    binding_evidence_ref: str

    def __post_init__(self):
        if (any(not isinstance(x, str) or not x for x in
                (self.material_id, self.material_version, self.variant_id, self.model_id,
                 self.source_event_ref, self.binding_evidence_ref))
                or not _SHA.fullmatch(self.span_token_ids_sha256)
                or any(type(x) is not int for x in (self.material_tokens, self.material_start,
                       self.material_end, self.input_start, self.input_end))
                or not 0 <= self.material_start < self.material_end <= self.material_tokens
                or not 0 <= self.input_start < self.input_end
                or self.material_end - self.material_start != self.input_end - self.input_start):
            raise ValueError("Qualified event and exact material/request token coordinates required")


@dataclass(frozen=True)
class HeadSelection:
    """Selections are backend policy, not an agent's inference about head importance."""
    layer: int
    query_heads: Tuple[int, ...]
    component_names: Tuple[str, ...]
    policy_evidence: str

    def __post_init__(self):
        if (type(self.layer) is not int or self.layer < 0 or not self.policy_evidence
                or not self.query_heads or len(set(self.query_heads)) != len(self.query_heads)
                or any(type(x) is not int or x < 0 for x in self.query_heads)
                or not self.component_names
                or len(set(self.component_names)) != len(self.component_names)):
            raise ValueError("Explicit backend head/component selection required")


@dataclass(frozen=True)
class LogicalHeadView:
    layer: int
    bank: str
    query_head: int
    material_id: str
    input_start: int
    input_end: int
    material_start: int
    material_end: int
    required_pages: Tuple[PhysicalPageKey, ...]

    @property
    def view_id(self):
        return digest(asdict(self))


@dataclass(frozen=True)
class PhysicalPageRequest:
    key: PhysicalPageKey
    nbytes: int
    kind: str
    position_policy: str
    bank: str


class PageAllocator(Protocol):
    def snapshot(self) -> Mapping[str, Any]: ...
    def peek(self, rank: int, key: PhysicalPageKey) -> Any: ...


class TPPlanner(Protocol):
    def plan(self, works: Tuple[HeadWork, ...]) -> Any: ...


@dataclass(frozen=True)
class HeadCost:
    dense_compute_cost: float
    reuse_compute_cost: float
    correction_cost: float
    calibration_evidence: str
    allow_reuse: bool = True

    def __post_init__(self):
        if (not self.calibration_evidence or type(self.allow_reuse) is not bool
                or any(not math.isfinite(x) or x < 0 for x in
                       (self.dense_compute_cost,self.reuse_compute_cost,self.correction_cost))):
            raise ValueError("Explicit backend-calibrated head costs required")


@dataclass(frozen=True)
class HeadRequestEnvelope:
    request_uid: str
    model_id: str
    input_ids_sha256: str
    native_prefix_tokens: int
    input_tokens: int
    documents: Tuple[EventBoundDocument, ...]
    layouts: Tuple[HeadLayout, ...]
    views: Tuple[LogicalHeadView, ...]
    pages: Tuple[PhysicalPageRequest, ...]
    # Full requirements include unselected heads. They prevent a partial policy
    # selection from claiming complete token coverage at accounting time.
    full_views: Tuple[LogicalHeadView, ...]
    execution_views: Tuple[LogicalHeadView, ...]
    complete_heads: bool
    head_works: Tuple[HeadWork, ...]
    view_work_ids: Tuple[Tuple[str, str], ...]
    allocation_plan: Any
    tp_plan: Any
    unsupported: Tuple[str, ...]
    complete_model_layout_evidence: Optional[str]
    original_payload_sha256: Optional[str]

    @property
    def status(self):
        return "head_sidecar_planned" if self.head_works and not self.unsupported else "native_prefix_only"

    @property
    def requested_target_token_union(self):
        return union_length((v.input_start, v.input_end) for v in self.views)

    @property
    def unique_physical_bytes(self):
        return sum(p.nbytes for p in self.pages)

    @property
    def execution_scope(self):
        return ("complete_query_heads_for_event_bound_spans" if self.complete_heads else
                "selected_cache_views_only_caller_must_execute_remaining_heads")

    @property
    def execution_target_token_union(self):
        return union_length((v.input_start,v.input_end) for v in self.execution_views)


def _views_for(document, layouts, selected, prefix):
    lo = max(prefix, document.input_start)
    hi = document.input_end
    if lo >= hi:
        return (), (), {}
    a = document.material_start + lo - document.input_start
    z = document.material_start + hi - document.input_start
    views, full, pages = [], [], {}
    for layout in layouts:
        selection = selected.get(layout.layer)
        all_heads = tuple(range(layout.query_heads))
        all_names = tuple(c.name for c in layout.components if c.kind != "head_output")
        def dependencies(bank):
            return tuple(name for name in all_names if layout.component(name).bank == "auxiliary"
                         and bank in layout.component(name).dependency_banks)
        def remember(keys):
            for key in keys:
                spec=layout.component(key.component)
                page=PhysicalPageRequest(key,spec.nbytes(key),spec.kind,spec.position_policy,spec.bank)
                old=pages.get(key)
                if old is not None and old!=page:
                    raise ValueError("Aliased physical page has inconsistent authoritative geometry")
                pages[key]=page
        for bank in ("global","swa"):
            direct = tuple(name for name in all_names if layout.component(name).bank == bank)
            if not direct:
                continue
            names = direct+dependencies(bank)
            full_map = layout.page_views(document.material_id, document.material_version,
                document.variant_id, document.material_tokens, a, z, all_heads, names)
            full.extend(LogicalHeadView(layout.layer, bank, q, document.material_id, lo, hi, a, z, keys)
                        for q, keys in full_map.items())
        if selection is None:
            continue
        if any(layout.component(name).kind == "head_output" for name in selection.component_names):
            raise ValueError("query_head_output_cache_is_not_supported_by_this_policy")
        # Unmapped auxiliary pages remain storage metadata. They never become
        # attention Qhead work or acquire an invented consumer bank.
        auxiliary = tuple(name for name in selection.component_names
                          if layout.component(name).bank == "auxiliary")
        if auxiliary:
            for keys in layout.page_views(document.material_id,document.material_version,
                    document.variant_id,document.material_tokens,a,z,selection.query_heads,auxiliary).values():
                remember(keys)
        for bank in ("global","swa"):
            direct = tuple(name for name in selection.component_names if layout.component(name).bank == bank)
            if not direct:
                continue
            names = tuple(dict.fromkeys(direct+dependencies(bank)))
            chosen = layout.page_views(document.material_id, document.material_version,
                document.variant_id, document.material_tokens, a, z,
                selection.query_heads, names)
            for q, keys in chosen.items():
                keys = tuple(dict.fromkeys(keys))
                views.append(LogicalHeadView(layout.layer, bank, q, document.material_id, lo, hi, a, z, keys))
                remember(keys)
    return tuple(views), tuple(full), pages


def build_head_request(request_uid: str, input_ids, documents, layouts, *,
                       native_prefix_tokens: int, selections=None,
                       allocator: Optional[PageAllocator] = None,
                       planner: Optional[TPPlanner] = None,
                       cost_model: Optional[Callable[[LogicalHeadView], HeadCost]] = None,
                       required_auxiliary_components: Optional[Mapping[int, Tuple[str,...]]] = None,
                       complete_heads: bool = True,
                       complete_model_layout_evidence: Optional[str] = None,
                       original_payload: Optional[bytes] = None):
    """Build an OOB envelope; no callback receives or changes model payload.

    No selection means all described KV/latent/index/state components. Query
    head outputs remain a reserved type and are never cached by this policy.
    Neither missing layers nor missing architecture geometry are synthesized.
    ``complete_model_layout_evidence`` is needed for full-model KV-token credit;
    selected-scope and physical head-token counts remain separately labelled.
    ``selections`` determines cache eligibility. By default all unselected heads
    in event-bound spans are assigned compute work. Selected-only execution is
    an explicit caller-owned scope, never advertised as complete attention.
    Unsupported head features retain the original native-prefix inference path.
    """
    if not isinstance(request_uid, str) or not request_uid:
        raise ValueError("Actual gateway request UID required")
    if type(complete_heads) is not bool:
        raise TypeError("Explicit complete-head execution scope required")
    ids = tuple(input_ids)
    if (any(type(x) is not int or x < 0 for x in ids)
            or type(native_prefix_tokens) is not int
            or not 0 <= native_prefix_tokens <= len(ids)):
        raise ValueError("Actual input IDs and native prefix token count required")
    if original_payload is not None and not isinstance(original_payload, bytes):
        raise TypeError("Original wire payload must be opaque bytes")
    documents, layouts = tuple(documents), tuple(layouts)
    if any(not isinstance(x, EventBoundDocument) for x in documents):
        raise TypeError("Only qualified EventBoundDocument inputs accepted")
    if any(not isinstance(x, HeadLayout) for x in layouts):
        raise TypeError("Only authoritative HeadLayout inputs accepted")
    unsupported = []
    model_ids = {x.model_id for x in layouts}
    model_id = next(iter(model_ids)) if len(model_ids) == 1 else ""
    if (not layouts or len(model_ids) != 1
            or len({x.layer for x in layouts}) != len(layouts)):
        unsupported.append("missing_or_ambiguous_authoritative_model_layout")
    geometry = {}
    for layout in layouts:
        for c in layout.components:
            identity = (layout.model_id,layout.layer if c.source_layer is None else c.source_layer,c.name)
            physical = (c.physical_heads,c.head_dim,c.dtype_bytes,c.page_tokens,c.tokens_per_row,
                        c.kind,c.position_policy,c.bank)
            if identity in geometry and geometry[identity] != physical:
                unsupported.append("aliased_source_component_has_conflicting_geometry")
            geometry[identity] = physical
    for layer,names in (required_auxiliary_components or {}).items():
        matches=[x for x in layouts if x.layer==layer]
        if len(matches)!=1:
            unsupported.append("required_auxiliary_has_unknown_authoritative_layer")
            continue
        for name in names:
            try:component=matches[0].component(name)
            except KeyError:
                unsupported.append("required_auxiliary_component_is_unknown");continue
            if component.bank!="auxiliary" or not component.dependency_banks:
                unsupported.append("required_auxiliary_dependency_bank_mapping_is_missing")
    if selections is None:
        selections = tuple(HeadSelection(x.layer, tuple(range(x.query_heads)),
            tuple(c.name for c in x.components if c.kind != "head_output"), x.layout_evidence)
            for x in layouts if any(c.kind != "head_output" for c in x.components))
    else:
        selections = tuple(selections)
        if any(not isinstance(x, HeadSelection) for x in selections):
            raise TypeError("HeadSelection must come from explicit backend policy")
    selected = {x.layer: x for x in selections}
    if (len(selected) != len(selections)
            or not set(selected).issubset({x.layer for x in layouts})):
        unsupported.append("selection_has_duplicate_or_unknown_layer")
    pages, views, full_views, accepted = {}, {}, {}, {}
    if not unsupported:
        try:
            sizes={}
            material_spans={}
            for doc in documents:
                if (doc.model_id != model_id or doc.input_end > len(ids)
                        or token_digest(ids[doc.input_start:doc.input_end]) != doc.span_token_ids_sha256):
                    raise ValueError("event_bound_document_actual_model_or_token_span_mismatch")
                identity=(doc.model_id,doc.material_id,doc.material_version,doc.variant_id)
                if identity in sizes and sizes[identity]!=doc.material_tokens:
                    raise ValueError("immutable_material_size_conflict")
                sizes[identity]=doc.material_tokens
                for other in material_spans.setdefault(identity,[]):
                    a=max(doc.material_start,other.material_start);b=min(doc.material_end,other.material_end)
                    if a<b and ids[doc.input_start+a-doc.material_start:doc.input_start+b-doc.material_start] != ids[other.input_start+a-other.material_start:other.input_start+b-other.material_start]:
                        raise ValueError("immutable_material_token_content_conflict")
                material_spans[identity].append(doc)
                v, f, p = _views_for(doc, layouts, selected, native_prefix_tokens)
                for key, page in p.items():
                    if key in pages and pages[key] != page:
                        raise ValueError("shared_physical_page_geometry_mismatch")
                    pages[key] = page
                for x in v:
                    views[x] = x
                for x in f:
                    full_views[x] = x
                accepted[doc] = doc
        except (ValueError, KeyError, IndexError, TypeError) as error:
            unsupported.append("head_geometry_or_binding_unsupported:" + str(error))
            pages, views, full_views, accepted = {}, {}, {}, {}
    ordered_pages = tuple(pages[k] for k in sorted(pages))
    ordered_views = tuple(sorted(views.values(), key=lambda x:
        (x.layer, x.bank, x.query_head, x.input_start, x.input_end, x.material_id)))
    def coordinate(v):
        return v.layer,v.bank,v.query_head,v.material_id,v.input_start,v.input_end
    complete_cache_ids=set()
    for view in ordered_views:
        matches=[full for full in full_views.values() if coordinate(full)==coordinate(view)]
        if len(matches)==1 and set(matches[0].required_pages).issubset(view.required_pages):
            complete_cache_ids.add(view.view_id)
    execution_views=[]
    if complete_heads:
        for full in sorted(full_views.values(),key=lambda x:
                (x.layer,x.bank,x.query_head,x.input_start,x.input_end,x.material_id)):
            matches=[v for v in ordered_views if coordinate(v)==coordinate(full)]
            if len(matches)>1:
                unsupported.append("ambiguous_cache_source_for_complete_head_execution")
            execution_views.append(matches[0] if len(matches)==1 and matches[0].view_id in complete_cache_ids else full)
    else:
        for selected in ordered_views:
            if selected.view_id in complete_cache_ids:
                execution_views.append(selected)
            else:
                matches=[v for v in full_views.values() if coordinate(v)==coordinate(selected)]
                if len(matches)!=1:
                    unsupported.append("partial_bank_needs_authoritative_complete_head_source")
                else:
                    execution_views.append(matches[0])
    execution_views=tuple(dict.fromkeys(execution_views))
    cache_view_ids=complete_cache_ids
    allocation, tp, works, view_work_ids = None, None, [], []
    if ordered_pages or execution_views:
        try:
            if allocator is None:
                unsupported.append("head_page_allocator_not_installed")
            if planner is None:
                unsupported.append("TP_head_planner_not_installed")
            if cost_model is None:
                unsupported.append("authoritative_head_cost_model_not_installed")
            if not execution_views:
                unsupported.append("no_global_or_swa_head_work_selected")
            if not unsupported:
                for view in execution_views:
                    cost = cost_model(view)
                    if not isinstance(cost,HeadCost):
                        raise ValueError("Backend cost model must return HeadCost")
                    work_id = "{}:{}:{}:{}-{}".format(view.layer,view.bank,view.query_head,
                                                      view.input_start,view.input_end)
                    works.append(HeadWork(work_id,view.layer,view.query_head,view.input_start,
                        view.input_end,view.required_pages if view.view_id in cache_view_ids else (),
                        cost.dense_compute_cost,cost.reuse_compute_cost,cost.correction_cost,
                        view.bank,cost.allow_reuse and view.view_id in cache_view_ids))
                    if view.view_id in cache_view_ids:
                        view_work_ids.append((view.view_id,work_id))
                if len({w.work_id for w in works}) != len(works):
                    raise ValueError("Alternative materials need authoritative source selection before scheduling")
                by_head={}
                for w in works:
                    by_head.setdefault((w.layer,w.bank,w.query_head),[]).append(w)
                for group in by_head.values():
                    ordered=sorted(group,key=lambda w:(w.token_start,w.token_end))
                    if any(a.token_end>b.token_start for a,b in zip(ordered,ordered[1:])):
                        raise ValueError("overlapping_head_work_requires_authoritative_source_selection")
                # Read-only admission/planning; no reserve/lookup/LRU touch here.
                if hasattr(planner,"allocator") and planner.allocator is not allocator:
                    raise ValueError("Scheduler and sidecar must refer to the same physical allocator")
                allocation = allocator.snapshot()
                tp = planner.plan(tuple(works))
        except (NotImplementedError, ValueError, KeyError, RuntimeError) as error:
            unsupported.append("head_allocation_or_placement_unavailable:" + type(error).__name__)
            # No speculative head action may replace original prefix inference.
            ordered_views, execution_views, ordered_pages, allocation, tp, works, view_work_ids = (), (), (), None, None, [], []
    return HeadRequestEnvelope(request_uid, model_id, token_digest(ids), native_prefix_tokens, len(ids),
        tuple(accepted), layouts, ordered_views, ordered_pages, tuple(full_views.values()),
        execution_views,complete_heads,
        tuple(works), tuple(view_work_ids),
        allocation, tp, tuple(unsupported), complete_model_layout_evidence,
        hashlib.sha256(original_payload).hexdigest() if original_payload is not None else None)


def head_request_digest(envelope):
    """Bind execution evidence to this actual request/input/geometry/placement."""
    return digest(dict(request_uid=envelope.request_uid,model_id=envelope.model_id,
        input_ids_sha256=envelope.input_ids_sha256,native_prefix_tokens=envelope.native_prefix_tokens,
        execution_scope=envelope.execution_scope,
        documents=[asdict(x) for x in envelope.documents],layouts=[asdict(x) for x in envelope.layouts],
        head_works=[asdict(x) for x in envelope.head_works],
        tp_plan=asdict(envelope.tp_plan) if envelope.tp_plan is not None else None))


@dataclass(frozen=True)
class NativePageLoad:
    key: PhysicalPageKey
    owner_rank: int
    resident_page_id: str
    transfer_id: str
    transferred_bytes: int

    def __post_init__(self):
        if (not isinstance(self.key, PhysicalPageKey) or type(self.owner_rank) is not int
                or self.owner_rank < 0 or not self.resident_page_id or not self.transfer_id
                or type(self.transferred_bytes) is not int or self.transferred_bytes < 0):
            raise ValueError("Actual page/rank/allocation/transfer identity required")


@dataclass(frozen=True)
class NativeViewConsumption:
    view_id: str
    input_start: int
    input_end: int
    owner_rank: int
    hit_pages: Tuple[PhysicalPageKey, ...]

    def __post_init__(self):
        if (not self.view_id or type(self.input_start) is not int
                or type(self.input_end) is not int or not 0 <= self.input_start < self.input_end
                or type(self.owner_rank) is not int or self.owner_rank < 0
                or not self.hit_pages or len(set(self.hit_pages)) != len(self.hit_pages)
                or any(not isinstance(x, PhysicalPageKey) for x in self.hit_pages)):
            raise ValueError("Actual native head-view/target interval/page consumption required")


@dataclass(frozen=True)
class BackendHeadLoadAck:
    request_uid: str
    native_request_id: str
    native_receipt_ref: str
    actual_gpu_load: bool
    loaded_pages: Tuple[NativePageLoad, ...]
    consumed_views: Tuple[NativeViewConsumption, ...] = ()
    fixture_only: bool = False
    tp_execution_receipt: Optional[Mapping[str, Any]] = None

    def __post_init__(self):
        if (not self.request_uid or not self.native_request_id or not self.native_receipt_ref
                or type(self.actual_gpu_load) is not bool
                or any(not isinstance(x, NativePageLoad) for x in self.loaded_pages)
                or any(not isinstance(x, NativeViewConsumption) for x in self.consumed_views)
                or self.actual_gpu_load != bool(self.loaded_pages)
                or (not self.actual_gpu_load and self.consumed_views)):
            raise ValueError("Native backend acknowledgement required; READY/plan is not a load")


def _covered_parts(view, loaded, page_kinds, *, kinds):
    groups = {}
    for key in view.required_pages:
        if page_kinds.get(key) not in kinds:
            continue
        coordinate = (key.layer, key.component, key.physical_head)
        groups.setdefault(coordinate, []).append(key)
    if not groups:
        return []
    # Split only at actual physical page boundaries. A target token earns full
    # view credit iff every required storage component/head covers that token.
    boundaries = {view.material_start, view.material_end}
    for keys in groups.values():
        for key in keys:
            boundaries.update((max(view.material_start, key.token_start),
                               min(view.material_end, key.token_end)))
    cuts = sorted(x for x in boundaries if view.material_start <= x <= view.material_end)
    result = []
    for a, b in zip(cuts, cuts[1:]):
        if all(any(k in loaded and k.token_start <= a and b <= k.token_end for k in keys)
               for keys in groups.values()):
            result.append((view.input_start + a - view.material_start,
                           view.input_start + b - view.material_start))
    return result


def account_head_receipt(envelope: HeadRequestEnvelope, ack: Optional[BackendHeadLoadAck]):
    """Count physical storage once, while preserving real replica/transfer cost.

    ``full_required_KV_tokens`` is storage coverage, never a claim that attention,
    correction or whole-token prefill computation was skipped. Query-head output
    is separate from KV/latent source pages. Physical page replication across TP
    ranks is counted as real resident/transfer cost, not deduplicated away.
    """
    planned = {p.key: p for p in envelope.pages}
    base = dict(request_uid=envelope.request_uid, status="planned_not_loaded",
        planned_unique_physical_pages=len(planned), planned_unique_physical_bytes=envelope.unique_physical_bytes,
        requested_target_token_union=envelope.requested_target_token_union,
        execution_target_token_union=envelope.execution_target_token_union,
        execution_scope=envelope.execution_scope,
        original_native_path_required_outside_bound_spans=True,
        native_prefix_tokens=envelope.native_prefix_tokens,
        C=envelope.input_tokens-envelope.native_prefix_tokens,
        unsupported=list(envelope.unsupported), original_payload_changed=False,
        native_actual_load_observed=False, unique_loaded_physical_page_bytes=None,
        actual_resident_page_bytes=None, actual_transferred_bytes=None,
        target_any_component_token_union=None, target_any_KV_token_union=None,
        physical_KV_head_tokens=None,
        logical_query_head_KV_tokens=None, selected_layout_full_required_KV_tokens=None,
        full_model_required_KV_tokens=None, whole_token_prefill_compute_saved=None)
    if ack is None:
        return base
    if not isinstance(ack, BackendHeadLoadAck) or ack.request_uid != envelope.request_uid:
        raise ValueError("Native acknowledgement belongs to another actual request")
    if ack.actual_gpu_load and envelope.status != "head_sidecar_planned":
        raise ValueError("Actual head load cannot be credited to a prefix-only envelope")
    loaded, allocations, transfers = {}, {}, {}
    for row in ack.loaded_pages:
        if row.key not in planned:
            raise ValueError("Native acknowledgement references an unplanned physical page")
        loaded[row.key] = planned[row.key]
        allocation = (row.owner_rank, row.resident_page_id)
        previous = allocations.get(allocation)
        if previous is not None and previous != row.key:
            raise ValueError("One resident page identity cannot name different physical pages")
        allocations[allocation] = row.key
        transfer = (row.transfer_id, row.owner_rank, row.key)
        previous = transfers.get(transfer)
        if previous is not None and previous != row.transferred_bytes:
            raise ValueError("Duplicate native transfer has conflicting byte counts")
        transfers[transfer] = row.transferred_bytes
    kinds = {p.key: p.kind for p in envelope.pages}
    execution = None
    if ack.consumed_views and ack.tp_execution_receipt is None:
        raise ValueError("Page loads do not prove actual TP/head work execution")
    if ack.tp_execution_receipt is not None:
        if (ack.tp_execution_receipt.get("request_uid")!=envelope.request_uid
                or ack.tp_execution_receipt.get("native_request_id")!=ack.native_request_id
                or ack.tp_execution_receipt.get("head_request_digest")!=head_request_digest(envelope)):
            raise ValueError("Head execution proof belongs to another request/native input or plan")
        execution = verify_execution_receipt(envelope.tp_plan,ack.tp_execution_receipt)
        if (ack.fixture_only != (ack.tp_execution_receipt.get("backend_kind")=="cpu_fixture")
                or (not ack.fixture_only and not execution["actual_GPU_execution"])):
            raise ValueError("Actual head execution cannot inherit CPU-fixture or non-GPU credit")
    work_ids=dict(envelope.view_work_ids)
    assignments={a.work.work_id:a for a in envelope.tp_plan.assignments} if ack.consumed_views else {}
    # Full requirements may include pages/heads omitted by the selection policy.
    for view in envelope.full_views:
        layout = next(x for x in envelope.layouts if x.layer == view.layer)
        for key in view.required_pages:
            kinds[key] = layout.component(key.component).kind
    any_target, any_kv_target, physical, logical, logical_banks = [], [], {}, {}, {}
    by_view = {v.view_id: v for v in envelope.views}
    actual_uses=[]
    for consumed in ack.consumed_views:
        view = by_view.get(consumed.view_id)
        assignment=assignments.get(work_ids.get(consumed.view_id))
        if (view is None or not view.input_start <= consumed.input_start < consumed.input_end <= view.input_end
                or not set(consumed.hit_pages).issubset(view.required_pages)
                or not set(consumed.hit_pages).issubset(loaded)
                or assignment is None or assignment.mode!="reuse" or assignment.rank!=consumed.owner_rank
                or any((consumed.owner_rank,key) not in {(r.owner_rank,r.key) for r in ack.loaded_pages}
                       for key in consumed.hit_pages)):
            raise ValueError("Consumption acknowledgement has unknown view, interval or unloaded page")
        hits = set(consumed.hit_pages)
        for key in hits:
            a, b = max(key.token_start, view.material_start), min(key.token_end, view.material_end)
            if a >= b:
                continue
            target = (max(consumed.input_start,view.input_start+a-view.material_start),
                      min(consumed.input_end,view.input_start+b-view.material_start))
            if target[0] >= target[1]:
                continue
            any_target.append(target)
            if kinds[key] in _KV_KINDS:
                any_kv_target.append(target)
                physical.setdefault((planned[key].bank,key.layer,key.component,key.physical_head), []).append(target)
        covered = [(max(a,consumed.input_start),min(b,consumed.input_end))
                   for a,b in _covered_parts(view, hits, kinds, kinds=_KV_KINDS)
                   if max(a,consumed.input_start)<min(b,consumed.input_end)]
        coordinate = (view.layer, view.bank, view.query_head)
        logical_banks.setdefault(coordinate, []).extend(covered)
        actual_uses.append((view,consumed,hits))
    # Intersect all Qhead/layer requirements per target token, rather than union
    # partial-head coverage and mistakenly crediting a full token.
    required = {}
    actual_view_coverage={}
    authoritative_banks={}
    for view in envelope.full_views:
        if any(kinds.get(k) in _KV_KINDS for k in view.required_pages):
            required.setdefault((view.layer, view.bank, view.query_head), []).append(view)
            for selected,consumed,hits in actual_uses:
                if ((view.layer,view.bank,view.query_head,view.material_id) !=
                        (selected.layer,selected.bank,selected.query_head,selected.material_id)):
                    continue
                full_covered=[(max(a,consumed.input_start),min(b,consumed.input_end))
                    for a,b in _covered_parts(view,hits,kinds,kinds=_KV_KINDS)
                    if max(a,consumed.input_start)<min(b,consumed.input_end)]
                actual_view_coverage.setdefault(view.view_id,[]).extend(full_covered)
                authoritative_banks.setdefault((view.layer,view.bank,view.query_head),[]).extend(full_covered)
    boundaries = sorted({x for views in required.values() for v in views for x in (v.input_start,v.input_end)} |
        {point for intervals in actual_view_coverage.values() for segment in intervals for point in segment})
    full = []
    for a,b in zip(boundaries,boundaries[1:]):
        active = [v for vs in required.values() for v in vs if v.input_start <= a and b <= v.input_end]
        def view_covers(v):
            return any(x <= a and b <= y for x,y in actual_view_coverage.get(v.view_id,()))
        if active and all(view_covers(v) for v in active):
            full.append((a,b))
        for layer, head in {(v.layer,v.query_head) for v in active}:
            head_views=[v for v in active if (v.layer,v.query_head)==(layer,head)]
            if head_views and all(view_covers(v) for v in head_views):
                logical.setdefault((layer,head),[]).append((a,b))
    by_kind = {}
    for key,page in loaded.items():
        item=by_kind.setdefault(page.kind,dict(unique_pages=0,unique_bytes=0))
        item['unique_pages']+=1;item['unique_bytes']+=page.nbytes
    by_bank = {}
    for key,page in loaded.items():
        bank = by_bank.setdefault(page.bank,dict(unique_pages=0,unique_bytes=0,
            data_KV_unique_bytes=0,auxiliary_unique_bytes=0,physical_KV_head_tokens=0,
            logical_bank_query_head_KV_tokens=0))
        bank['unique_pages']+=1;bank['unique_bytes']+=page.nbytes
        bank['data_KV_unique_bytes' if page.kind in _KV_KINDS else 'auxiliary_unique_bytes']+=page.nbytes
    for coordinate,intervals in physical.items():
        by_bank[coordinate[0]]['physical_KV_head_tokens']+=union_length(intervals)
    for coordinate,intervals in authoritative_banks.items():
        by_bank.setdefault(coordinate[1],dict(unique_pages=0,unique_bytes=0,
            data_KV_unique_bytes=0,auxiliary_unique_bytes=0,physical_KV_head_tokens=0,
            logical_bank_query_head_KV_tokens=0))['logical_bank_query_head_KV_tokens']+=union_length(intervals)
    per_rank={}
    for (rank,_),key in allocations.items():
        row=per_rank.setdefault(rank,dict(resident_bytes=0,transferred_bytes=0,resident_pages=0))
        row['resident_bytes']+=planned[key].nbytes;row['resident_pages']+=1
    for (_,rank,_),size in transfers.items():
        per_rank.setdefault(rank,dict(resident_bytes=0,transferred_bytes=0,resident_pages=0))['transferred_bytes']+=size
    base.update(status=("CPU_fixture_load_ack" if ack.fixture_only else "native_load_acknowledged")
                      if ack.actual_gpu_load else "native_no_head_load_acknowledged",
        native_actual_load_observed=ack.actual_gpu_load and not ack.fixture_only,
        native_receipt_ref=ack.native_receipt_ref,native_request_id=ack.native_request_id,
        actual_gpu_load_ack=ack.actual_gpu_load,fixture_only=ack.fixture_only,
        unique_loaded_physical_page_bytes=sum(x.nbytes for x in loaded.values()),
        actual_resident_page_bytes=sum(planned[key].nbytes for key in allocations.values()),
        actual_transferred_bytes=sum(transfers.values()),unique_loaded_physical_pages=len(loaded),
        resident_page_allocations=len(allocations),actual_transfer_events=len(transfers),
        target_any_component_token_union=union_length(any_target),
        target_any_KV_token_union=union_length(any_kv_target),
        physical_KV_head_tokens=sum(union_length(x) for x in physical.values()),
        logical_query_head_KV_tokens=sum(union_length(x) for x in logical.values()),
        logical_bank_query_head_KV_tokens=sum(union_length(x) for x in authoritative_banks.values()),
        selected_component_logical_bank_query_head_tokens=sum(union_length(x) for x in logical_banks.values()),
        selected_layout_full_required_KV_tokens=union_length(full),
        full_model_required_KV_tokens=union_length(full) if envelope.complete_model_layout_evidence else None,
        by_component_kind=by_kind, by_bank=by_bank,
        by_rank=per_rank,
        physical_head_hit_masks=[dict(bank=k[0],source_layer=k[1],component=k[2],physical_head=k[3],
            input_token_intervals=merge_intervals(v)) for k,v in sorted(physical.items())],
        head_hit_masks=[dict(layer=k[0],bank=k[1],query_head=k[2],input_token_intervals=merge_intervals(v))
                        for k,v in sorted(authoritative_banks.items())],
        selected_component_head_hit_masks=[dict(layer=k[0],bank=k[1],query_head=k[2],
            input_token_intervals=merge_intervals(v),coverage_scope="selected_KV_components_only")
            for k,v in sorted(logical_banks.items())],
        query_head_output_cached=False,
        native_consumed_view_count=len(ack.consumed_views),
        TP_head_execution_verification=execution,
        actual_GPU_head_execution=(execution["actual_GPU_execution"] and not ack.fixture_only)
            if execution is not None else None)
    return base
