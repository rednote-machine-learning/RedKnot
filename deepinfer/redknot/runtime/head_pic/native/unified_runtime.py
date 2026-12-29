"""One request path for head PIC, physical pages/CoW and actual head TP.

Backend dispatch is the existing model process-group boundary, not a reference
forward. It must execute all workers and return actual batch/page provenance.
This module never substitutes page readiness for execution or assumes equal
text establishes native KV compatibility.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from threading import RLock
from uuid import uuid4

from ..controller import HeadExecutionController, ExecutionFailed
from ..cow import CowPageManager, CowPolicy
from ..integration.adapter import (HeadRequestEnvelope, BackendHeadLoadAck, NativePageLoad,
    NativeViewConsumption, account_head_receipt, head_request_digest)
from ..integration.cow_adapter import bind_cow_request, release_cow_binding, account_cow_receipt
from ..model import PhysicalPageKey, digest
from ..pages import PageError
from .cow_store import CowCleanupPending
from .page_bank import PageBankProvider
from .position import PagePositionBinding


def _plain(value):
    from collections.abc import Mapping
    if isinstance(value,Mapping):return {k:_plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [_plain(v) for v in value]
    return value


@dataclass(frozen=True)
class UnifiedBankPolicy:
    global_mode: str
    swa_mode: str
    evidence_ref: str

    def __post_init__(self):
        allowed={'shared_reuse','private_correct','private_recompute','compute'}
        if self.global_mode not in allowed or self.swa_mode not in allowed or not self.evidence_ref:
            raise ValueError('Explicit native bank reuse/compute policy required')

    def mode(self,bank):
        return self.global_mode if bank=='global' else self.swa_mode


@dataclass(frozen=True)
class CowMutation:
    logical_page: PhysicalPageKey
    write_id: str
    modifier: object
    output_position_variant: str
    producer_event_ref: str
    kind: str                       # actual position_correction or fresh_recompute

    def __post_init__(self):
        if (type(self.logical_page) is not PhysicalPageKey or not callable(self.modifier)
                or not self.write_id or not self.output_position_variant or not self.producer_event_ref
                or self.kind not in ('position_correction','fresh_recompute')):
            raise ValueError('Exact private native mutation and position provenance required')


@dataclass
class UnifiedDispatchInputs:
    request_context: dict
    envelope: HeadRequestEnvelope
    bank_inputs: dict
    queries: object
    attention_scales: dict
    sinks: object
    native_inputs: object
    store: object
    unpackers: dict
    position_resolver: object
    fresh_component: object
    replicated_query_receipt: object = None

    def page_provider(self,leases_by_rank):
        return PageBankProvider(self.store,leases_by_rank,
            {x.layer:x for x in self.envelope.layouts},self.bank_inputs,
            unpackers=self.unpackers,position_resolver=self.position_resolver,
            fresh_component=self.fresh_component)


@dataclass(frozen=True)
class UnifiedExecutionResult:
    operation_id: str
    envelope: HeadRequestEnvelope
    execution: object
    acknowledgement: BackendHeadLoadAck
    accounting: dict
    cleanup_complete: bool
    recovery_id: str | None
    mutation_receipts: tuple
    private_replica_receipts: tuple


class UnifiedExecutionFailed(RuntimeError):
    def __init__(self,operation_id,cause,recovery_id=None):
        self.operation_id=operation_id;self.recovery_id=recovery_id;self.cause=cause
        super().__init__(str(cause)+('' if recovery_id is None else '; unified cleanup handle: '+recovery_id))


class RequestPrivateReplicas:
    """Own actual foreign-rank private copies until consumption and retirement."""
    def __init__(self,allocator,store,request_uid,source_rank,private_keys):
        self.allocator,self.store=allocator,store
        self.request_uid,self.source_rank=request_uid,source_rank
        self.private_keys=set(private_keys);self.leases={};self.receipts={};self.retirements={}

    def authorize_plan(self,snapshot,plan):
        if snapshot.request_id!=self.request_uid or snapshot.rank!=self.source_rank or not self.private_keys.issubset(snapshot.private_keys):
            raise PageError('Private TP replicas belong to a different request owner')
        for transfer in plan.transfers:
            if transfer.key in self.private_keys and transfer.src_rank!=self.source_rank:
                raise PageError('Private replica transfer needs this request canonical owner')

    def register_consumers(self,leases):
        for rank,lease in leases.items():
            keys=tuple(k for k in lease.keys if k in self.private_keys)
            for key in keys:
                resident=self.allocator.peek(rank,key)
                if resident is None:raise PageError('Actual TP private replica disappeared')
                self.receipts[rank,key]=dict(request_uid=self.request_uid,rank=rank,key=asdict(key),
                    physical_nbytes=resident.nbytes,backend_handle=resident.backend_handle,
                    actual_resident=True,foreign_replica=rank!=self.source_rank)
            if keys and rank!=self.source_rank and rank not in self.leases:
                self.leases[rank]=self.allocator.acquire_view(rank,{0:keys})

    def retire(self):
        # Controller already acknowledged completion/quiescence. Request source
        # pins are released separately by its CowPageManager before retirement.
        self.release_pins()
        inventory=self.allocator.snapshot()['pages'];by_rank={}
        for row in inventory:
            key=PhysicalPageKey(**row['key'])
            if key in self.private_keys:by_rank.setdefault(row['rank'],[]).append(key)
        for rank,keys in sorted(by_rank.items()):
            plan=self.retirements.get(rank)
            if plan is None:
                plan=self.allocator.evict_keys(rank,tuple(sorted(keys)));self.retirements[rank]=plan
            result=self.store.evict(plan)
            if isinstance(result,dict):continue
            del self.retirements[rank]
        return not self.retirements

    def release_pins(self):
        for rank,lease in tuple(self.leases.items()):
            self.allocator.release_lease(lease.lease_id);del self.leases[rank]


@dataclass
class _Scope:
    operation_id: str
    original: HeadRequestEnvelope
    source_rank: int
    manager: object = None
    binding: object = None
    tracker: object = None
    controller: object = None
    controller_recovery: str | None = None
    pending_write: object = None
    mutations: list = field(default_factory=list)
    execution: object = None
    owner_released: bool = False
    external_manager: bool = False


class UnifiedHeadRuntime:
    """Native producer -> pages/CoW -> head TP -> actual consume -> cleanup.

    dispatch(plan, leases, UnifiedDispatchInputs) invokes the real model TP
    group, closes/synchronizes its page providers and returns its execution
    receipt. abort_dispatch has the controller's quiescent-cleanup contract.
    No prefix-only/model fallback is silently invoked by this runtime.
    """
    def __init__(self,allocator,store,planner,*,dispatch,abort_dispatch,
                 unpackers=None,position_resolver=None,synchronize_residencies=None,
                 private_namespace=None):
        if store.allocator is not allocator or planner.allocator is not allocator:
            raise ValueError('All modules must use the same physical allocator')
        self.allocator,self.store,self.planner=allocator,store,planner
        self.dispatch,self.abort_dispatch=dispatch,abort_dispatch
        self.unpackers,self.position_resolver=dict(unpackers or {}),position_resolver
        self.synchronize_residencies=synchronize_residencies
        self.private_namespace=private_namespace
        self._scopes={};self._lock=RLock()

    def _eligible(self,envelope,rank,policy):
        usable={v.view_id for v in envelope.views if policy.mode(v.bank)!='compute'
                and all(self.allocator.peek(rank,k) is not None for k in v.required_pages)}
        views=tuple(v for v in envelope.views if v.view_id in usable)
        works=tuple(w if w.allow_reuse and w.required_pages and policy.mode(w.bank)!='compute'
            and all(self.allocator.peek(rank,k) is not None for k in w.required_pages) else
            replace(w,required_pages=(),allow_reuse=False) for w in envelope.head_works)
        keys={k for w in works for k in w.required_pages}
        return replace(envelope,views=views,pages=tuple(p for p in envelope.pages if p.key in keys),
            head_works=works,view_work_ids=tuple((v,w) for v,w in envelope.view_work_ids if v in usable),
            allocation_plan=self.allocator.snapshot(),tp_plan=self.planner.plan(works))

    def _rebind_inputs(self,inputs,binding,mutation_info):
        if binding is None:return dict(inputs)
        mapping={b.logical_source:b.physical_page for b in binding.page_bindings}
        def rebind(raw):
            if "variants" in raw:
                variants={}
                for item in raw["variants"].values():
                    revised=rebind(item)
                    signature=digest([asdict(k) for k in sorted(revised.get("page_keys",()))])
                    variants[signature]=revised
                return dict(raw,variants=variants)
            source=dict(raw)
            if source.get('complete_native_bank') is not True or not source.get('native_bank_evidence'):
                raise PageError('Unified attention requires the complete original native bank')
            old=tuple(source.get('page_keys',()));keys=tuple(mapping.get(k,k) for k in old)
            source['page_keys']=keys
            geometry=dict(source.get('index_geometry',{}));geometry['page_order_sha256']=digest([asdict(k) for k in keys]);source['index_geometry']=geometry
            position_rows={};typed=[]
            for logical,key in zip(old,keys):
                info=dict(source.get('page_positions',{}).get(logical,{}))
                if not info.get('provenance_ref') or not info.get('source_position_variant'):
                    raise PageError('Actual per-page native positions are missing')
                mutation=mutation_info.get(logical)
                if mutation is not None:
                    info.update(source_position_variant=mutation.output_position_variant,
                        position_already_materialized=True,materialization_event_ref=mutation.producer_event_ref)
                    if 'target_positions' in info:info['source_positions']=info['target_positions']
                position_rows[key]=info
                typed.append(PagePositionBinding(key,info['source_position_variant'],info['provenance_ref'],
                    binding.envelope.request_uid if key!=logical else None))
            source['page_positions']=position_rows;source['position_bindings']=tuple(typed)
            segments=[]
            for item in source.get('segments',()):
                item=dict(item)
                if item.get('kind')=='pages':item['page_keys']=tuple(mapping.get(k,k) for k in item['page_keys'])
                segments.append(item)
            if segments:source['segments']=tuple(segments)
            return source
        return {coordinate:rebind(raw) for coordinate,raw in inputs.items()}

    def _acknowledgement(self,envelope,execution,native_request_id):
        receipt=execution.execution_receipt
        assignments={a.work.work_id:a for a in execution.plan.assignments}
        batches={b['batch_id']:b for b in receipt['execution_batches']};actual={w['work_id']:w for w in receipt['work']}
        consumed=[];loads={};transfers={(r['dst_rank'],PhysicalPageKey(**r['key'])):r for r in execution.transfer_receipts}
        work_ids=dict(envelope.view_work_ids)
        for view in envelope.views:
            assignment=assignments[work_ids[view.view_id]]
            if assignment.mode!='reuse':continue
            proof=batches[actual[assignment.work.work_id]['execution_batch_id']]['bank_provenance']
            if proof.get('complete_native_bank') is not True or proof.get('KV_concatenation_bytes')!=0:
                raise PageError('A material-only/densely copied bank cannot certify unified consumption')
            observed={PhysicalPageKey(**row['key']):row['handle'] for row in proof.get('physical_pages',())}
            if any(k not in observed for k in view.required_pages):raise PageError('Execution did not consume this head actual pages')
            consumed.append(NativeViewConsumption(view.view_id,view.input_start,view.input_end,assignment.rank,view.required_pages))
            for key in view.required_pages:
                resident=self.allocator.peek(assignment.rank,key)
                if resident is None or resident.backend_handle!=observed[key]:raise PageError('Actual consumed page identity changed')
                transfer=transfers.get((assignment.rank,key))
                loads[assignment.rank,key]=NativePageLoad(key,assignment.rank,resident.backend_handle,
                    transfer['transfer_id'] if transfer else 'resident:'+resident.backend_handle,
                    transfer['physical_nbytes'] if transfer else 0)
        return BackendHeadLoadAck(envelope.request_uid,native_request_id,'unified:'+execution.operation_id,
            bool(loads),tuple(loads.values()),tuple(consumed),receipt['backend_kind']=='cpu_fixture',receipt)

    def execute(self,envelope,*,source_rank,policy,bank_inputs,mutations=(),native_request_id,
                queries,attention_scales,sinks=None,fresh_component=None,native_inputs=None,
                replicated_query_receipt=None,query_binding=None,cow_manager=None):
        if not isinstance(policy,UnifiedBankPolicy) or not isinstance(envelope,HeadRequestEnvelope) or not native_request_id:
            raise ValueError('Actual request envelope, native RID and explicit bank policy required')
        if envelope.status!='head_sidecar_planned':raise PageError('Qualified native head sidecar required')
        scope=_Scope('unified-'+uuid4().hex,envelope,source_rank)
        self._scopes[scope.operation_id]=scope
        try:
            selected=self._eligible(envelope,source_rank,policy);mutation_info={}
            if selected.pages:
                namespace=(self.private_namespace(envelope,native_request_id)
                    if callable(self.private_namespace) else self.private_namespace)
                manager=scope.manager=(cow_manager if cow_manager is not None else
                    CowPageManager(self.allocator,CowPolicy((),('global','swa')),
                        distributed_private_namespace=namespace))
                scope.external_manager=cow_manager is not None
                if not scope.external_manager:
                    by_head={}
                    for w in selected.head_works:
                        if w.required_pages:by_head.setdefault(w.query_head,set()).update(w.required_pages)
                    manager.fork_request(envelope.request_uid,source_rank,{h:tuple(sorted(ks)) for h,ks in by_head.items()},
                        {p.key:p.bank for p in selected.pages},{p.key:policy.evidence_ref for p in selected.pages})
                for mutation in mutations:
                    page=next((p for p in selected.pages if p.key==mutation.logical_page),None)
                    if page is None:raise PageError('Private mutation does not belong to eligible native source')
                    mode=policy.mode(page.bank)
                    if (mode not in ('private_correct','private_recompute') or
                            (mode=='private_recompute' and mutation.kind!='fresh_recompute')):
                        raise PageError('Mutation conflicts with the bank reuse/compute policy')
                    plan=manager.prepare_write(envelope.request_uid,page.key,mutation.write_id);scope.pending_write=plan
                    evidence={}
                    def modify(tensor,m=mutation):
                        proof=m.modifier(tensor)
                        if (not isinstance(proof,dict) or proof.get('native_producer_event_ref')!=m.producer_event_ref
                                or proof.get('request_uid')!=envelope.request_uid
                                or proof.get('target_position_variant')!=m.output_position_variant
                                or proof.get('operation_complete') is not True):
                            raise PageError('Native private modification lacks actual producer/position completion')
                        evidence.update(proof)
                    existing=plan.status=='SEALED'
                    sealed=self.store.write(manager,plan,modify);scope.pending_write=None
                    scope.mutations.append(dict(operation_id=sealed.operation_id,bank=page.bank,kind=mutation.kind,
                        clone_receipt=_plain(sealed.receipt),native_mutation_receipt=evidence,
                        clone_performed_this_execution=not existing,
                        KV_build_reused=mutation.kind!='fresh_recompute'))
                    mutation_info[page.key]=mutation
                for page in selected.pages:
                    if policy.mode(page.bank) in ('private_correct','private_recompute') and page.key not in mutation_info:
                        raise PageError('Private bank requires an actual write for every consumed page')
                snapshot=manager.assert_no_pending(envelope.request_uid)
                if self.synchronize_residencies is not None:self.synchronize_residencies()
                scope.tracker=RequestPrivateReplicas(self.allocator,self.store,envelope.request_uid,source_rank,snapshot.private_keys)
                scope.binding=bind_cow_request(selected,manager,planner=self.planner,replica_owner=scope.tracker)
                bound=scope.binding.envelope
            else:bound=selected
            rebound=self._rebind_inputs(bank_inputs,scope.binding,mutation_info)
            if query_binding is not None:
                queries,replicated_query_receipt=query_binding(bound)
            context=UnifiedDispatchInputs(dict(request_uid=envelope.request_uid,native_request_id=native_request_id,
                head_request_digest=head_request_digest(bound)),bound,rebound,queries,attention_scales,sinks,native_inputs,
                self.store,self.unpackers,self.position_resolver,fresh_component,replicated_query_receipt)
            def dispatch(plan,leases,inputs):
                if scope.tracker:scope.tracker.register_consumers(leases)
                return self.dispatch(plan,leases,inputs)
            scope.controller=HeadExecutionController(self.allocator,self.planner,transfer=self.store.copy_transfer,
                cleanup_transfer=self.store.cleanup_transfer,execute=dispatch,abort_execution=self.abort_dispatch)
            scope.execution=scope.controller.execute_plan(bound.tp_plan,context)
            ack=self._acknowledgement(bound,scope.execution,native_request_id)
            accounting=account_cow_receipt(scope.binding,ack) if scope.binding else account_head_receipt(bound,ack)
            accounting.update(unified_operation_id=scope.operation_id,bank_policy={b:policy.mode(b) for b in ('global','swa')},
                clone_bytes=sum(x['clone_receipt'].get('clone_bytes',0) for x in scope.mutations if x['clone_performed_this_execution']),
                native_mutation_receipts=scope.mutations,whole_prefill_compute_saved=None,
                private_recompute_is_not_KV_build_reuse=True)
            complete=self._cleanup(scope)
            result=UnifiedExecutionResult(scope.operation_id,bound,scope.execution,ack,accounting,complete,
                None if complete else scope.operation_id,tuple(scope.mutations),
                tuple(scope.tracker.receipts.values()) if scope.tracker else ())
            if complete:self._scopes.pop(scope.operation_id)
            scope.controller=None
            return result
        except BaseException as error:
            if isinstance(error,ExecutionFailed):scope.controller_recovery=error.recovery_id
            complete=False
            try:complete=self._cleanup(scope)
            except BaseException:pass
            if complete:self._scopes.pop(scope.operation_id)
            raise UnifiedExecutionFailed(scope.operation_id,error,None if complete else scope.operation_id) from error

    def _cleanup(self,scope):
        if scope.controller_recovery:return False
        if scope.pending_write is not None:
            plan=scope.manager.get_plan(scope.pending_write.operation_id)
            if plan.status=='PREPARED':scope.manager.abort_write(plan.operation_id)
            elif plan.status=='ISSUED':self.store.cleanup_write(scope.manager,plan)
            scope.pending_write=None
        if scope.binding is not None:
            release_cow_binding(scope.binding,scope.manager);scope.binding=None
        if scope.external_manager:
            if scope.tracker:scope.tracker.release_pins()
            return True
        if scope.manager is not None and scope.tracker is None:
            snapshot=scope.manager.get_request(scope.original.request_uid)
            scope.tracker=RequestPrivateReplicas(self.allocator,self.store,scope.original.request_uid,
                scope.source_rank,snapshot.private_keys)
        if scope.manager is not None and not scope.owner_released:
            scope.manager.release_request(scope.original.request_uid);scope.owner_released=True
        if scope.tracker is not None:return scope.tracker.retire()
        return True

    def finish_request(self,manager,request_uid):
        """Retire persistent per-request generations after their final layer."""
        snapshot=manager.get_request(request_uid)
        manager.release_request(request_uid)
        if hasattr(self.store,'retire_private_keys'):
            return self.store.retire_private_keys(request_uid,snapshot.private_keys)
        tracker=RequestPrivateReplicas(self.allocator,self.store,request_uid,snapshot.rank,snapshot.private_keys)
        complete=tracker.retire()
        return dict(request_uid=request_uid,cleanup_complete=complete,retirement_tracker=tracker)

    def recover(self,operation_id):
        scope=self._scopes.get(operation_id)
        if scope is None:raise PageError('Unknown or completed unified cleanup')
        if scope.controller_recovery:
            scope.controller.recover(scope.controller_recovery);scope.controller_recovery=None
        complete=self._cleanup(scope)
        if complete:self._scopes.pop(operation_id)
        return dict(operation_id=operation_id,cleanup_complete=complete,inference_retried=False)
