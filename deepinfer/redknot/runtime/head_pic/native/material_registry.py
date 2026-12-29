"""Native batch/event context and completed-request material KV registry.

Material identity comes from workflow mechanisms. Token IDs only verify an
already paired material/range. A source is eligible only after the serving
owner reports that exact logical/native request completed successfully.
"""
from __future__ import annotations
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from threading import RLock
import time

from ..model import PhysicalPageKey, digest
from ..pages import CapacityError, PageError

_lock=RLock();_pending=[];_current=None;_deferred_completions=[]


def set_native_batch_sidecar(sidecar):
    if (not isinstance(sidecar,dict) or sidecar.get('schema')!='head-pic-native-batch-sidecar-v1'
            or not sidecar.get('batch_id') or not isinstance(sidecar.get('frames'),list)):
        raise ValueError('Actual engine batch sidecar required')
    # Queue: asynchronous host submission must never overwrite an unconsumed
    # model batch. CP rank0 consumes once at the first prompt attention layer.
    with _lock:
        if sidecar.get('strategy') in ('native_prefix','prefix_only','baseline'):
            return
        _deferred_completions.extend(sidecar.get('completed_requests',()))
        if not any(frame.get('is_prompt') for frame in sidecar['frames']):return
        sidecar=dict(sidecar,completed_requests=list(_deferred_completions))
        _deferred_completions.clear();_pending.append(sidecar)


def synchronize_native_batch_sidecar(group=None, *, required=True):
    import torch.distributed as dist
    global _current
    if not dist.is_initialized():
        with _lock:
            if not _pending:
                if required:raise PageError('No actual native batch context was submitted')
                _current=None;return None
            _current=_pending.pop(0);return _current
    rank=dist.get_rank(group);payload=[None]
    if rank==0:
        with _lock:
            if not _pending:
                payload[0]=({'sidecar_error':'No actual native batch context was submitted'}
                            if required else {'native_warmup_without_sidecar':True})
            else:payload[0]=_pending.pop(0)
    src=0 if group is None else dist.get_global_rank(group,0)
    dist.broadcast_object_list(payload,src=src,group=metadata_group(group))
    if 'sidecar_error' in payload[0]:raise PageError(payload[0]['sidecar_error'])
    if payload[0].get('native_warmup_without_sidecar') is True:
        _current=None;return None
    _current=payload[0];return _current


def current_native_batch_sidecar():
    with _lock:
        if _current is None:raise PageError('Native batch context has not been synchronized')
        return _current


@dataclass(frozen=True)
class MaterialKVPage:
    key: PhysicalPageKey
    rank: int
    request_uid: str
    native_request_id: str
    source_event_ref: str
    producer_event_ref: str
    mechanism_material_key: str
    material_version: str
    material_start: int
    material_end: int
    token_ids: tuple
    source_positions: object
    position_variant: str
    backend_handle: str
    published_epoch_ns: int
    run_id: str = ''


class MechanismKVRegistry:
    """Rank-local real page publications, eligible after actual request finish."""
    def __init__(self,allocator,store,model_id,rank):
        self.allocator,self.store,self.model_id,self.rank=allocator,store,model_id,rank
        self._pages={};self._completed={};self._lock=RLock();self.events=[]

    def mark_completed(self,request_uid,native_request_id,finished_epoch_ns):
        if not request_uid or not native_request_id or type(finished_epoch_ns) is not int:
            raise ValueError('Actual completed request identity and timestamp required')
        with self._lock:self._completed[request_uid,native_request_id]=finished_epoch_ns

    def apply_completions(self,sidecar):
        for row in sidecar.get('completed_requests',()):
            if row.get('success',True) is True:
                self.mark_completed(row['request_uid'],row['native_request_id'],row['finished_epoch_ns'])

    def publish(self,*,frame,document,layer,spec,material_start,material_end,payload,source_positions,
                position_variant,producer_event_ref):
        import torch
        mechanism=document.get('mechanism_material_key')
        if (not mechanism or not producer_event_ref or not document.get('source_event_ref')
                or frame.get('model_id',self.model_id)!=self.model_id
                or not document['material_start']<=material_start<material_end<=document['material_end']):
            raise PageError('Publication requires an actual event-qualified material range')
        start=document['input_start']+material_start-document['material_start']
        end=start+material_end-material_start
        ids=tuple(frame['input_ids'][start:end])
        if len(ids)!=material_end-material_start:raise PageError('Material range is outside actual request tokens')
        key=PhysicalPageKey(self.model_id,layer,spec.name,0,mechanism,document['material_version'],
            'native-published-'+digest(dict(request_uid=frame['request_uid'],native_request_id=frame['native_request_id'],
                producer_event_ref=producer_event_ref,material_start=material_start,material_end=material_end)),
            material_start,material_end)
        if (not isinstance(payload,torch.Tensor) or not isinstance(source_positions,torch.Tensor)
                or source_positions.ndim!=1 or payload.shape[0]!=len(source_positions)):
            raise PageError('Actual native KV rows and positions required')
        with self._lock:
            old=self._pages.get(key)
            if old is not None and self.allocator.peek(self.rank,key) is not None:return old
            try:resident=self.store.publish_tensor(self.rank,key,spec,payload)
            except CapacityError:
                self.events.append(dict(event='publish_skipped_capacity',request_uid=frame['request_uid'],
                    native_request_id=frame['native_request_id'],key=asdict(key),actual_published_bytes=0))
                return None
            # Do not retain an entire native positions batch through one small
            # slice. This real metadata allocation is recorded separately.
            saved_positions=source_positions.detach().clone()
            page=MaterialKVPage(key,self.rank,frame['request_uid'],frame['native_request_id'],
                document['source_event_ref'],producer_event_ref,mechanism,document['material_version'],
                material_start,material_end,ids,saved_positions,position_variant,resident.backend_handle,time.time_ns(),frame.get('run_id',''))
            self._pages[key]=page
            self.events.append(dict(event='actual_material_KV_publish',request_uid=page.request_uid,
                native_request_id=page.native_request_id,key=asdict(key),physical_nbytes=resident.nbytes,
                producer_event_ref=producer_event_ref,source_event_ref=page.source_event_ref,
                position_metadata_bytes=saved_positions.numel()*saved_positions.element_size()))
            return page

    def eligible(self,frame,document,layer,bank,*,native_prefix_tokens):
        """Return exact saved physical subranges, never discover by token search."""
        mechanism=document.get('mechanism_material_key');now=time.time_ns();selected=[]
        if not mechanism:return ()
        frame_run=frame.get('run_id','')
        with self._lock:
            for page in self._pages.values():
                if (page.key.layer!=layer or page.key.component!=bank
                        or page.mechanism_material_key!=mechanism
                        or page.material_version!=document['material_version']
                        or (page.request_uid,page.native_request_id) not in self._completed
                        or self._completed[page.request_uid,page.native_request_id]>now):continue
                # Cross-run reuse: same-run pages preferred (score 1) over
                # cross-run pages (score 0), but cross-run is allowed when
                # mechanism_material_key (content hash) matches — this is what
                # enables LegoServe's local head bricks to be reused across
                # multi-agent workflow DAG runs sharing the same documents.
                # Token-ID equality below acts as the final correctness gate.
                if (not document['material_start']<=page.material_start<page.material_end<=document['material_end']):continue
                start=document['input_start']+page.material_start-document['material_start']
                end=start+page.material_end-page.material_start
                if start<max(native_prefix_tokens,frame['q_start']) or end>frame['q_end']:continue
                # Native coordinates only verify a pair already established by
                # repository/version/range or routed-message mechanism identity.
                if tuple(frame['input_ids'][start:end])!=page.token_ids:continue
                resident=self.allocator.peek(self.rank,page.key)
                if resident is None or resident.backend_handle!=page.backend_handle:continue
                # Same-run pages sort higher so they win tie-breaks in dedup below.
                same_run=1 if page.run_id==frame_run else 0
                selected.append((start,end,page,same_run))
        # Multiple earlier reads of one block must not duplicate target tokens.
        # Prefer same-run, then most-recently published within each position slot.
        result=[];end=-1
        for start,stop,page,same_run in sorted(selected,key=lambda x:(x[0],-x[3],-x[2].published_epoch_ns)):
            if start<end:continue
            result.append((start,stop,page));end=stop
        return tuple(result)

    def pin(self,pages,owner):
        pages=tuple(pages)
        if not pages:raise PageError('Cannot pin an empty native material reuse')
        return self.allocator.acquire_view(self.rank,{0:tuple(dict.fromkeys(p.key for p in pages))},owner)

    def evict_run(self,run_id):
        """Collectively release all unpinned material KV pages belonging to one task."""
        import gc
        world=getattr(self.store,'world_size',1)
        with self._lock:
            victims=sorted((k,p) for k,p in self._pages.items() if p.run_id==run_id)
        evicted_keys=[];skipped_pinned=[];pending=[];released_local=0
        for key,page in victims:
            if any((r:=self.allocator.peek(owner,key)) is not None and r.refcount>0 for owner in range(world)):
                skipped_pinned.append(key);continue
            all_released=True
            for owner in range(world):
                res_view=self.allocator.peek(owner,key)
                if res_view is None:continue
                plan=self.allocator.evict_keys(owner,(key,))
                res=self.store.evict(plan)
                if isinstance(res,dict):
                    gc.collect(0)
                    res=self.store.evict(plan)
                if isinstance(res,dict):
                    all_released=False
                elif owner==self.rank:
                    released_local+=plan.nbytes
            if not all_released:
                pending.append(key);continue
            with self._lock:
                self._pages.pop(key,None)
                self._completed.pop((page.request_uid,page.native_request_id),None)
            evicted_keys.append(key)
        return dict(run_id=run_id,evicted_pages=len(evicted_keys),
                    released_bytes_local=released_local,
                    skipped_pinned=len(skipped_pinned),
                    pending_pages=len(pending))

    def page_records(self):
        with self._lock:return tuple(self._pages.values())

from .control_plane import metadata_group
