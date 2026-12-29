"""Batch-aware native prefix ownership. No Python KV copy or extra forward."""
from dataclasses import dataclass,field
import importlib.util
import hashlib
import time

from .engine_bridge import token_digest


def load_bridge(proof):
    path=proof['library_path']
    if hashlib.sha256(open(path,'rb').read()).hexdigest()!=proof['library_sha256']:
        raise ValueError('Native host ownership bridge changed')
    spec=importlib.util.spec_from_file_location(proof['module_name'],path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    if module.descriptor_contract!='native-fork-cow-prefix-v1' or not module.host_ownership_only:
        raise ValueError('Actual native prefix fork ownership bridge required')
    return module


def compact_compatible(k,source_n,target_n):
    # Exact host contract from native_prefix_contract.py, not a model comparison.
    return type(source_n) is int and source_n>=k+2 and (k<=target_n-140 or source_n==target_n)


def common_prefix(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:return i
    return min(len(a),len(b))


@dataclass
class _Active:
    request:object
    targets:tuple
    selected:object
    initial_P:int=0
    captures:list=field(default_factory=list)
    ranges:list=field(default_factory=list)
    cow_events:list=field(default_factory=list)
    evictions:list=field(default_factory=list)

    @property
    def target(self):
        return self.targets[-1] if self.targets else 0


class ParallelNativePrefix:
    """Budgeted historical native anchors; concurrent sequences may fork them.

    The actor is the only scheduler owner. CPU HTTP threads never mutate native
    ownership. Every real sequence is submitted before stepping the batch.
    """
    def __init__(self,engine,bridge,*,budget_bytes,cross_scope_reuse=True):
        self.engine,self.bridge,self.budget=engine,bridge,budget_bytes
        self.cross_scope_reuse=bool(cross_scope_reuse)
        self.active={};self.anchors={};self.generation=0;self.clock=0
        cache=engine.driver_worker.cache_engine
        self.state_bytes=cache.gpu_states.shape[1]*cache.gpu_states.element_size()
        self.block_bytes=cache.gpu_blocks.shape[1]*cache.gpu_blocks.element_size()
        self.native_state_slots=int(cache.gpu_states.shape[0])
        self.original_post=engine.post_schedule
        def post(outputs):
            result=self.original_post(outputs)
            pairs=outputs.clone_states.tolist();blocks=outputs.clone_blocks.tolist()
            if pairs or blocks:
                # Batch-scoped native copy evidence; do not attribute one
                # source refcount transition twice as physical copy bytes.
                event=dict(clone_states=pairs,clone_blocks=blocks,
                           prompt_run=bool(outputs.prompt_run),scope='native_batch')
                for item in self.active.values():item.cow_events.append(event)
            return result
        self.post_hook=post;engine.post_schedule=post

    def _touch(self,anchor):
        self.clock+=1;anchor['last_use']=self.clock

    def _usage(self,extra=None):
        values=list(self.anchors.values())+([] if extra is None else [extra])
        states={int(a['descriptor']['state_id']) for a in values}
        blocks={int(b) for a in values for b in a['descriptor']['block_table']}
        return dict(unique_state_ids=sorted(states),unique_block_ids=sorted(blocks),
            bytes=len(states)*self.state_bytes+len(blocks)*self.block_bytes)

    def _evict_oldest(self,item,reason):
        if not self.anchors:return False
        key=min(self.anchors,key=lambda k:self.anchors[k]['last_use'])
        anchor=self.anchors.pop(key)
        self.engine.scheduler.free_seq(anchor['sequence'])
        item.evictions.append(dict(anchor_id=key,reason=reason,
            prefix_tokens=anchor['tokens'],descriptor=anchor['descriptor']))
        return True

    def begin(self,request):
        if request.request_id in self.active:raise ValueError('Duplicate active native request')
        ids=request.prompt_token_ids;n=len(ids);selected=None
        # Two-pass when cross_scope_reuse is enabled: same-scope anchors preferred;
        # when disabled (task-scoped isolation), only anchors in the same task scope match.
        passes=(True,False) if self.cross_scope_reuse else (True,)
        for same_scope_first in passes:
            for a in sorted(self.anchors.values(),key=lambda a:(a['tokens'],a['last_use']),reverse=True):
                anchor_scope=a.get('scope')
                if same_scope_first and anchor_scope!=request.prefix_scope:continue
                if not same_scope_first and anchor_scope==request.prefix_scope:continue
                k=a['tokens']
                if k<=n-2 and tuple(ids[:k])==a['ids'] and compact_compatible(k,a['source_n'],n):
                    selected=a;self._touch(a);break
            if selected is not None:break
        initial_P=0 if selected is None else selected['tokens']
        # Multi-point prefix checkpoints: capture shared system/tool prefix boundary
        # plus the largest legal prompt tail checkpoint so sibling subagents sharing
        # the same system/tool prompt or early shared history hit native prefix fork-CoW.
        final_target=max(0,((n-2)//128)*128)
        candidates=set()
        if final_target>initial_P:
            candidates.add(final_target)
        # Add at most 2 strategic intermediate message-boundary checkpoints (e.g., end of system/tools)
        sys_end=0
        early_ends=[]
        for doc in getattr(request,'documents',()) or ():
            origin=doc.get('origin') or {}
            role=origin.get('role','')
            end=int(doc.get('input_end',0))
            if role=='system':
                sys_end=max(sys_end,end)
            elif end>=512:
                early_ends.append(end)
        for boundary in ([sys_end]+early_ends[:1]):
            c=(boundary//128)*128
            if c>initial_P and c<final_target-256 and c>=256:
                candidates.add(c)
        # Skip checkpoints already retained by an identical existing anchor in an eligible scope
        filtered=[]
        for c in sorted(candidates):
            if any(
                a['tokens']==c and a['ids']==tuple(ids[:c])
                and (self.cross_scope_reuse or a.get('scope')==request.prefix_scope)
                for a in self.anchors.values()
            ):
                continue
            if filtered and c-filtered[-1]<256:
                continue
            filtered.append(c)
        item=_Active(request,tuple(filtered),selected,initial_P)
        self.active[request.request_id]=item
        return item.initial_P

    def submit(self,request,port):
        item=self.active[request.request_id]
        p=port.params_factory(temperature=request.temperature,top_p=request.top_p,top_k=-1,
            max_tokens=request.max_tokens,ignore_eos=False,seq_seed=request.seed)
        # Pure-text requests never need async multimodal worker IPC; passing mm=None
        # works identically on both H800 NativeSnapshot and Ascend 950DT DeepInfer
        # and eliminates the fork-rebind vs multimodal-worker KeyError('mm_token_type') race.
        mm=None
        cuts=[c for c in item.targets if c>item.initial_P]
        fresh=self.engine.add_request(user_id='opencode',request_id=request.request_id,sampling_params=p,
            prompt_token_ids=port.array_factory(request.prompt_token_ids),multi_modal_data=mm,
            enqueue=False,chunk_checkpoints=cuts)
        if fresh is None:raise RuntimeError('Native request rejected')
        if item.selected is None:
            self.engine.scheduler.add_sequence(fresh);seq=fresh
        else:
            a=item.selected
            seq=self.engine.scheduler.fork_seq(a['sequence'],None,'_native_prefix_hit',p,
                fresh.so_matcher,-1,-1,fresh.seq_id,fresh.arrival_time)
            seq.swa_valid_start=a['descriptor']['swa_valid_start']
            self.bridge.rebind_fork(seq,fresh)
            d=dict(self.bridge.sequence_descriptor(seq));k=item.initial_P
            if not (d['num_cached_tokens']==d['previous_num_tokens']==k and
                    d['prompt_tokens']==len(request.prompt_token_ids) and d['output_tokens']==0
                    and d['schedule_status']=='WAITING' and d['mtp_info_slot']==0
                    and not d['mtp_has_draft_info']):
                raise RuntimeError('Native fork did not bind a fresh prefix continuation')
        if mm is not None and self.engine.multi_modal_processor is not None:
            self.engine.multi_modal_processor.add(request.request_id,mm,num_cached_tokens=seq.num_cached_tokens)
        return seq

    def capture(self,metadata,sequence):
        item=self.active.get(sequence.request_id)
        if item is None:return
        k=int(metadata['seqlen_k']);n=len(item.request.prompt_token_ids)
        if k not in item.targets or not metadata['is_prompt'] or metadata['is_placeholder']:return
        d=dict(self.bridge.sequence_descriptor(sequence))
        if not (k>0 and k%128==0 and k%d['block_size']==0 and k<=n-2
                and d['num_cached_tokens']==k and d['output_tokens']==0
                and d['schedule_status']=='WAITING' and d['total_inflight_tokens']==0
                and d['mtp_info_slot']==0 and not d['mtp_has_draft_info']):
            raise RuntimeError('Prefix capture is not a committed intermediate checkpoint')
        blocks=d['block_table'][:k//d['block_size']]
        cost=self.state_bytes+len(set(blocks))*self.block_bytes
        if cost>self.budget:
            item.captures.append(dict(tokens=k,status='over_budget',bytes=cost));return
        candidate=dict(descriptor=dict(state_id=d['state_id'],block_table=blocks))
        while self._usage(candidate)['bytes']>self.budget:
            if not self._evict_oldest(item,'native_unique_state_block_byte_budget'):break
        free_before=int(self.bridge.ownership(self.engine.scheduler,sequence)['free_state_slots'])
        required_free=max(1,len(self.active))
        while int(self.bridge.ownership(self.engine.scheduler,sequence)['free_state_slots'])<required_free:
            if not self._evict_oldest(item,'native_state_slots_for_concurrent_CoW'):
                item.captures.append(dict(tokens=k,status='native_state_slot_capacity',
                    free_state_slots=int(self.bridge.ownership(self.engine.scheduler,sequence)['free_state_slots']),
                    required_free=required_free));return
        import numpy as np
        anchor=self.engine.scheduler.fork_seq(sequence,np.asarray(blocks,dtype=np.int32),
            '_native_prefix_anchor',sequence.sampling_params,None,-1,-1,
            next(self.engine.seq_counter),time.perf_counter())
        self.bridge.detach_anchor(self.engine.scheduler,anchor,sequence)
        self.generation+=1;anchor.request_id='native-prefix-anchor:'+str(self.generation)
        retained=dict(self.bridge.sequence_descriptor(anchor))
        own=dict(self.bridge.ownership(self.engine.scheduler,anchor))
        if own['queue_occurrences'] or own['state_refcount']<2:
            raise RuntimeError('Native prefix anchor ownership is not retained')
        entry=dict(sequence=anchor,scope=item.request.prefix_scope,ids=tuple(item.request.prompt_token_ids[:k]),tokens=k,
                   source_n=n,bytes=cost,descriptor=retained)
        self._touch(entry);self.anchors['anchor-'+str(self.generation)]=entry
        item.captures.append(dict(tokens=k,retained_union=self._usage(),native_ownership=own,
            native_state_slots=self.native_state_slots,free_state_slots_before=free_before,
            concurrent_CoW_reserved_slots=required_free))

    def finish(self,request_id):
        item=self.active.pop(request_id);position=item.initial_P
        for frame in item.ranges:
            if frame['q_start']!=position:raise RuntimeError('Native prefix suffix has a gap')
            position=frame['q_end']
        if position!=len(item.request.prompt_token_ids):raise RuntimeError('Native input was not fully consumed')
        return dict(N=len(item.request.prompt_token_ids),P=item.initial_P,
            C=len(item.request.prompt_token_ids)-item.initial_P,scheduled_prefill_ranges=item.ranges,
            native_prefix_captures=item.captures,native_batch_CoW_events=item.cow_events,
            native_prefix_evictions=item.evictions,retained_native_prefix_union=self._usage(),
            native_state_slots=self.native_state_slots,native_prefix_budget_bytes=self.budget,
            checkpoint_policy='largest_legal_prompt_boundary_no_material_checkpoint',
            cached_prefix_method='budgeted_historical_native_fork_CoW_LRU_longest_compatible',python_KV_copy_bytes=0)

    def release_scope(self,scope):
        """Free all retained native prefix anchors owned by a finished task scope."""
        target=str(scope)
        keys=[k for k,a in self.anchors.items() if a.get('scope')==target]
        before=self._usage()['bytes']
        freed_tokens=0
        for k in keys:
            anchor=self.anchors.pop(k)
            self.engine.scheduler.free_seq(anchor['sequence'])
            freed_tokens+=int(anchor.get('tokens',0))
        after=self._usage()
        return dict(
            scope=target,
            freed_anchors=len(keys),
            freed_tokens=freed_tokens,
            freed_bytes=max(0,before-after['bytes']),
            retained_usage=after,
        )

    def close(self):
        if self.active:raise RuntimeError('Cannot close active native prefix requests')
        for anchor in self.anchors.values():self.engine.scheduler.free_seq(anchor['sequence'])
        self.anchors.clear()
        self.engine.post_schedule=self.original_post
