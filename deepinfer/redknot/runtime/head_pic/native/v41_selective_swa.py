"""Native SWA miss-only projection using an event-qualified ready-page plan.

The query A projection still runs for every local query. Global compression,
indexing and the original small decode ring remain native. No string matching
or extra model execution discovers reuse here.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class NativeSWAReuseSpan:
    original_start: int
    original_end: int
    segments: tuple
    source_page_keys: tuple
    material_start: int
    material_end: int
    source_event_ref: str
    target_event_ref: str
    qualification_ref: str
    source_positions: object
    target_positions: object
    request_uid: str = ''
    native_request_id: str = ''

    def __post_init__(self):
        if (not 0 <= self.original_start < self.original_end
                or self.material_end-self.material_start != self.original_end-self.original_start
                or not self.source_page_keys or not self.source_event_ref
                or not self.target_event_ref or not self.qualification_ref
                or sum(s.get('row_count', -1) for s in self.segments) != self.original_end-self.original_start):
            raise ValueError('Exact ready-page span, row counts and event qualification required')


@dataclass(frozen=True)
class NativeSWAReusePlan:
    request_uid: str
    native_request_id: str
    layer: int
    spans: tuple
    qualification_ref: str
    allow_projection_skip: bool = False
    required_query_heads: tuple = ()
    reused_query_heads: tuple = ()

    def __post_init__(self):
        spans=sorted(self.spans,key=lambda x:x.original_start)
        if (not self.request_uid or not self.native_request_id or not self.qualification_ref
                or type(self.allow_projection_skip) is not bool
                or not spans or any(not isinstance(s,NativeSWAReuseSpan) for s in spans)
                or any(a.original_end>b.original_start for a,b in zip(spans,spans[1:]))):
            raise ValueError('Non-overlapping actual-request SWA spans required')


def _gather_fresh_cp(values, ids, group, cpu_group):
    import torch
    import torch.distributed as dist
    world=dist.get_world_size(group)
    if world==1:return values,ids,dict(world_size=1,padded_rows=0,actual_collective=False)
    sizes=[None]*world
    dist.all_gather_object(sizes,int(ids.numel()),group=cpu_group)
    maximum=max(sizes)
    if not maximum:
        return values[:0],ids[:0],dict(world_size=world,padded_rows=0,actual_collective=True)
    pv=values.new_zeros((maximum,*values.shape[1:]));pi=ids.new_full((maximum,),-1)
    pv[:values.shape[0]]=values;pi[:ids.numel()]=ids
    outputs=[torch.empty_like(pv) for _ in range(world)]
    indices=[torch.empty_like(pi) for _ in range(world)]
    dist.all_gather(outputs,pv,group=group);dist.all_gather(indices,pi,group=group)
    # Concatenation contains fresh misses only, never the whole SWA bank.
    return torch.cat([x[:n] for x,n in zip(outputs,sizes)],0),torch.cat([x[:n] for x,n in zip(indices,sizes)],0),dict(
        world_size=world,actual_collective=True,local_rows=values.shape[0],
        gathered_fresh_rows=sum(sizes),padded_rows=world*maximum-sum(sizes))


def prepare_or_native_swa(module, hidden_states, hidden_states_bf16,
                          shared_hidden_bf16, kv_cache, metadata, use_cp, runtime):
    """Return q_a, ordinary kv/wait or a miss-only segmented SWA state."""
    import torch
    plan=(runtime.swa_reuse_plan(module,metadata)
          if metadata.is_prompt and runtime is not None and module.use_swa
          and hasattr(runtime,'swa_reuse_plan') else None)
    if plan is not None and not isinstance(plan,NativeSWAReusePlan):
        raise ValueError('Selective projection needs a typed native ready-page plan')
    if plan is None or not plan.allow_projection_skip:
        q_a,kv=module._project_q_and_swa(hidden_states,shared_hidden_bf16)
        kv,wait=module._prepare_swa_kv(kv,kv_cache.swa_cache,metadata,use_cp)
        return q_a,kv,wait,None
    if plan.layer!=module.layer_idx:
        raise ValueError('Selective projection needs this actual layer ready-page plan')
    required=tuple(range(module.num_heads))
    if (tuple(sorted(plan.required_query_heads))!=required
            or not set(required).issubset(plan.reused_query_heads)):
        raise ValueError('Shared KV projection skips a row only when every required SWA Qhead reuses it')
    if not getattr(module,'_head_pic_split_swa_projection',False):
        raise ValueError('Native Q/SWA A weights must be split before model construction')
    original=(metadata.mirror_cp_index if use_cp else
              torch.arange(metadata.total_q,device=metadata.positions.device,dtype=torch.long))
    miss=original>=0
    for span in plan.spans:
        if span.original_end>metadata.total_q:
            raise ValueError('Reuse span lies outside the actual native varlen request')
        miss &= ~((original>=span.original_start)&(original<span.original_end))
    local_rows=torch.nonzero(miss,as_tuple=False).flatten()
    original_ids=original.index_select(0,local_rows).to(torch.long)
    q_a=module.q_a_kv_swa_proj(hidden_states)
    x=shared_hidden_bf16 if module.yoco_swa_share_hidden else hidden_states_bf16
    if x is None:raise ValueError('Native BF16 hidden input required for miss-only SWA projection')
    if local_rows.numel():
        raw=module._head_pic_swa_proj(x.index_select(0,local_rows))
        from deepinfer.model_executor.layers.tilelang_ops.fused_transform import (
            fused_norm_rope_hadamard_cast_store_kvcache,NormArgs,RopeArgs,CastArgs)
        kv=fused_norm_rope_hadamard_cast_store_kvcache(raw,
            norm_args=NormArgs(module.kv_swa_norm.weight,module.kv_swa_norm.variance_epsilon),
            rope_args=RopeArgs(metadata.positions.index_select(0,local_rows).contiguous(),
                module.rotary_emb.cos_sin_cache,module.qk_rope_head_dim,
                module.rotary_emb.is_neox_style,offset=module.qk_head_dim-module.qk_rope_head_dim),
            cast_args=CastArgs('e4m3',module.swa_cache_num_per_channels,
                round_sf=True,sf_format='ue8m0',cast_back=True)).unflatten(-1,(1,module.qk_head_dim))
    else:
        kv=q_a.new_empty((0,1,module.qk_head_dim))
    if use_cp:
        from deepinfer.model_executor.parallel_utils.parallel_state import PG
        kv,original_ids,gather_receipt=_gather_fresh_cp(kv,original_ids,
            PG.context_parallel_group(),PG.cpu_cp_group)
    else:gather_receipt=dict(world_size=1,actual_collective=False,padded_rows=0)
    reused=sum(s.original_end-s.original_start for s in plan.spans)
    if kv.shape[0]+reused!=metadata.total_q:
        raise ValueError('Reused pages and actual projected misses do not cover original native rows')
    state=dict(plan=plan,runtime=runtime,fresh_kv=kv,fresh_original_ids=original_ids,
        projected_local_rows=int(local_rows.numel()),
        skipped_local_rows=int((original>=0).sum().item())-int(local_rows.numel()),
        reused_original_rows=reused,CP_fresh_gather=gather_receipt)
    return q_a,None,None,state


def finish_selective_swa(module,state,metadata,kv_cache,cached,cached_event):
    """Complete all causal keys and write only actual native decode-ring slots."""
    import torch
    from deepinfer.model_executor.layers.tilelang_ops.store_kv_cache import store_kv_cache
    count=cached.shape[0];plan=state['plan'];fresh=state['fresh_kv'];ids=state['fresh_original_ids']
    mapping=torch.full((count+metadata.total_q,),-1,dtype=torch.long,device=fresh.device)
    mapping[:count]=torch.arange(count,device=fresh.device)
    segments=[]
    if count:segments.append(dict(kind='native',kv=cached,producer_event_ref=cached_event,
        position_variant='native-current-history',row_count=count))
    cursor=count
    for span in sorted(plan.spans,key=lambda x:x.original_start):
        segments.extend(span.segments)
        n=span.original_end-span.original_start
        mapping[count+span.original_start:count+span.original_end]=torch.arange(cursor,cursor+n,device=fresh.device)
        cursor+=n
    if fresh.shape[0]:
        segments.append(dict(kind='native',kv=fresh,
            producer_event_ref=plan.native_request_id+':actual-SWA-miss-projection',
            position_variant='native-current-request',row_count=fresh.shape[0]))
        mapping[count+ids]=torch.arange(cursor,cursor+len(ids),device=fresh.device)
    from .accel_backend import unremap_cp_swa_indices
    indices=unremap_cp_swa_indices(metadata.kv_swa_full_index,metadata,count)
    in_bounds=(indices>=0)&(indices<mapping.shape[0])
    safe=indices.clamp(min=0,max=max(0,mapping.shape[0]-1)).to(torch.long)
    mapped=torch.where(in_bounds,mapping[safe],torch.full_like(safe,-1)).to(indices.dtype)
    # Only the final native ring slots are stored by the original C++ producer;
    # old prompt rows carry -1 and do not need a dense current-SWA tensor.
    slot=metadata.slot_mapping_store_swa
    keep=slot.index_select(0,ids)>=0
    fresh_keep_ids=ids[keep]
    if fresh_keep_ids.numel():store_kv_cache(fresh[keep],kv_cache.swa_cache,slot.index_select(0,fresh_keep_ids))
    fresh_lookup=torch.full((metadata.total_q,),-1,dtype=torch.long,device=fresh.device)
    fresh_lookup[ids]=torch.arange(len(ids),device=fresh.device)
    needed=torch.nonzero((slot>=0)&(fresh_lookup<0),as_tuple=False).flatten()
    reused_ring=0
    if needed.numel():
        value,receipt=state['runtime'].materialize_swa_reused_rows(module,metadata,plan,needed)
        if (value.shape!=(len(needed),1,module.qk_head_dim)
                or receipt.get('actual_source_page_consumption') is not True
                or receipt.get('request_uid')!=plan.request_uid):
            raise ValueError('Decode ring needs actual target-positioned reused page rows')
        store_kv_cache(value,kv_cache.swa_cache,slot.index_select(0,needed))
        reused_ring=len(needed)
    return tuple(segments),mapped,dict(
        projection_skipped_local_rows=state['skipped_local_rows'],
        projection_executed_local_rows=state['projected_local_rows'],
        reused_original_rows=state['reused_original_rows'],
        full_current_SWA_dense_allocation=False,
        native_ring_fresh_rows=int(fresh_keep_ids.numel()),native_ring_reused_rows=reused_ring,
        native_pool_slots_replaced=0,CP_fresh_gather=state['CP_fresh_gather'],
        qualification_ref=plan.qualification_ref)
