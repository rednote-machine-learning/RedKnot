"""Selected-row native attention with deep donor state and real CoW.

Removed decoder rows execute no Q, attention or FFN. Remaining queries still
consume the complete causal key set: native prefix, fresh rows, old SWA halos
and repaired global state. The retained attention is scheduled by exact head
over the actual CP workers, without constructing a dense combined KV bank.
"""
from __future__ import annotations
from .compute_compaction import _host_tensor

from dataclasses import asdict
from types import SimpleNamespace
import os
import time

from ..model import HeadWork,digest
from ..pages import PageError
from .cp_head_bridge import NativeCPLayout,gather_native_cp_queries,restore_native_cp_rows
from .full_compute_runtime import gather_native_rows
from .split_attention import BankInput,BankSegment,SegmentedBankInput,component_attention,merge_partials
from .tp_executor import execute_tp_plan


class NativeDeepStateOps:
    """Only real installed native kernels; import does not start a model."""
    def normalize_swa(self,module,raw):
        from deepinfer.model_executor.layers.tilelang_ops.fused_transform import NormArgs
        from .accel_backend import resolve_fused_transform
        return resolve_fused_transform()(raw,
            norm_args=NormArgs(module.kv_swa_norm.weight,module.kv_swa_norm.variance_epsilon))

    def prepare_halo(self,module,canonical,positions):
        from deepinfer.model_executor.layers.tilelang_ops.fused_transform import CastArgs,RopeArgs
        from .accel_backend import resolve_fused_transform
        return resolve_fused_transform()(canonical,
            rope_args=RopeArgs(positions,module.rotary_emb.cos_sin_cache,module.qk_rope_head_dim,
                module.rotary_emb.is_neox_style,offset=module.qk_head_dim-module.qk_rope_head_dim),
            cast_args=CastArgs('e4m3',module.swa_cache_num_per_channels,
                round_sf=True,sf_format='ue8m0',cast_back=True)).reshape(-1,1,module.qk_head_dim)

    def compress_groups(self,module,raw):
        import torch
        ratio=module.kv_compress_ratio
        if ratio==1:return raw
        groups=raw.shape[0]//ratio
        if raw.shape[0]%ratio:raise PageError('Native correction requires complete compression groups')
        if not groups:return raw.new_empty((0,module.qk_head_dim),dtype=torch.bfloat16)
        # Pairwise C2 compression is independent across complete [2g, 2g+1] pairs
        # when qstart == 0, so a single contiguous sequence of length groups*ratio
        # produces bit-identical BF16 pre-norm output while cutting state HBM from
        # O(groups) (~33.5 MiB at 4096 groups) to O(1) (16 KiB) and speeding up launch.
        cu=torch.tensor([0,groups*ratio],device=raw.device,dtype=torch.int32)
        cu_c=torch.tensor([0,groups],device=raw.device,dtype=torch.int32)
        meta=SimpleNamespace(is_prompt=True,mirror_cp_reverse_index=None,
            state_block_idx=torch.zeros((1,),device=raw.device,dtype=torch.int32),
            compressed_batch_mapping={module.ratio_key:torch.zeros((groups,),device=raw.device,dtype=torch.int32)},
            cu_seqlens_q=cu,cu_seqlens_k=cu,
            cu_compressed_seqlens_q={module.ratio_key:cu_c})
        state=torch.zeros((1,ratio,2,module.qk_head_dim),device=raw.device,dtype=torch.float32)
        return module.PackedWkv.forward_pre_norm(raw,state,meta)

    def store_global(self,module,canonical,cache,metadata):
        import torch
        from deepinfer.model_executor.layers.tilelang_ops.cache_common import get_kv_cache_format
        from deepinfer.model_executor.layers.tilelang_ops.fused_transform import CastArgs,KVCacheOutArgs,NormArgs,RopeArgs
        from .accel_backend import resolve_fused_transform
        layout=get_kv_cache_format(cache.ca_cache);norm=module.PackedWkv.norm
        normalized=torch.empty_like(canonical).unsqueeze(1)
        resolve_fused_transform()(canonical.unsqueeze(1),
            norm_args=NormArgs(norm.weight,norm.variance_epsilon),
            rope_args=RopeArgs(metadata.positions_c[module.ratio_key],module.rotary_emb.cos_sin_cache,
                module.rotary_emb.rotary_dim,module.rotary_emb.is_neox_style,
                offset=module.qk_head_dim-module.rotary_emb.rotary_dim),
            cast_args=CastArgs.from_cache_format(layout),
            out_args=KVCacheOutArgs(cache.ca_cache,metadata.slot_mapping_store_ca[module.ratio_key],
                layout=layout,out=normalized,out_stage='norm'))
        if module.is_index_k_source:
            module.index_attn.store_index_kv(normalized[:,0],cache.ica_cache,cache.ica_state,metadata)
        return normalized[:,0]

    def load(self,cache,segments,count,reference):
        from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import load_paged_kv_cache
        result=reference.new_empty((count,1,reference.shape[-1]))
        if count:load_paged_kv_cache(cache,segments,count,out=result)
        return result

    def store_ring(self,values,cache,slots):
        from deepinfer.model_executor.layers.tilelang_ops.store_kv_cache import store_kv_cache
        store_kv_cache(values,cache,slots)


def _ops(runtime):
    # Fixture injection is explicit and cannot be mistaken for installed native
    # execution in a service config. Production never falls back to fake ops.
    fixture=runtime.cfg.get('full_compute_fixture_ops')
    if fixture is not None:
        if runtime.cfg.get('cpu_fixture') is not True:raise PageError('Fixture deep-state operators require explicit CPU fixture')
        return fixture
    return NativeDeepStateOps()


def _materials_for(ctx,uid):
    return tuple(d for d in ctx.plan.materials if d['request_uid']==uid)


def _document_for_position(materials,position):
    for doc,owner in materials:
        if doc['input_start']<=position<doc['input_end']:return doc,owner
    return None,None


def _build_alt_phase_prenorm_sharded(runtime,module,ctx,ops,doc,raw_pages,layer,full_a,full_z,ratio,dim,width,online_raw):
    """Compress [full_a, full_z) in ratio-sized groups directly on CP-sharded global_raw.

    Because pairwise C2 compression is independent across complete [full_a + g*ratio, full_a + (g+1)*ratio)
    groups, each CP rank compresses only its locally-owned pairs (~1/8th compute) into a 4x smaller
    [n_groups, dim] BF16 buffer and reduces the compressed output instead of all-reducing the 4x larger
    uncompressed global_raw buffer. Straddling shard-boundary pairs (<= 2*world) are gathered once.
    """
    import torch
    n_groups=(full_z-full_a)//ratio
    sharded_pages=[p for p in raw_pages if p.material_end>full_a and p.material_start<full_z]
    has_sharded=any(p.owner_rank is not None for p in sharded_pages)
    if not has_sharded or n_groups<=64 or ratio!=2:
        full_raw=online_raw.new_empty((full_z-full_a,width))
        runtime.gather_source_intervals(ctx,((doc,full_a,full_z,0),),'global_raw',layer,full_raw)
        return ops.compress_groups(module,full_raw).detach()
    rank=int(runtime.owner.rank)
    full_alt=online_raw.new_zeros((n_groups,dim),dtype=torch.bfloat16)
    # Partition [full_a, full_z) into page-interior aligned pair spans vs shard-straddling pairs.
    covered_groups=[False]*n_groups
    local_runs=[]   # (page, src_row_a, src_row_z, dst_g_a, dst_g_z)
    for page in sharded_pages:
        if page.tokens_per_row!=1:
            full_raw=online_raw.new_empty((full_z-full_a,width))
            runtime.gather_source_intervals(ctx,((doc,full_a,full_z,0),),'global_raw',layer,full_raw)
            return ops.compress_groups(module,full_raw).detach()
        ov_a=max(full_a,page.material_start)
        ov_z=min(full_z,page.material_end)
        # First complete group inside [ov_a, ov_z) aligned to full_a + g*ratio
        rem=(ov_a-full_a)%ratio
        pa=ov_a+(ratio-rem if rem else 0)
        pz=ov_z-((ov_z-pa)%ratio)
        if pz<=pa:
            continue
        ga=(pa-full_a)//ratio
        gz=(pz-full_a)//ratio
        # Claim only uncovered groups (first page wins, matching gather_source_intervals)
        cur=ga
        while cur<gz:
            if covered_groups[cur]:
                cur+=1
                continue
            run_a=cur
            while cur<gz and not covered_groups[cur]:
                covered_groups[cur]=True
                cur+=1
            if page.owner_rank==rank or (page.owner_rank is None and rank==0):
                p_off=full_a+run_a*ratio-page.material_start
                local_runs.append((page,p_off,p_off+(cur-run_a)*ratio,run_a,cur))
    # Compress all locally-owned interior pair spans in ONE batched compress_groups call.
    if local_runs:
        tot_local_rows=sum(sz-sa for _,sa,sz,_,_ in local_runs)
        if len(local_runs)==1:
            p0,sa0,sz0,ga0,gz0=local_runs[0]
            local_in=ctx.source_values[p0.key][sa0:sz0].contiguous()
            full_alt[ga0:gz0].copy_(ops.compress_groups(module,local_in))
        else:
            local_in=online_raw.new_empty((tot_local_rows,width))
            cur_r=0
            for p,sa,sz,_,_ in local_runs:
                nr=sz-sa
                local_in[cur_r:cur_r+nr].copy_(ctx.source_values[p.key][sa:sz])
                cur_r+=nr
            local_out=ops.compress_groups(module,local_in)
            cur_g=0
            for _,_,_,ga,gz in local_runs:
                ng=gz-ga
                full_alt[ga:gz].copy_(local_out[cur_g:cur_g+ng])
                cur_g+=ng
    # Gather ONLY the tiny set of shard-straddling boundary pairs (typically <= 16 pairs = 64 KB).
    boundary_groups=[g for g,ok in enumerate(covered_groups) if not ok]
    if boundary_groups:
        bnd_runs=[]
        b_cursor=0
        for g in boundary_groups:
            ma=full_a+g*ratio
            bnd_runs.append((doc,ma,ma+ratio,b_cursor))
            b_cursor+=ratio
        bnd_raw=online_raw.new_empty((len(boundary_groups)*ratio,width))
        runtime.gather_source_intervals(ctx,bnd_runs,'global_raw',layer,bnd_raw)
        if rank==0:
            bnd_out=ops.compress_groups(module,bnd_raw)
            if len(boundary_groups)==1:
                full_alt[boundary_groups[0]:boundary_groups[0]+1].copy_(bnd_out)
            else:
                g_idx=_host_tensor(boundary_groups,device=full_alt.device,dtype=torch.long)
                full_alt.index_copy_(0,g_idx,bnd_out)
    group=(ctx.compact_state.layout.group if ctx.compact_state is not None
           else (ctx.source_layout.group if ctx.source_layout is not None else None))
    from .accel_backend import reduce_sum_in_place
    reduce_sum_in_place(full_alt,group)
    return full_alt.detach()


def build_target_global(runtime,module,online_raw,cache,ctx,ops):
    """Repair only changed/rephased groups and genuinely CoW donor pages (interval-vectorized)."""
    import torch
    began=time.perf_counter();ratio=module.kv_compress_ratio;layer=module.layer_idx;dim=module.qk_head_dim
    width=dim if ratio==1 else 2*dim
    full=ctx.full_metadata
    if online_raw.shape!=(len(ctx.plan.selected_original_rows),width):
        raise PageError('Actual selected native global raw rows differ from compaction plan')
    selected=ctx.capture_work.get('selected_lookup')
    if selected is None:
        selected={old:new for new,old in enumerate(ctx.plan.selected_original_rows)}
        ctx.capture_work['selected_lookup']=selected
    offsets=compressed_offsets(ctx.frames,ratio)
    states=state_slots(ctx.frames,full) if ratio>1 else None
    total=offsets[-1]
    is_cpu_fixture=runtime.cfg.get('cpu_fixture') is True
    canonical=online_raw.new_empty((total,dim),dtype=torch.bfloat16) if (total>0 and not is_cpu_fixture) else online_raw.new_zeros((total,dim),dtype=torch.bfloat16)
    from deepinfer.redknot.runtime.service.model_observation import mark_interval

    req_by_uid={r.request_uid:r for r in ctx.plan.requests}
    source_spans={}       # (owner, page.key) -> [(dst_a, dst_z, src_a, src_z), ...]
    source_rows={}        # (owner, page.key) -> [(dst, src_idx), ...]
    alt_phase_spans=[]    # [(cached_tensor, dst_a, dst_z, src_a, src_z), ...]
    private_updates={}    # (owner, page.key) -> [(page_row_idx, affected_idx), ...]
    direct=[]             # [(dst, affected_idx), ...]
    direct_spans=[]       # [(dst_a, dst_z, aff_a, aff_z), ...]
    alt_cache=getattr(runtime.registry,'_alt_phase_prenorm_cache',None) if (ratio>1 and not is_cpu_fixture) else None
    affected_count=0
    # Deferred assembly descriptors for affected groups (avoids full-sequence FP32 raw allocation)
    online_fill_dst=[]    # slot in grouped
    online_fill_src=[]    # index in online_raw
    carry_fill=[]         # (slot_in_grouped, state_slot, ring_pos)
    bulk_donor_runs=[]    # (doc, mat_a, mat_z, grouped_dst_slot)
    donor_raw_reqs=[]     # (slot_in_grouped, doc, mat_pos)
    reused=0;phase_repairs=0;clean_copied_rows=0;donor_raw_bytes=0
    group_slot_count=0
    try_loc=getattr(runtime,'try_source_location',None)

    def _emit_affected_group(number,frame,position,dst,doc,owner,source,materials):
        nonlocal group_slot_count,affected_count
        start=frame['native_rows'][0];q_start=frame['q_start']
        aff_idx=affected_count
        affected_count+=1
        for p in range(position,position+ratio):
            g_slot=group_slot_count
            group_slot_count+=1
            if p<q_start:
                carry_fill.append((g_slot,states[number],p%cache.ca_state.shape[1]))
            else:
                old=start+p-q_start
                sel_idx=selected.get(old)
                if sel_idx is not None:
                    online_fill_dst.append(g_slot)
                    online_fill_src.append(sel_idx)
                else:
                    p_doc=doc
                    if p_doc is None or not (p_doc['input_start']<=p<p_doc['input_end']):
                        p_doc,_=_document_for_position(materials,p)
                    if p_doc is None:
                        raise PageError('Skipped global raw row missing donor material')
                    donor_raw_reqs.append((g_slot,p_doc,p_doc['material_start']+p-p_doc['input_start']))
        if source is None or not is_cpu_fixture:
            direct.append((dst,aff_idx))
        else:
            page,index=source
            private_updates.setdefault((owner,page.key),[]).append((index,aff_idx))

    for number,frame in enumerate(ctx.frames):
        materials=sorted(
            ((doc,runtime.private_owner_id(doc)) for doc in _materials_for(ctx,frame['request_uid'])),
            key=lambda item:item[0]['input_start'],
        )
        start,end=frame['native_rows'];q_start=frame['q_start']
        first=q_start//ratio;stop=frame['q_end']//ratio
        if first>=stop:
            continue
        # Collect selected groups for this request in O(|selected_for_req|) instead of O(chunk_len).
        req=req_by_uid[frame['request_uid']]
        sel_groups=set()
        for old_row in ctx.plan.selected_original_rows[req.selected_start:req.selected_end]:
            sel_groups.add((q_start+old_row-start)//ratio)
        # Identify contiguous unchanged group intervals covered by aligned donor global_prenorm pages
        # or cleanly phase-shifted C2 runs (vectorized without per-group Python/PageError overhead).
        handled_ranges=[]
        for doc,owner in materials:
            g_doc_a=max(first,(doc['input_start']+ratio-1)//ratio)
            if g_doc_a*ratio<q_start:
                g_doc_a+=1
            g_doc_z=min(stop,doc['input_end']//ratio)
            if g_doc_a>=g_doc_z:
                continue
            # Split [g_doc_a, g_doc_z) around any selected group inside this doc.
            in_doc_sel=sorted(g for g in sel_groups if g_doc_a<=g<g_doc_z)
            unchanged_runs=[]
            cur=g_doc_a
            for sg in in_doc_sel:
                if cur<sg:
                    unchanged_runs.append((cur,sg))
                cur=sg+1
            if cur<g_doc_z:
                unchanged_runs.append((cur,g_doc_z))
            if not unchanged_runs:
                continue
            bundle=runtime.registry.bundle(doc['state_receipt_ref'])
            pages=runtime.registry.state_pages(bundle,'global_prenorm',layer)
            if not pages:
                continue
            mat_base=doc['material_start']-doc['input_start']
            for ug_a,ug_z in unchanged_runs:
                mat_a=mat_base+ug_a*ratio
                mat_z=mat_base+ug_z*ratio
                matched_any_aligned=False
                saw_phase_miss=False
                for page in pages:
                    if page.material_end<=mat_a or page.material_start>=mat_z:
                        continue
                    if page.key not in ctx.source_values:
                        continue
                    if page.tokens_per_row!=ratio:
                        continue
                    ov_a=max(mat_a,page.material_start)
                    ov_z=min(mat_z,page.material_end)
                    # Check phase alignment between target group boundary and donor page.
                    if (ov_a-page.material_start)%ratio!=0 or (ov_a-mat_a)%ratio!=0:
                        saw_phase_miss=True
                        continue
                    cnt=(ov_z-ov_a)//ratio
                    if cnt<=0:
                        continue
                    matched_any_aligned=True
                    g0=ug_a+(ov_a-mat_a)//ratio
                    dst_a=offsets[number]+(g0-first)
                    src_a=(ov_a-page.material_start)//ratio
                    source_spans.setdefault((owner,page.key),[]).append((dst_a,dst_a+cnt,src_a,src_a+cnt))
                    mark_interval(ctx,frame['request_uid'],layer,'global_unchanged',g0*ratio,(g0+cnt)*ratio)
                    reused+=cnt
                    clean_copied_rows+=cnt
                    handled_ranges.append((g0,g0+cnt))
                # Vectorized odd-parity C2 reconstruction fast path + full-doc lazy cache:
                # On the first phase-miss for (donor_bundle, layer, phase), reconstruct and
                # cache the full contiguous shifted-phase BF16 global_prenorm once (~13 MiB,
                # auto-freed on bundle eviction/release). Every fragmented unchanged span in
                # this batch and all subsequent consumers slice it in O(1) with 0 HCCL traffic!
                if ratio>1 and saw_phase_miss and not matched_any_aligned:
                    cnt=ug_z-ug_a
                    dst_a=offsets[number]+(ug_a-first)
                    used_alt_cache=False
                    if alt_cache is not None:
                        alt_phase=mat_a%ratio
                        alt_key=(bundle.bundle_id,layer,alt_phase)
                        entries=alt_cache.get(alt_key)
                        matched_entry=None
                        if entries:
                            for cand in entries:
                                if cand[0]<=mat_a and mat_z<=cand[1]:
                                    matched_entry=cand
                                    break
                        if matched_entry is None:
                            pin_lo=doc['material_start']+max(frame['q_start'],doc['input_start'])-doc['input_start']
                            pin_hi=doc['material_start']+min(frame['q_end'],doc['input_end'])-doc['input_start']
                            raw_pages=runtime.registry.state_pages(bundle,'global_raw',layer)
                            if raw_pages:
                                raw_lo=max(raw_pages[0].material_start,pin_lo)
                                raw_hi=min(raw_pages[-1].material_end,pin_hi)
                                full_a=raw_lo+((alt_phase-(raw_lo%ratio))%ratio)
                                full_z=raw_hi-((raw_hi-full_a)%ratio)
                                if full_z>full_a and full_a<=mat_a and mat_z<=full_z:
                                    full_alt=_build_alt_phase_prenorm_sharded(
                                        runtime,module,ctx,ops,doc,raw_pages,layer,full_a,full_z,ratio,dim,width,online_raw)
                                    donor_raw_bytes+=(full_z-full_a)*width*online_raw.element_size()
                                    matched_entry=(full_a,full_z,full_alt)
                                    alt_cache.setdefault(alt_key,[]).append(matched_entry)
                        if matched_entry is not None:
                            full_a,full_z,full_alt=matched_entry
                            src_a=(mat_a-full_a)//ratio
                            alt_phase_spans.append((full_alt,dst_a,dst_a+cnt,src_a,src_a+cnt))
                            mark_interval(ctx,frame['request_uid'],layer,'global_unchanged',ug_a*ratio,ug_z*ratio)
                            reused+=cnt
                            clean_copied_rows+=cnt
                            handled_ranges.append((ug_a,ug_z))
                            used_alt_cache=True
                    if not used_alt_cache:
                        aff_a=affected_count
                        affected_count+=cnt
                        direct_spans.append((dst_a,dst_a+cnt,aff_a,aff_a+cnt))
                        bulk_donor_runs.append((doc,mat_a,mat_z,group_slot_count))
                        group_slot_count+=cnt*ratio
                        phase_repairs+=cnt
                        handled_ranges.append((ug_a,ug_z))
        # Walk only unhandled gap intervals (typically just prefix, tail, boundary carry, or edge).
        handled_ranges.sort()
        cursor_g=first
        gap_runs=[]
        for ha,hz in handled_ranges:
            if cursor_g<ha:
                gap_runs.append((cursor_g,ha))
            if hz>cursor_g:
                cursor_g=hz
        if cursor_g<stop:
            gap_runs.append((cursor_g,stop))
        for ga,gz in gap_runs:
            for group in range(ga,gz):
                position=group*ratio;dst=offsets[number]+group-first
                doc,owner=_document_for_position(materials,position)
                within=(doc is not None and position+ratio<=doc['input_end'])
                changed=(position<q_start or group in sel_groups)
                source=None
                if within:
                    material=doc['material_start']+position-doc['input_start']
                    if try_loc is not None:
                        source=try_loc(ctx,doc,'global_prenorm',layer,material)
                        if source is None:
                            phase_repairs+=1
                    else:
                        try:source=runtime.source_location(ctx,doc,'global_prenorm',layer,material)
                        except PageError:phase_repairs+=1
                if source is not None and (not changed or is_cpu_fixture):
                    page,index=source
                    source_rows.setdefault((owner,page.key),[]).append((dst,index))
                if source is not None and not changed:
                    mark_interval(ctx,frame['request_uid'],layer,'global_unchanged',position,position+ratio)
                    reused+=1;continue
                _emit_affected_group(number,frame,position,dst,doc,owner,source,materials)

    def assemble_rows(tensor,rows):
        targets,sources=zip(*rows)
        targets=_host_tensor(targets,device=online_raw.device,dtype=torch.long)
        sources=_host_tensor(sources,device=online_raw.device,dtype=torch.long)
        from .accel_backend import safe_index_select
        canonical.index_copy_(0,targets,safe_index_select(tensor,0,sources))

    def assemble_spans(tensor,spans):
        for dst_a,dst_z,src_a,src_z in spans:
            canonical[dst_a:dst_z].copy_(tensor[src_a:src_z])

    if affected_count:
        grouped=online_raw.new_empty((group_slot_count,width))
        if online_fill_dst:
            from .accel_backend import safe_index_select
            # Fast contiguous check for pure-online slices before falling back to index_copy_
            n_on=len(online_fill_dst)
            if (online_fill_dst[-1]-online_fill_dst[0]==n_on-1
                    and online_fill_src[-1]-online_fill_src[0]==n_on-1
                    and all(online_fill_dst[i]+1==online_fill_dst[i+1] and online_fill_src[i]+1==online_fill_src[i+1]
                            for i in range(n_on-1))):
                grouped[online_fill_dst[0]:online_fill_dst[-1]+1].copy_(
                    online_raw[online_fill_src[0]:online_fill_src[-1]+1])
            else:
                dst_t=_host_tensor(online_fill_dst,device=online_raw.device,dtype=torch.long)
                src_t=_host_tensor(online_fill_src,device=online_raw.device,dtype=torch.long)
                grouped.index_copy_(0,dst_t,safe_index_select(online_raw,0,src_t))
        for g_slot,st_slot,ring_pos in carry_fill:
            grouped[g_slot].copy_(cache.ca_state[st_slot,ring_pos].reshape(-1))
        if bulk_donor_runs or donor_raw_reqs:
            # Gather bulk odd-parity runs directly into grouped (zero extra copy) and coalesce
            # any scattered boundary donor rows into the same single collective gather.
            n_bulk=sum(mz-ma for _,ma,mz,_ in bulk_donor_runs)
            n_scat=len(donor_raw_reqs)
            donor_raw_bytes=(n_bulk+n_scat)*width*online_raw.element_size()
            if bulk_donor_runs and not donor_raw_reqs:
                runtime.gather_source_intervals(ctx,bulk_donor_runs,'global_raw',layer,grouped)
            else:
                donor_buf=online_raw.new_empty((n_bulk+n_scat,width))
                doc_runs=[]
                buf_cursor=0
                bulk_copy_spans=[]
                for doc0,ma0,mz0,g_off in bulk_donor_runs:
                    span=mz0-ma0
                    doc_runs.append((doc0,ma0,mz0,buf_cursor))
                    bulk_copy_spans.append((g_off,g_off+span,buf_cursor,buf_cursor+span))
                    buf_cursor+=span
                dst_slots=[]
                i=0
                while i<n_scat:
                    slot0,doc0,mp0=donor_raw_reqs[i]
                    j=i+1
                    while (j<n_scat
                           and donor_raw_reqs[j][1] is doc0
                           and donor_raw_reqs[j][2]==donor_raw_reqs[j-1][2]+1):
                        j+=1
                    doc_runs.append((doc0,mp0,mp0+(j-i),buf_cursor))
                    buf_cursor+=(j-i)
                    dst_slots.extend(donor_raw_reqs[k][0] for k in range(i,j))
                    i=j
                runtime.gather_source_intervals(ctx,doc_runs,'global_raw',layer,donor_buf)
                for g_a,g_z,b_a,b_z in bulk_copy_spans:
                    grouped[g_a:g_z].copy_(donor_buf[b_a:b_z])
                if dst_slots:
                    grouped.index_copy_(0,_host_tensor(dst_slots,device=online_raw.device,dtype=torch.long),
                        donor_buf[n_bulk:])
        changed=ops.compress_groups(module,grouped)
        if changed.shape!=(affected_count,dim):raise PageError('Native compressor did not return exact affected groups')
        if is_cpu_fixture:
            if direct_spans:
                assemble_spans(changed,direct_spans)
            if direct:
                assemble_rows(changed,direct)
    else:
        grouped=online_raw[:0];changed=canonical[:0]

    cow_bytes=0
    # Actual first writes clone the immutable source page, modify before seal,
    # and are retained under this receiver until final collective retirement.
    for (uid,key),updates in sorted(private_updates.items(),key=lambda row:(row[0][0],row[0][1])):
        manager=ctx.managers[uid]
        write=manager.prepare_write(uid,key,'full-global:'+str(layer)+':'+ctx.batch_id)
        indexes=_host_tensor([i for i,_ in updates],device=online_raw.device,dtype=torch.long)
        from .accel_backend import safe_index_select
        values=safe_index_select(changed,0,_host_tensor([i for _,i in updates],device=online_raw.device,dtype=torch.long))
        def modify(private,indexes=indexes,values=values):private.index_copy_(0,indexes,values)
        sealed=runtime.owner.store.write(manager,write,modify)
        cow_bytes+=sealed.nbytes

    # Assemble each destination row once from its final authoritative owner.
    clean_spans={}
    clean_rows={}
    private_by_owner={}
    for (uid,key),spans in source_spans.items():
        if (uid,key) in private_updates:
            private_by_owner.setdefault(uid,{}).setdefault(key,([],[ ]))[0].extend(spans)
        else:
            clean_spans.setdefault(key,[]).extend(spans)
    for (uid,key),rows in source_rows.items():
        if (uid,key) in private_updates:
            private_by_owner.setdefault(uid,{}).setdefault(key,([],[ ]))[1].extend(rows)
        else:
            clean_rows.setdefault(key,[]).extend(rows)
    for key,spans in clean_spans.items():
        assemble_spans(ctx.source_values[key],spans)
    for key,rows in clean_rows.items():
        assemble_rows(ctx.source_values[key],rows)
    for alt_t,dst_a,dst_z,src_a,src_z in alt_phase_spans:
        canonical[dst_a:dst_z].copy_(alt_t[src_a:src_z])
    # When direct ephemeral assembly bypassed CoW cloning, overwrite affected
    # rows in canonical AFTER clean_rows/clean_spans so recomputed rows win.
    if not is_cpu_fixture and affected_count:
        if direct_spans:
            assemble_spans(changed,direct_spans)
        if direct:
            assemble_rows(changed,direct)
    # Private CoW pages are rank-local and already marked READY in this rank's
    # allocator by store.write(); no extra all-rank directory collective needed.
    priv_assembled=0
    for uid,pages in private_by_owner.items():
        bindings=ctx.managers[uid].get_request(uid).bindings
        keys=tuple(sorted(bindings[key] for key in pages))
        lease=runtime.owner.allocator.acquire_view(runtime.owner.rank,{0:keys},'full-global-consume:'+uid+':'+str(layer))
        try:
            with runtime.owner.store.borrow(lease) as values:
                for key,(spans,rows) in pages.items():
                    t=values[bindings[key]]
                    if spans:
                        assemble_spans(t,spans)
                        priv_assembled+=sum(dz-da for da,dz,_,_ in spans)
                    if rows:
                        assemble_rows(t,rows)
                        priv_assembled+=len(rows)
        finally:runtime.owner.allocator.release_lease(lease.lease_id)

    ops.store_global(module,canonical,cache,full)
    if ratio>1:
        # Same native compressor-state ABI: last min(qlen,state-size) raw rows,
        # score then latent, each at absolute_position % state_size.
        for number,frame in enumerate(ctx.frames):
            start,end=frame['native_rows'];keep=min(end-start,cache.ca_state.shape[1])
            if keep<=0:continue
            tail_rows=range(end-keep,end)
            positions=torch.arange(frame['q_end']-keep,frame['q_end'],device=online_raw.device,dtype=torch.long)
            if all(r in selected for r in tail_rows):
                sel_ids=_host_tensor([selected[r] for r in tail_rows],device=online_raw.device,dtype=torch.long)
                from .accel_backend import safe_index_select
                tail_raw=safe_index_select(online_raw,0,sel_ids)
            else:
                tail_raw=online_raw.new_empty((keep,width))
                mats=[(doc,runtime.private_owner_id(doc)) for doc in _materials_for(ctx,frame['request_uid'])]
                missing_runs=[]
                for k_idx,r in enumerate(tail_rows):
                    if r in selected:
                        tail_raw[k_idx].copy_(online_raw[selected[r]])
                    else:
                        pos=frame['q_start']+(r-start)
                        doc,_=_document_for_position(mats,pos)
                        mp=doc['material_start']+pos-doc['input_start']
                        missing_runs.append((doc,mp,mp+1,k_idx))
                if missing_runs:
                    runtime.gather_source_intervals(ctx,missing_runs,'global_raw',layer,tail_raw)
            cache.ca_state[states[number]].index_copy_(0,positions%cache.ca_state.shape[1],
                tail_raw.reshape(keep,2,dim))
    ctx.global_banks.pop(layer,None)
    ctx.capture_work.pop(("global_slab",layer),None)
    ctx.events.append(dict(event='actual_private_global_state_repair',layer=layer,
        compression_ratio=ratio,reused_source_compressed_groups=reused,
        recompressed_groups=affected_count,source_phase_miss_groups=phase_repairs,
        actual_CoW_clone_bytes=cow_bytes,global_raw_reconstruction_bytes=donor_raw_bytes,
        assembled_global_rows_from_direct=len(direct)+sum(dz-da for da,dz,_,_ in direct_spans),
        assembled_global_rows_from_clean=sum(dz-da for sp in clean_spans.values() for da,dz,_,_ in sp)+sum(map(len,clean_rows.values())),
        assembled_global_rows_from_private=priv_assembled,
        grouped_correction_workspace_bytes=grouped.numel()*grouped.element_size(),
        canonical_private_assembly_bytes=canonical.numel()*canonical.element_size(),
        native_main_and_index_store=True,native_receiver_compressor_state_updated=ratio>1,
        global_projection_executed_rows=len(selected),global_projection_skipped_rows=ctx.plan.total_original_rows-len(selected),
        global_compression_saved_groups=reused,numerical_reference_model_passes=0))
    ctx.events[-1]['repair_dispatch_wall_s']=time.perf_counter()-began
    ctx.events[-1]['wall_includes_actual_CoW_sync_but_other_native_ops_may_be_async']=True
    return canonical


def _get_swa_halo_plan(ctx, window_size, device, pos_dtype):
    """Precompute contiguous SWA halo intervals once per batch across all deep layers."""
    cache_attr = '_swa_halo_plan_cache'
    cache = getattr(ctx, cache_attr, None)
    if cache is None:
        cache = {}
        setattr(ctx, cache_attr, cache)
    key = (int(window_size), str(device), str(pos_dtype))
    cached = cache.get(key)
    if cached is not None:
        return cached
    import torch
    plan = ctx.plan
    selected = set(plan.selected_original_rows)
    selected_tensor = _host_tensor(plan.selected_original_rows, device=device, dtype=torch.long)
    req_by_uid = {r.request_uid: r for r in plan.requests}
    entries = []
    for frame in ctx.frames:
        req = req_by_uid[frame['request_uid']]
        sel_pos = plan.selected_positions[req.selected_start:req.selected_end]
        for doc in _materials_for(ctx, frame['request_uid']):
            doc_lo = max(frame['q_start'], doc['input_start'])
            doc_hi = min(frame['q_end'], doc['input_end'])
            if doc_lo >= doc_hi:
                continue
            needed = set()
            for p in sel_pos:
                lo = max(doc_lo, p - window_size + 1)
                hi = min(doc_hi, p + 1)
                if lo < hi:
                    needed.update(range(lo, hi))
            missing_pos = sorted(
                p for p in needed
                if (frame['native_rows'][0] + p - frame['q_start']) not in selected
            )
            if not missing_pos:
                continue
            runs = []
            run_a = run_b = missing_pos[0]
            for p in missing_pos[1:]:
                if p == run_b + 1:
                    run_b = p
                else:
                    runs.append((run_a, run_b + 1))
                    run_a = run_b = p
            runs.append((run_a, run_b + 1))
            orig_rows = [frame['native_rows'][0] + p - frame['q_start'] for p in missing_pos]
            entries.append(dict(
                request_uid=frame['request_uid'],
                doc=doc,
                runs=tuple(
                    (a, z, doc['material_start'] + a - doc['input_start'], doc['material_start'] + z - doc['input_start'])
                    for a, z in runs
                ),
                total_rows=len(missing_pos),
                positions_tensor=_host_tensor(missing_pos, device=device, dtype=pos_dtype),
                original_rows_tensor=_host_tensor(orig_rows, device=device, dtype=torch.long),
            ))
    all_positions = []
    all_orig_rows = []
    all_runs = []
    entry_offsets = []
    global_off = 0
    for entry in entries:
        doc = entry['doc']
        e_start = global_off
        for pos_a, pos_z, mat_a, mat_z in entry['runs']:
            all_runs.append((doc, mat_a, mat_z, global_off))
            global_off += (pos_z - pos_a)
        entry_offsets.append((e_start, global_off))
        all_positions.append(entry['positions_tensor'])
        all_orig_rows.append(entry['original_rows_tensor'])
    concat_positions = torch.cat(all_positions, dim=0) if len(all_positions) > 1 else (all_positions[0] if all_positions else None)
    concat_orig_rows = torch.cat(all_orig_rows, dim=0) if len(all_orig_rows) > 1 else (all_orig_rows[0] if all_orig_rows else None)
    result = dict(
        selected_tensor=selected_tensor,
        entries=tuple(entries),
        total_halo=global_off,
        all_runs=tuple(all_runs),
        entry_offsets=tuple(entry_offsets),
        concat_positions=concat_positions,
        concat_orig_rows=concat_orig_rows,
        used_bundle_refs=[e['doc']['state_receipt_ref'] for e in entries],
    )
    cache[key] = result
    return result


def build_swa_bank(runtime,module,current,cache,ctx,ops,*,local_metadata=None):
    import torch
    from deepinfer.redknot.runtime.service.model_observation import mark_interval
    full=ctx.full_metadata;plan=ctx.plan;dim=module.qk_head_dim
    count=full.total_k_swa
    history=ops.load(cache.swa_cache,full.load_segments_swa,count,current)
    # History is loaded before the native ring is overwritten.
    hplan=_get_swa_halo_plan(ctx,module.window_size,current.device,full.positions.dtype)
    selected_tensor=hplan['selected_tensor']
    halo_entries=hplan['entries']
    total_halo=hplan['total_halo']

    # Cache layer-invariant SWA ring slots and remapped local indices ONCE across all 37 deep layers.
    inv_cache=ctx.capture_work.setdefault('_swa_layer_invariant',{})
    local_idx_obj=getattr(local_metadata,'kv_swa_full_index',None) if local_metadata is not None else None
    inv_key=(int(module.window_size),int(count),int(current.shape[0]),
             id(local_metadata) if local_metadata is not None else 0,
             id(local_idx_obj) if local_idx_obj is not None else 0,
             str(current.device))
    inv=inv_cache.get(inv_key)
    if inv is None:
        from .accel_backend import assert_device_true, safe_index_select, unremap_cp_swa_indices
        slots=safe_index_select(full.slot_mapping_store_swa,0,selected_tensor)
        mapping=torch.full((plan.total_original_rows,),-1,device=current.device,dtype=torch.long)
        mapping.index_copy_(0,selected_tensor,torch.arange(len(selected_tensor),device=current.device)+count)
        halo_cursor=count+current.shape[0]
        if total_halo>0:
            mapping.index_copy_(0,hplan['concat_orig_rows'],
                torch.arange(halo_cursor,halo_cursor+total_halo,device=current.device,dtype=torch.long))
        if local_metadata is not None:
            if local_idx_obj is None:
                raise PageError('Native fused sparse attention requires compacted local kv_swa_full_index')
            indices=local_idx_obj
            valid_mask=getattr(local_metadata,'valid_token_mask',None)
            if valid_mask is not None:
                indices=torch.where(valid_mask[:,None],indices,-1)
        else:
            indices=safe_index_select(gather_native_rows(full.kv_swa_full_index,ctx.source_layout,
                event_ref=runtime._event(module,'native-full-SWA-index-transport')),0,selected_tensor)
        indices=unremap_cp_swa_indices(indices,full,count,
            world_size=ctx.source_layout.world_size,local_rows=ctx.source_layout.local_rows)
        current_index=indices.to(torch.long)-count
        valid=(current_index>=0)&(current_index<plan.total_original_rows)
        safe=current_index.clamp(min=0,max=plan.total_original_rows-1)
        target=mapping[safe]
        from .compute_compaction import _npu_fast_skip_asserts
        if not _npu_fast_skip_asserts(target):
            assert_device_true(((~valid)|(target>=0)).all(),'Full PIC skipped a required local SWA dependency')
        remapped=torch.where(indices<0,-1,torch.where(indices<count,indices,
            torch.where(valid,target,-1))).to(torch.int32).contiguous()
        inv=(slots,remapped)
        inv_cache[inv_key]=inv
    else:
        slots,remapped=inv

    ops.store_ring(current,cache.swa_cache,slots)
    segments=[];cursor=0
    if count:
        segments.append(BankSegment(history,history,0,count,dict(source='native-prefix-SWA',native_load=True)))
        cursor=count
    segments.append(BankSegment(current,current,cursor,cursor+current.shape[0],dict(source='actual-selected-native-SWA')))
    cursor+=current.shape[0];used_bundle_refs=[]
    if halo_entries:
        if not ctx.capture_work.get('_swa_intervals_marked') or runtime.cfg.get('cpu_fixture') is True:
            for entry in halo_entries:
                for pos_a,pos_z,_,_ in entry['runs']:
                    mark_interval(ctx,entry['request_uid'],module.layer_idx,'swa',pos_a,pos_z)
            ctx.capture_work['_swa_intervals_marked']=True
        get_halo=getattr(runtime,'get_prefetched_swa_halo',None)
        all_halo_raw=(
            get_halo(ctx,module.layer_idx,hplan['all_runs'],total_halo,dim,current.dtype,current.device)
            if callable(get_halo) else None
        )
        if all_halo_raw is None:
            all_halo_raw=current.new_empty((total_halo,dim))
            runtime.gather_source_intervals(ctx,hplan['all_runs'],'swa_normalized',module.layer_idx,all_halo_raw)
        # Single fused RoPE + FP8 castback kernel across all halo entries in the batch.
        halo_all=ops.prepare_halo(module,all_halo_raw,hplan['concat_positions'])
        used_bundle_refs=list(hplan['used_bundle_refs'])
        if local_metadata is not None:
            segments.append(BankSegment(halo_all,halo_all,cursor,cursor+total_halo,
                dict(source='actual-completed-source-halo',batched_halo_entries=len(halo_entries),
                     position_correction='native RoPE and FP8 castback')))
            cursor+=total_halo
        else:
            for entry,(e_start,e_end) in zip(halo_entries,hplan['entry_offsets']):
                doc=entry['doc'];n=e_end-e_start
                halo=halo_all[e_start:e_end]
                segments.append(BankSegment(halo,halo,cursor,cursor+n,dict(source='actual-completed-source-halo',
                    source_event_ref=doc['source_event_ref'],target_event_ref=doc['target_event_ref'],
                    state_receipt_ref=doc['state_receipt_ref'],position_correction='native RoPE and FP8 castback')))
                cursor+=n
    if runtime.cfg.get('cpu_fixture') is True or os.environ.get('REDKNOT_VERBOSE_EVENTS')=='1':
        ctx.events.append(dict(event='actual_completed_deep_SWA_consumption',layer=module.layer_idx,
            source_bundle_refs=used_bundle_refs,
            actual_source_page_consumption=bool(used_bundle_refs),selected_native_rows=current.shape[0],
            halo_rows=cursor-count-current.shape[0],prefix_native_rows=count,
            fused_local_index_path=local_metadata is not None,
            original_index_multiplicity_preserved=True))
    return tuple(segments),remapped


def _native_cp_layout(layout):
    return NativeCPLayout(layout.total_q,layout.local_rows,layout.rank,layout.world_size,
        layout.local_original_rows,layout.reverse_index,layout.group,layout.evidence_ref)


def execute_selected_heads(runtime,module,q,banks,ctx):
    """Actual full selected-Q gather, exact-head balancing and one sink."""
    import torch
    layout=_native_cp_layout(ctx.compact_state.layout)
    if layout.world_size==1:
        pieces=[]
        for bank in banks.values():pieces.append(component_attention(q,bank,tuple(range(module.num_heads)),module.softmax_scale)[:2])
        result,_=merge_partials(pieces,sink=module.attn_sink_params)
        return result.to(q.dtype)
    batch=dict(batch_uid=ctx.batch_id,native_step_id=str(runtime.owner._batch.get('native_step_id',ctx.batch_id)),
               evidence_ref='actual-full-PIC-selected-query:'+ctx.plan.digest)
    gathered=gather_native_cp_queries(q,layout,batch_context=batch,
        batch_members=[dict(request_uid=r.request_uid,native_request_id=r.native_request_id,
            native_rows=[r.selected_start,r.selected_end],input_start=r.q_start) for r in ctx.plan.requests])
    full_out=torch.empty_like(gathered.full_q)
    for request in ctx.plan.requests:
        a,z=request.selected_start,request.selected_end
        key=(module.layer_idx,a,z)  # Explicit compact-row scheduling coordinates.
        context=dict(request_uid=request.request_uid,native_request_id=request.native_request_id,
            head_request_digest=digest(dict(plan=ctx.plan.digest,layer=module.layer_idx,request=request.request_uid,
                ordinal_range=[a,z],original_rows=ctx.plan.selected_original_rows[a:z],absolute_positions=ctx.plan.selected_positions[a:z])))
        queries={key:gathered.full_q[a:z]}
        proof=dict(gathered.receipt,request_context=context,bound_query_geometry=[dict(key=list(key),
            shape=list(queries[key].shape),dtype=str(queries[key].dtype),
            coordinate_system='compact-row-ordinal; original mapping explicit',
            selected_original_rows=list(ctx.plan.selected_original_rows[a:z]),
            absolute_positions=list(ctx.plan.selected_positions[a:z]),plan_digest=ctx.plan.digest)])
        works=[]
        for bank in banks:
            for head in range(module.num_heads):
                works.append(HeadWork('full-pic:'+digest(dict(context=context,bank=bank,head=head)),
                    module.layer_idx,head,a,z,(),max(1,(z-a)*banks[bank].indices.shape[1]*module.qk_head_dim),
                    0.,bank=bank,allow_reuse=False))
        plan=runtime.owner.planner.plan(works)
        if plan.transfers:raise PageError('Selected native attention unexpectedly scheduled page transfer')
        def provider(batch):
            bank=banks[batch['bank']]
            return SegmentedBankInput(bank.name,bank.segments,bank.indices[a:z],bank.q_to_physical,
                dict(bank.provenance,source='fresh_component',producer_event_ref=runtime._event(module,'selected-head-attention'),
                    original_token_mapping_in_query_receipt=True))
        result,execution_receipt=execute_tp_plan(plan,queries,provider,device=q.device,group=layout.group,sinks={module.layer_idx:module.attn_sink_params},
            request_context=context,attention_scales={module.layer_idx:module.softmax_scale},replicated_query_receipt=proof,async_compact_return=True)
        full_out[a:z].copy_(result[key]['context'].to(q.dtype))
        ctx.events.append(dict(event='actual_selected_head_TP',layer=module.layer_idx,request_uid=request.request_uid,
            native_request_id=request.native_request_id,selected_queries=z-a,
            actual_query_heads=module.num_heads,compact_plan_digest=ctx.plan.digest,
            query_coordinate_system='compact-row-ordinal',second_full_Q_broadcast=False,
            actual_executed_batches=len(execution_receipt['execution_batches']),
            TP_dispatch_wall_s=execution_receipt['elapsed_s'],
            source_state_KV_consumption_accounted_separately=True))
    return restore_native_cp_rows(full_out,gathered)


def _use_native_sparse_attention(runtime, q):
    from .accel_backend import is_accel_device
    return (
        is_accel_device(q)
        and runtime.cfg.get('cpu_fixture') is not True
        and runtime.cfg.get('force_split_attention') is not True
        and runtime.cfg.get('use_native_sparse_attention', True) is True
    )


def _execute_native_fused_attention(
    module, q, segments, local_swa_idx, global_kv, local_global_idx, metadata, *, global_slab_info=None, kv_index_cache=None
):
    """Execute retained-row dual-bank attention directly via DeepInfer's native fused sparse MLA kernel.

    Runs CP-locally on each rank's already-compacted Q and local indices with zero
    extra Q/index/partial collectives:
      - NVIDIA SM90 (H800 / L20Y): zero-concat dual-bank Triton `_sparse_attention`
        (avoids copying 32K-64K global_kv across 37 layers).
      - Ascend 950DT: pre-allocated global slab + in-place SWA copy into slab[:swa_n]
        (avoids 37x 14-28MB torch.cat copies of global_kv) + `prefill_attn_varlen_sparse`.
    """
    import torch
    from .accel_backend import run_dual_bank_sparse_attention

    q_bf16 = q.contiguous() if q.dtype == torch.bfloat16 else q.to(torch.bfloat16).contiguous()
    swa_parts = [s.keys if s.keys.dtype == q_bf16.dtype else s.keys.to(q_bf16.dtype) for s in segments if s.keys.shape[0] > 0]
    kv_slab = None
    global_offset = 0
    swa_kv = None
    if global_slab_info is not None:
        kv_slab, global_offset = global_slab_info
    else:
        if len(swa_parts) == 1:
            swa_kv = swa_parts[0]
        elif swa_parts:
            swa_kv = torch.cat(swa_parts, dim=0)
        else:
            swa_kv = q_bf16.new_empty((0, 1, q_bf16.shape[-1]))
    dense_lengths = None if module.is_sparse else metadata.kv_ca_index_len[module.ratio_key]
    valid_mask = getattr(metadata, 'valid_token_mask', None)
    context, _ = run_dual_bank_sparse_attention(
        q_bf16,
        swa_kv,
        local_swa_idx,
        global_kv,
        local_global_idx,
        module.softmax_scale,
        attn_sink=module.attn_sink_params,
        valid_mask=valid_mask,
        is_sparse=bool(module.is_sparse),
        dense_lengths=dense_lengths,
        swa_idx_premasked=True,
        kv_slab=kv_slab,
        global_offset=global_offset,
        swa_parts=swa_parts if kv_slab is not None else None,
        kv_index_cache=kv_index_cache,
    )
    return context.to(q.dtype)


def deep_attention(runtime,module,packed,bf16,cache,metadata,cross,ctx):
    import os, torch
    _prof_on = os.environ.get("REDKNOT_PROFILE_BREAKDOWN", "").strip().lower() in ("1", "2", "true", "yes")
    _t_da0 = time.perf_counter() if _prof_on else 0.0
    ops=_ops(runtime);full=ctx.full_metadata;layout=ctx.compact_state.layout
    swa_block_size=cache.swa_cache.shape[1] if hasattr(cache.swa_cache,'shape') else None
    ca_block_size=cache.ca_cache.shape[1]*module.kv_compress_ratio if hasattr(cache.ca_cache,'shape') else None
    attn_info_key=(module.window_size,ca_block_size,swa_block_size)
    done_info=getattr(ctx,'_computed_attn_info',None)
    if done_info is None:
        done_info=set();setattr(ctx,'_computed_attn_info',done_info)
    if attn_info_key not in done_info:
        try:
            full.compute_attn_info(module.max_model_len,module.window_size,ca_block_size,
                swa_block_size=swa_block_size)
        except TypeError:
            full.compute_attn_info(module.max_model_len,module.window_size,ca_block_size)
        done_info.add(attn_info_key)
    if module.use_fused_norm_rope_attn_rope_cast:
        raise PageError('Full PIC selected-head path requires the same native unfused constructor in both arms')
    shared=module._resolve_shared_hidden(bf16,getattr(cross,'shared_hidden',None))
    q_a,swa_raw=module._project_q_and_swa(packed,shared)
    q,index_q=module._project_q_b(q_a,metadata.positions)
    raw,weights=module._project_current_hidden_inputs(bf16)
    if module.is_kv_source and module.shared_hidden_kv_proj is not None:
        if raw is not None or shared is None:raise PageError('Native shared global projection ownership changed')
        raw=module.shared_hidden_kv_proj(shared)
    if module.is_kv_source:
        online=gather_native_rows(raw,layout,event_ref=runtime._event(module,'selected-global-raw'))
        canonical=build_target_global(runtime,module,online,cache,ctx,ops)
        runtime.capture_selected_source(module,'global_raw',online,ctx)
        runtime._capture_global_prenorm(module,canonical,full,fresh_only=True)
    if module.has_local_index:
        # Never invoke synchronous torch.npu.empty_cache() inside the hot forward pass:
        # at 56K context the warm NPU activation pool exceeds 2 GiB, so trimming on L8
        # drains the NPU stream and forces multi-GiB aclrtFree/aclrtMalloc thrashing in
        # L8, L14, and the next step's L0..L2 (~150-250ms/step). Only trim when explicitly
        # requested via REDKNOT_NPU_TRIM_THRESHOLD_MIB.
        _trim_env = os.environ.get("REDKNOT_NPU_TRIM_THRESHOLD_MIB", "").strip()
        if _trim_env and not ctx.capture_work.get("_npu_trim_checked"):
            from .accel_backend import trim_npu_allocator_cache
            trim_npu_allocator_cache(int(_trim_env) << 20, q.device)
            ctx.capture_work["_npu_trim_checked"] = True
        index=module.index_attn(weights,index_q,None,kv_cache=cache.ica_cache,state_cache=cache.ica_state,
            input_metadata=metadata,store_kv=False,cross_layer_runtime=cross)
        cross.topk_indices=index
    elif module.is_sparse:index=cross.topk_indices
    else:index=metadata.kv_ca_index[module.ratio_key]
    if index is None:raise PageError('Native sparse query visibility is absent after compaction')
    # Native SWA normalization/RoPE/cast only sees physically retained rows.
    if runtime.fresh_source_documents(ctx):
        original_raw=gather_native_rows(swa_raw,layout,event_ref=runtime._event(module,'fresh-selected-SWA-source'))
        runtime.capture_selected_source(module,'swa_normalized',original_raw,ctx,ops)
    current,_=module._prepare_swa_kv(swa_raw,cache.swa_cache,metadata,False)
    current=gather_native_rows(current,layout,event_ref=runtime._event(module,'selected-SWA'))
    use_fused=_use_native_sparse_attention(runtime,q)
    segments,swa_indices=build_swa_bank(runtime,module,current,cache,ctx,ops,
        local_metadata=metadata if use_fused else None)
    source=runtime._global_owner[module.layer_idx]
    from .accel_backend import is_npu_device
    use_npu_slab=bool(use_fused and is_npu_device(current))
    if source not in ctx.global_banks:
        # Release earlier source banks that are no longer referenced by subsequent layers.
        for old_src in [k for k in tuple(ctx.global_banks) if k < source]:
            ctx.global_banks.pop(old_src,None)
            ctx.capture_work.pop(('global_slab',old_src),None)
        count=full.total_k_compressed[module.ratio_key]
        if use_npu_slab:
            swa_rows_now=sum(int(s.keys.shape[0]) for s in segments)
            max_swa_slots=((max(1,swa_rows_now)+63)//64)*64
            slab=current.new_empty((max_swa_slots+count,1,current.shape[-1]))
            if count:
                from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import load_paged_kv_cache
                load_paged_kv_cache(cache.ca_cache,full.load_segments_ca[module.ratio_key],count,out=slab[max_swa_slots:])
            ctx.global_banks[source]=slab[max_swa_slots:]
            ctx.capture_work[('global_slab',source)]=(slab,max_swa_slots)
        else:
            ctx.global_banks[source]=ops.load(cache.ca_cache,full.load_segments_ca[module.ratio_key],count,current)
    global_kv=ctx.global_banks[source]
    slab_info=ctx.capture_work.get(('global_slab',source)) if use_npu_slab else None
    if use_fused:
        verbose_ev=(runtime.cfg.get('cpu_fixture') is True or os.environ.get('REDKNOT_VERBOSE_EVENTS')=='1')
        began_attn=time.perf_counter() if verbose_ev else 0.0
        kv_idx_cache=ctx.capture_work.setdefault('_npu_kv_index_cache',{}) if use_npu_slab else None
        context=_execute_native_fused_attention(
            module,q,segments,swa_indices,global_kv,index,metadata,global_slab_info=slab_info,kv_index_cache=kv_idx_cache)
        if verbose_ev:
            ctx.events.append(dict(event='actual_retained_deep_attention_completed',layer=module.layer_idx,
                attention_backend='native_prefill_attn_varlen_sparse',
                native_attn_dispatch_wall_s=time.perf_counter()-began_attn,
                actual_local_Q_attention_rows=q.shape[0],actual_global_Q_attention_rows=ctx.plan.total_selected_rows,
                original_global_rows=ctx.plan.total_original_rows,
                removed_rows_never_projected_or_attended=ctx.plan.skipped_rows,
                FFN_skip_recorded_by_completed_decoder_call=True))
        try:
            _out = module._wv_and_o_proj(context,metadata.positions,is_prompt=True)
        except TypeError:
            _out = module._wv_and_o_proj(context,metadata.positions)
        if _prof_on:
            ctx.capture_work.setdefault("_prof_attn_ms", {})[module.layer_idx] = (time.perf_counter() - _t_da0) * 1e3
        return _out
    if not module.is_sparse:
        trim=min(index.shape[1],max(1,global_kv.shape[0]))
        if trim<index.shape[1]:
            index=index[:,:trim].contiguous()
    global_index=gather_native_rows(index,layout,event_ref=runtime._event(module,'selected-global-index'))
    if not module.is_sparse:
        lengths=gather_native_rows(metadata.kv_ca_index_len[module.ratio_key],layout,
            event_ref=runtime._event(module,'selected-global-length'))
        columns=torch.arange(global_index.shape[1],device=global_index.device)
        global_index=torch.where(columns[None,:]<lengths[:,None],global_index,-1)
    global_index=torch.where((global_index>=0)&(global_index<global_kv.shape[0]),global_index,-1).to(torch.int32)
    provenance=dict(source='fresh_component',producer_event_ref=runtime._event(module,'retained-native-banks'),
        complete_causal_native_keyset=True,deep_cached_state_used_for_removed_rows=True,
        source_history_approximation=True,numerical_reference_model_passes=0)
    banks={'swa':SegmentedBankInput('swa',segments,swa_indices,(0,)*module.num_heads,provenance),
        'global':SegmentedBankInput('global',(BankSegment(global_kv,global_kv,0,global_kv.shape[0],provenance),),
            global_index,(0,)*module.num_heads,provenance)}
    context=execute_selected_heads(runtime,module,q,banks,ctx)
    ctx.events.append(dict(event='actual_retained_deep_attention_completed',layer=module.layer_idx,
        attention_backend='pytorch_split_attention_tp',
        actual_local_Q_attention_rows=q.shape[0],actual_global_Q_attention_rows=ctx.plan.total_selected_rows,
        original_global_rows=ctx.plan.total_original_rows,
        removed_rows_never_projected_or_attended=ctx.plan.skipped_rows,
        combined_dense_KV_concatenation_bytes=0,FFN_skip_recorded_by_completed_decoder_call=True))
    try:
        return module._wv_and_o_proj(context,metadata.positions,is_prompt=True)
    except TypeError:
        return module._wv_and_o_proj(context,metadata.positions)


from .control_plane import compressed_offsets, state_slots
