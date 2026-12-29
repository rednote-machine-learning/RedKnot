"""Event-coordinate slices of actual native V4.1 bank tensors.

No text search, length eligibility threshold or model forward occurs here.
Unsupported row geometry is recorded and receives no publication/CoW credit.
"""
import math

_last_frame_geometry = None
_last_global_geometry = None


def _unsupported(prepared,bank,reason,frame=None):
    row=dict(bank=bank,reason=reason)
    if frame is not None:row.update(request_uid=frame.get('request_uid'),native_request_id=frame.get('native_request_id'))
    events=prepared.evidence.setdefault('material_row_mapping_unsupported',[])
    if row not in events:events.append(row)


def _frames(prepared,metadata,frames):
    global _last_frame_geometry
    import torch
    result=[];cursor=0
    identity=tuple((f.get('request_uid'),f.get('native_request_id'),f.get('q_start'),f.get('q_end')) for f in frames)
    cache=(id(metadata),id(prepared.original_positions),identity)
    verified=_last_frame_geometry==cache
    for frame in frames:
        if not frame.get('is_prompt',True):continue
        a,z=frame['q_start'],frame['q_end'];n=z-a
        if n<=0:continue
        actual=frame.get('native_rows',(cursor,cursor+n))
        if tuple(actual)!=(cursor,cursor+n):raise ValueError('Frame current-Q rows disagree with actual native varlen order')
        if not verified:
            expected=torch.arange(a,z,device=prepared.original_positions.device,dtype=prepared.original_positions.dtype)
            if not torch.equal(prepared.original_positions[cursor:cursor+n],expected):
                raise ValueError('Frame token coordinates disagree with actual native positions')
        result.append((frame,cursor,cursor+n));cursor+=n
    if cursor!=metadata.total_q or prepared.original_positions.shape[0]!=cursor:
        raise ValueError('Actual native current-Q geometry is not fully covered by frames')
    # Retain scalar identities only, never metadata/tensors, and do not assume
    # dynamic attributes exist on the serving metadata implementation.
    _last_frame_geometry=cache
    return result


def _swa_pieces(module,prepared,metadata):
    bank=next((b for b in prepared.banks if b.bank=='swa'),None)
    if bank is None:return ()
    plan=getattr(prepared,'swa_reuse_plan',None)
    if plan is None:
        current=[s for s in bank.segments if s.get('producer_event_ref','').endswith(':swa-current-norm-rope-cast')]
        if len(current)!=1 or current[0]['kv'].shape[0]!=metadata.total_q:
            _unsupported(prepared,'swa','cold_current_SWA_piece_not_bound');return ()
        s=current[0]
        return ((0,metadata.total_q,s['kv'],prepared.original_positions,s['producer_event_ref'],False),)
    pieces=[]
    # Reused spans are already position-resolved actual tensors owned by live
    # leases. The publication caller can avoid copying these existing sources.
    for span in plan.spans:
        cursor=span.original_start
        for s in span.segments:
            value=s.get('kv');n=s.get('row_count')
            if value is None or value.shape[0]!=n:
                _unsupported(prepared,'swa','reused_piece_requires_actual_materialized_alias');return ()
            pieces.append((cursor,cursor+n,value,prepared.original_positions[cursor:cursor+n],
                           s['producer_event_ref'],True));cursor+=n
        if cursor!=span.original_end:raise ValueError('Resolved material segments changed native span geometry')
    ids=bank.native_metadata.get('fresh_original_row_ids')
    fresh=[s for s in bank.segments if s.get('producer_event_ref','').endswith(':actual-SWA-miss-projection')]
    if fresh:
        if len(fresh)!=1 or ids is None or ids.numel()!=fresh[0]['kv'].shape[0]:
            _unsupported(prepared,'swa','fresh_CP_gather_row_ids_unrecorded');return tuple(pieces)
        # CP mirror gather order is not varlen order. Sort actual IDs and
        # produce only true contiguous runs; copying fresh misses is accounted.
        from .accel_backend import allow_sync, safe_index_select
        order=ids.argsort();ordered=safe_index_select(ids,0,order)
        with allow_sync():
            cpu=ordered.detach().cpu().tolist()
        start=0
        while start<len(cpu):
            stop=start+1
            while stop<len(cpu) and cpu[stop]==cpu[stop-1]+1:stop+=1
            selected=order[start:stop]
            value=safe_index_select(fresh[0]['kv'],0,selected)
            a,z=cpu[start],cpu[stop-1]+1
            pieces.append((a,z,value,prepared.original_positions[a:z],fresh[0]['producer_event_ref'],False))
            start=stop
    return tuple(pieces)


def _global_geometry(module,prepared,metadata,frames):
    global _last_global_geometry
    import torch
    bank=next((b for b in prepared.banks if b.bank=='global'),None)
    if bank is None:return None
    ratio=int(module.kv_compress_ratio)
    cu=getattr(metadata,'cu_seqlens_k',None)
    loads=metadata.load_segments_ca.get(module.ratio_key) if getattr(metadata,'load_segments_ca',None) else None
    if ratio<=0 or cu is None or loads is None or len(bank.segments)!=1 or 'kv' not in bank.segments[0]:
        _unsupported(prepared,'global','native_cu/loadsegments/single_loaded_tensor_missing');return None
    frame_rows=_frames(prepared,metadata,frames)
    value=bank.segments[0]['kv']
    identity=(id(metadata),value.untyped_storage().data_ptr(),value.shape[0],ratio,
        tuple((f.get('request_uid'),f.get('native_request_id'),f['q_start'],f['q_end']) for f,_,_ in frame_rows))
    if _last_global_geometry is not None and _last_global_geometry[0]==identity:
        return bank,value,ratio,[(f,off,n) for (f,_,_),(off,n) in zip(frame_rows,_last_global_geometry[1])]
    from .accel_backend import allow_sync
    with allow_sync():
        k=cu.detach().cpu().tolist()
    if len(k)!=len(frame_rows)+1:
        _unsupported(prepared,'global','native_key_CU_does_not_match_prompt_frame_count');return None
    counts=[];offset=0;result=[]
    for i,(frame,_,_) in enumerate(frame_rows):
        length=int(k[i+1]-k[i])
        if length!=frame['q_end']:
            _unsupported(prepared,'global','frame_q_end_not_actual_native_key_length',frame);return None
        valid=length//ratio;stored=max(1,valid)
        result.append((frame,offset,valid));counts.append(stored);offset+=stored
    if value.shape[0]!=offset or metadata.total_k_compressed[module.ratio_key]!=offset:
        _unsupported(prepared,'global','loaded_global_count_not_native_per_sequence_padded_count');return None
    # Native make_paged_block_load_plan defines this exact destination layout.
    with allow_sync():
        loads_cpu=loads.detach().cpu().tolist()
    intervals=sorted((int(row[3]),int(row[3]+row[2]-row[1])) for row in loads_cpu)
    cursor=0
    for a,z in intervals:
        if a!=cursor or z<a:
            _unsupported(prepared,'global','native_load_destination_not_exact_cover');return None
        cursor=z
    if cursor!=offset:
        _unsupported(prepared,'global','native_load_destination_does_not_cover_loaded_rows');return None
    _last_global_geometry=(identity,tuple((off,n) for _,off,n in result))
    return bank,value,ratio,result


def publication_spans(module,prepared,metadata,frames,*,include_reused=False,page_tokens=128):
    """Return real document KV pieces with exact material/position coordinates."""
    records=[];frame_rows=_frames(prepared,metadata,frames)
    for a,z,value,positions,event,reused in _swa_pieces(module,prepared,metadata):
        if reused and not include_reused:continue
        for frame,fa,fz in frame_rows:
            for doc in frame.get('documents',()):
                lo=max(a,fa,fa+doc['input_start']-frame['q_start'])
                hi=min(z,fz,fa+doc['input_end']-frame['q_start'])
                if lo>=hi:continue
                material=doc['material_start']+(frame['q_start']+lo-fa-doc['input_start'])
                cursor=lo
                while cursor<hi:
                    end=min(hi,cursor+page_tokens)
                    records.append(dict(frame=frame,document=doc,bank='swa',source_layer=module.layer_idx,
                        material_start=material,material_end=material+end-cursor,
                        kv2d=value[cursor-a:end-a,0,:],positions=positions[cursor-a:end-a],
                        producer_event_ref=event,native_row_start=cursor,native_row_end=end,
                        previously_reused=reused))
                    material+=end-cursor;cursor=end
    geometry=_global_geometry(module,prepared,metadata,frames)
    if geometry is not None:
        bank,value,ratio,seqs=geometry
        for frame,offset,valid in seqs:
            for doc in frame.get('documents',()):
                if (doc['input_start']-doc['material_start'])%ratio:
                    _unsupported(prepared,'global','material_origin_phase_not_compression_aligned',frame);continue
                a=max(doc['input_start'],frame['q_start']);z=min(doc['input_end'],frame['q_end'])
                a=((a+ratio-1)//ratio)*ratio;z=(z//ratio)*ratio
                if a>=z:continue
                for lo in range(a,z,page_tokens):
                    hi=min(z,lo+page_tokens)
                    if hi%ratio:hi=(hi//ratio)*ratio
                    if lo>=hi:continue
                    start=offset+lo//ratio;end=offset+hi//ratio
                    if end>offset+valid:continue
                    material=doc['material_start']+lo-doc['input_start']
                    import torch
                    records.append(dict(frame=frame,document=doc,bank='global',source_layer=module.layer_idx,
                        material_start=material,material_end=material+hi-lo,kv2d=value[start:end,0,:],
                        positions=torch.arange(lo,hi,ratio,device=value.device,dtype=prepared.original_positions.dtype),
                        producer_event_ref=bank.producer_event_ref,native_row_start=start,native_row_end=end,
                        mapping_evidence='actual native CU + exact load destination cover; compressed RoPE position=j*ratio'))
    return tuple(records)


def target_global_rows(module,prepared,metadata,frames,frame,doc,page):
    """Fresh target-context rows for a geometrically identical source page."""
    geometry=_global_geometry(module,prepared,metadata,frames)
    if geometry is None:return None
    bank,value,ratio,seqs=geometry
    if not doc['material_start']<=page.material_start<page.material_end<=doc['material_end']:return None
    a=doc['input_start']+page.material_start-doc['material_start'];z=a+page.material_end-page.material_start
    if a%ratio or z%ratio or page.material_start%ratio:
        _unsupported(prepared,'global','target_material/compressed_page_phase_mismatch',frame);return None
    rows=next(((off,n) for f,off,n in seqs if f['request_uid']==frame['request_uid']
               and f['native_request_id']==frame['native_request_id']),None)
    if rows is None or a<frame['q_start'] or z>frame['q_end']:return None
    offset,valid=rows;start=offset+a//ratio;end=offset+z//ratio
    if end>offset+valid or len(page.source_positions)!=end-start:
        _unsupported(prepared,'global','target_fresh_rows_not_source_page_geometry',frame);return None
    import torch
    return dict(kv2d=value[start:end,0,:],
        positions=torch.arange(a,z,ratio,device=value.device,dtype=prepared.original_positions.dtype),
        native_row_start=start,native_row_end=end,producer_event_ref=bank.producer_event_ref,
        mapping_evidence='actual native CU/load plan, complete compression groups and equal source row count')
