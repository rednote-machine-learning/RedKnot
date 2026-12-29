"""Real process-group execution of planned global/SWA query-head batches.

This is attention tensor parallelism AFTER native Q projection, not a claim
that the original model's weights/FFN are tensor-sharded. The narrow PyTorch
kernel receives exact H; communication buffer padding never adds kernel heads.
Gloo CPU and NCCL CUDA use the same protocol. No implicit process group is made.
"""
from dataclasses import asdict
import time

from ..model import digest
from .split_attention import component_attention, merge_partials


def _gather_objects(dist, value, group):
    result = [None] * dist.get_world_size(group)
    dist.all_gather_object(result, value, group=metadata_group(group))
    return result


def _global_rank(dist, group, rank):
    """Torch src/dst are world ranks even when work IDs use group-local ranks."""
    return rank if group is None else dist.get_global_rank(group, rank)


def execute_tp_plan(plan, queries, bank_provider, *, device, group=None,
                    coordinator=0, sinks=None, required_banks=None,
                    transfer_source=None, transfer_install=None, request_context=None, attention_scales=None,
                    replicated_query_receipt=None, async_compact_return=False):
    """Called by every real TP process, with per-rank bank/page providers.

    queries[(layer,start,end)] is [rows,all_Qheads,dim], supplied by coordinator.
    bank_provider(batch) returns actual unpacked/corrected BankInput tensors on
    this rank. Reuse provenance must bind actual READY physical-page handles;
    compute provenance must identify the fresh component producer.

    Planned page transfers execute real send/recv tensors. transfer_source(t)
    returns the sender's leased page; transfer_install(t,owned_tensor) retains
    the destination bytes and returns the actual allocation receipt. Those
    callbacks bridge centralized allocator acknowledgements, not fake copies.
    """
    import torch
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_world_size(group) < 2:
        raise ValueError('Actual multi-process Gloo/NCCL process group required')
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    backend = str(dist.get_backend(group)); dev = torch.device(device)
    from .accel_backend import is_accel_backend, is_accel_device, sync_accel_stream
    is_acc_dev = is_accel_device(dev)
    if is_accel_backend(backend) != is_acc_dev:
        raise ValueError('Use Gloo for CPU fixture or NCCL/HCCL for actual accelerator TP')
    if coordinator != 0:
        raise ValueError('This first adapter uses explicit group coordinator0')
    begun = time.perf_counter();collectives=[];transfers=[]
    coordinator_global = _global_rank(dist, group, coordinator)
    step = [(plan, replicated_query_receipt is not None, request_context, attention_scales)
            if rank == coordinator else None]
    dist.broadcast_object_list(step, src=coordinator_global, group=metadata_group(group))
    plan, use_replicated_queries, request_context, attention_scales = step[0]
    collectives.append('broadcast_plan')
    if not use_replicated_queries:
        replicated_query_receipt = None
    if not isinstance(request_context,dict) or any(not isinstance(request_context.get(k),str) or not request_context[k] for k in ('request_uid','native_request_id','head_request_digest')):
        raise ValueError('Exact request/native identity and original-envelope digest required')
    import math
    if not isinstance(attention_scales,dict) or any(a.work.layer not in attention_scales or not isinstance(attention_scales[a.work.layer],(int,float)) or not math.isfinite(attention_scales[a.work.layer]) or attention_scales[a.work.layer]<=0 for a in plan.assignments):
        raise ValueError('Authoritative per-layer native softmax scales required')
    if any(a.rank not in range(world) for a in plan.assignments):
        raise ValueError('TP plan rank is outside this actual process group')
    if any(a.work.bank not in ('global','swa') for a in plan.assignments):
        raise ValueError('Auxiliary pages are dependencies, never attention jobs')
    # Typed head plan uses physical pages once per destination, even when many
    # logical heads refer to them. No key is transferred once per query head.
    for item in plan.transfers:
        meta = [None]; payload = None
        if rank == item.src_rank:
            try:
                if transfer_source is None:raise ValueError('Actual page transfer source required')
                payload = transfer_source(item)
                if not isinstance(payload, torch.Tensor) or payload.numel()*payload.element_size()!=item.nbytes:
                    raise ValueError('Transfer sender does not own exact declared physical bytes')
                payload = payload.contiguous()
                meta[0] = dict(shape=list(payload.shape), dtype=str(payload.dtype).split('.')[-1])
            except BaseException as error:meta[0]=dict(error=type(error).__name__+': '+str(error))
        dist.broadcast_object_list(meta, src=_global_rank(dist,group,item.src_rank), group=metadata_group(group))
        if 'error' in meta[0]:raise RuntimeError(meta[0]['error'])
        if rank == item.dst_rank:
            payload = torch.empty(meta[0]['shape'], dtype=getattr(torch,meta[0]['dtype']),device=dev)
            dist.recv(payload, src=_global_rank(dist,group,item.src_rank), group=group)
        elif rank == item.src_rank:dist.send(payload, dst=_global_rank(dist,group,item.dst_rank), group=group)
        status = None
        if rank == item.dst_rank:
            try:
                if transfer_install is None:raise ValueError('Actual destination page adoption required')
                status=dict(ok=True,receipt=transfer_install(item,payload))
            except BaseException as error:status=dict(error=type(error).__name__+': '+str(error))
        ack=[status];dist.broadcast_object_list(ack,src=_global_rank(dist,group,item.dst_rank),group=metadata_group(group))
        if 'error' in ack[0]:raise RuntimeError(ack[0]['error'])
        transfers.append(dict(src_rank=item.src_rank,dst_rank=item.dst_rank,key=asdict(item.key),
            physical_nbytes=item.nbytes,actual_tensor_send_recv=True,receipt=ack[0]['receipt']))
        collectives.append('page_metadata_and_actual_peer_tensor')
    query_keys = sorted({(a.work.layer,a.work.token_start,a.work.token_end) for a in plan.assignments})
    replicated_geometry = None
    if use_replicated_queries:
        local_error = None
        try:
            proof = replicated_query_receipt
            if (not isinstance(proof,dict) or proof.get('actual_CP_query_all_gather') is not True
                    or proof.get('request_context')!=request_context or proof.get('world_size')!=world
                    or proof.get('cp_rank')!=rank or proof.get('process_group_backend')!=backend
                    or not proof.get('native_metadata_evidence')
                    or (is_acc_dev and proof.get('actual_GPU_execution') is not True)):
                raise ValueError('Replicated Q requires this actual native CP gather receipt')
            rows=proof.get('bound_query_geometry',())
            replicated_geometry={tuple(row['key']):row for row in rows}
            if len(replicated_geometry)!=len(rows) or set(replicated_geometry)!=set(query_keys):
                raise ValueError('Replicated CP Q spans differ from actual head work')
            for key in query_keys:
                q=queries[key];row=replicated_geometry[key]
                if (q.ndim!=3 or list(q.shape)!=row['shape'] or str(q.dtype)!=row['dtype']
                        or q.shape[0]!=key[2]-key[1] or q.device!=dev):
                    raise ValueError('Local CP-gathered Q has a different actual geometry')
        except BaseException as error:
            local_error=type(error).__name__+': '+str(error)
        errors=_gather_objects(dist,local_error,group)
        if any(e is not None for e in errors):
            raise RuntimeError('Replicated native CP Q binding failed: '+str(errors))
    actual_queries = {}
    for key in query_keys:
        meta=[None]
        if rank == coordinator:
            try:
                q=queries[key]
                if q.ndim!=3 or q.shape[0]!=key[2]-key[1]:raise ValueError('Q span geometry differs')
                meta[0]=dict(shape=list(q.shape),dtype=str(q.dtype).split('.')[-1])
            except BaseException as error:meta[0]=dict(error=type(error).__name__+': '+str(error))
        dist.broadcast_object_list(meta,src=coordinator_global,group=metadata_group(group))
        if 'error' in meta[0]:raise RuntimeError(meta[0]['error'])
        if replicated_geometry is not None:
            q=queries[key]
            if list(q.shape)!=meta[0]['shape'] or str(q.dtype).split('.')[-1]!=meta[0]['dtype']:
                raise ValueError('Native CP Q differs from coordinator geometry')
            collectives.append('consumed_actual_native_CP_gathered_Q_without_second_broadcast')
        else:
            q=(queries[key].to(dev).contiguous() if rank == coordinator else
               torch.empty(meta[0]['shape'],dtype=getattr(torch,meta[0]['dtype']),device=dev))
            dist.broadcast(q,src=coordinator_global,group=group)
            collectives.append('broadcast_actual_Q_tensor')
        actual_queries[key]=q
    local_meta=[];local_buffers=[]
    try:
        for ordinal,batch in enumerate(plan.batches()):
            if batch['rank'] != rank:continue
            key=(batch['layer'],batch['token_start'],batch['token_end']);q=actual_queries[key]
            matching=[a for a in plan.assignments if a.rank==rank and a.work.layer==batch['layer'] and a.work.bank==batch['bank'] and a.work.token_start==batch['token_start'] and a.work.token_end==batch['token_end'] and a.mode==batch['mode'] and digest([asdict(k) for k in sorted(a.work.required_pages)])==batch['page_signature']]
            batch=dict(batch,work_ids=tuple(a.work.work_id for a in matching),required_pages=tuple(sorted({key for a in matching for key in a.work.required_pages})))
            bank=bank_provider(batch)
            if bank.name!=batch['bank']:raise ValueError('Actual bank differs from planned component')
            proof=bank.provenance
            if batch['mode']=='reuse' and (proof.get('source')!='tensor_pages' or not proof.get('physical_page_handles')):
                raise ValueError('Reuse requires actual physical page handle provenance')
            if batch['mode']=='compute' and proof.get('source')!='fresh_component':
                raise ValueError('Compute requires an explicit fresh native/fixture component producer')
            output,lse,work=component_attention(q,bank,batch['query_heads'],attention_scales[batch['layer']])
            ids=[a.work.work_id for a in matching]
            bid='batch-'+str(ordinal)
            public_batch={k:v for k,v in batch.items() if k not in ('required_pages','work_ids')}
            local_meta.append(dict(public_batch,batch_id=bid,work_ids=ids,query_heads=list(batch['query_heads']),
                kernel_query_heads=work['kernel_query_heads'],padded_query_heads=0,
                output_shape=list(output.shape),lse_shape=list(lse.shape),
                output_numel=output.numel(),lse_numel=lse.numel(),bank_provenance=proof,actual_kernel=work))
            local_buffers.extend([output.flatten(),lse.flatten()])
        flat = torch.cat(local_buffers) if local_buffers else torch.empty(0, dtype=torch.float32, device=dev)
        report = (None, local_meta, flat.numel())
    except BaseException as error:
        report = (type(error).__name__ + ': ' + str(error), [], 0)
    reports = _gather_objects(dist, report, group)
    errors = [item[0] for item in reports]
    if any(error is not None for error in errors):
        raise RuntimeError('TP bank execution failed: ' + str(errors))
    metadata = [item[1] for item in reports]
    sizes = [item[2] for item in reports]
    maximum = max(sizes)
    collectives.append('all_gather_executed_batch_metadata')
    padded=torch.zeros(maximum,dtype=torch.float32,device=dev);padded[:flat.numel()]=flat
    del local_buffers, flat
    gathered=torch.empty((world,maximum),dtype=torch.float32,device=dev)
    if maximum > 0:
        if world == 1:
            gathered[0].copy_(padded)
        else:
            dist.all_gather_into_tensor(gathered,padded,group=group)
    collectives.append('all_gather_actual_partial_tensors')
    del padded
    by_query={};execution_batches=[]
    for owner,(meta,buffer,size) in enumerate(zip(metadata,gathered,sizes)):
        cursor=0
        for batch in meta:
            n=batch['output_numel'];m=batch['lse_numel'];o=buffer[cursor:cursor+n].view(batch['output_shape']);cursor+=n
            l=buffer[cursor:cursor+m].view(batch['lse_shape']);cursor+=m
            key=(batch['layer'],batch['token_start'],batch['token_end'])
            for j,h in enumerate(batch['query_heads']):by_query.setdefault((key,h),[]).append((batch['bank'],o[:,j:j+1],l[:,j:j+1]))
            execution_batches.append(batch)
        if cursor!=size:raise RuntimeError('Partial tensor transport boundaries differ')
    result={}
    for key in query_keys:
        heads=sorted(h for k,h in by_query if k==key)
        ctx_out=None;lse_out=None
        for i,h in enumerate(heads):
            pieces=by_query.pop((key,h))
            expected=set((required_banks or {}).get(key[0],('global','swa')))
            if len(pieces)!=len(expected) or {b for b,_,_ in pieces}!=expected:
                raise RuntimeError('Query head did not receive every distinct native bank partial exactly once')
            sink=None if sinks is None or key[0] not in sinks else sinks[key[0]][h:h+1]
            output,lse=merge_partials([(o,l) for _,o,l in pieces],sink=sink)
            if ctx_out is None:
                ctx_out=torch.empty((output.shape[0],len(heads),output.shape[2]),dtype=output.dtype,device=output.device)
                lse_out=torch.empty((lse.shape[0],len(heads)),dtype=lse.dtype,device=lse.device)
            ctx_out[:,i:i+1]=output
            lse_out[:,i:i+1]=lse
            del output, lse, pieces
        result[key]=dict(query_heads=tuple(heads),context=ctx_out,joint_lse=lse_out)
    del gathered, by_query
    batches_by_work={w:b for b in execution_batches for w in b['work_ids']}
    device_pending = is_acc_dev and async_compact_return
    if is_acc_dev and not device_pending:sync_accel_stream(dev)
    if is_acc_dev:
        from .accel_backend import trim_npu_allocator_cache
        trim_npu_allocator_cache(256 << 20, dev)
    receipt=dict(schema='actual-bank-query-head-TP-execution-v1',backend_kind='real_backend' if is_acc_dev else 'cpu_fixture',
        **request_context,tp_collective_executed=True,actual_GPU_execution=is_acc_dev,process_group_backend=backend,
        world_size=world,collectives=collectives,query_projection_tensor_parallel=False,
        execution_batches=execution_batches,transfers=transfers,
        work=[dict(work_id=a.work.work_id,rank=a.rank,layer=a.work.layer,bank=a.work.bank,
                   query_head=a.work.query_head,mode=a.mode,execution_batch_id=batches_by_work[a.work.work_id]['batch_id']) for a in plan.assignments],
        plan_sha256=digest(asdict(plan)),elapsed_s=time.perf_counter()-begun,
        collective_padding_elements=sum(maximum-s for s in sizes),kernel_head_padding=0,
        sink_application='once_after_component_logZ_merge',returned_LSE='natural_logsumexp_excluding_sink_empty_is_negative_infinity',inverse_RoPE_and_Wv='caller_native_once_after_return',
        execution_complete=not device_pending,device_pending=device_pending,elapsed_clock='host_dispatch' if device_pending else 'host_completion',numeric_reference_passes=0,LLM_requests=0,backend='pytorch_exact_heads_not_optimized_native_FlashMLA')
    if replicated_query_receipt is not None:
        receipt['native_CP_query_gather']=replicated_query_receipt
    return result,receipt

from .control_plane import metadata_group
