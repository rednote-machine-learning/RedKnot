"""Executable narrow-head component attention, with one joint softmax/sink.

This PyTorch implementation is a correctness-oriented framework backend, not a
claim of native FlashMLA bit equivalence or optimized SM103 throughput. It does
not pad the query-head axis. Indices already encode native causal visibility;
repeated indices retain their original multiplicity. Packed bytes must first be
unpacked/corrected by the authoritative native producer, never cast as KV.
"""
from dataclasses import dataclass
from .compute_compaction import _check_device, _host_tensor
from typing import Any


@dataclass(frozen=True)
class BankInput:
    name: str
    keys: Any                       # [keys, physical_groups, dim]
    values: Any                     # [keys, physical_groups, value_dim]
    indices: Any                    # [query_rows, selected_bank_slots], -1 invalid
    q_to_physical: tuple
    provenance: dict


@dataclass(frozen=True)
class BankSegment:
    keys: Any
    values: Any
    row_start: int
    row_end: int
    provenance: dict


@dataclass(frozen=True)
class SegmentedBankInput:
    name: str
    segments: tuple
    indices: Any
    q_to_physical: tuple
    provenance: dict


def _segmented_attention(query, bank, heads, scale, row_tile, scratch_budget_bytes):
    """Visit leased/native segments without constructing a dense KV bank."""
    import torch
    if (not bank.segments or type(row_tile) is not int or row_tile <= 0
            or query.ndim!=3 or not query.is_floating_point() or not heads
            or len(set(heads))!=len(heads) or any(type(h) is not int or not 0<=h<query.shape[1] for h in heads)
            or len(bank.q_to_physical)!=query.shape[1]
            or not isinstance(scale,(float,int)) or not 0<scale<float('inf')):
        raise ValueError('Nonempty, bounded full-bank segments required')
    cursor=0;value_dim=None
    for s in bank.segments:
        if (type(s) is not BankSegment or s.row_start!=cursor or s.row_end<s.row_start
                or s.keys.ndim!=3 or s.values.ndim!=3
                or s.keys.shape[0]!=s.row_end-s.row_start
                or s.keys.shape[:2]!=s.values.shape[:2] or s.keys.shape[1]!=1
                or s.keys.shape[-1]!=query.shape[-1] or s.keys.device!=query.device or s.values.device!=query.device
                or not s.keys.is_floating_point() or not s.values.is_floating_point()):
            raise ValueError('Segments must preserve the exact complete native bank row order')
        cursor=s.row_end
        if value_dim is None:value_dim=s.values.shape[-1]
        if value_dim!=s.values.shape[-1]:raise ValueError('Segment value geometry differs')
    if bank.indices.ndim!=2 or bank.indices.shape[0]!=query.shape[0]:
        raise ValueError('Native full-bank indices are outside segmented rows')
    _check_device(((bank.indices >= -1) & (bank.indices < cursor)).all(),
                  'Native full-bank indices are outside segmented rows')
    output=torch.zeros((query.shape[0],len(heads),value_dim),device=query.device,dtype=torch.float32)
    lse=torch.full(output.shape[:-1],-float('inf'),device=query.device,dtype=torch.float32)
    import time
    maximum_workspace=0;maximum_kernel_heads=len(heads);subcalls=0;packing_wall=0.;packing_syncs=0;packed_slots=0
    for a in range(0,query.shape[0],row_tile):
        z=min(a+row_tile,query.shape[0]);merged=None
        for s in bank.segments:
            if s.row_start == s.row_end:
                continue
            # Native index multiplicity is unbounded even when the segment is small.
            # Use fixed host-derived tiles to obey the component's per-row workspace limit.
            slots = bank.indices.shape[1]
            dim_sum = query.shape[-1] + value_dim
            per_slot = 4*(2*dim_sum + 6*len(heads)) + 24
            fixed = 4*(4*len(heads)*dim_sum + 12*len(heads))
            slot_tile = max(1, (scratch_budget_bytes-fixed)//per_slot)
            for first in range(0, slots, slot_tile):
                began=time.perf_counter()
                indices=bank.indices[a:z, first:first+slot_tile]
                valid=(indices>=s.row_start)&(indices<s.row_end)
                local=torch.where(valid,indices-s.row_start,torch.full_like(indices,-1))
                packing_wall+=time.perf_counter()-began;packed_slots+=local.numel()
                sub=BankInput(bank.name,s.keys,s.values,local,bank.q_to_physical,s.provenance)
                o,l,work=component_attention(query[a:z],sub,heads,scale,
                    row_tile=row_tile,scratch_budget_bytes=scratch_budget_bytes)
                merged=(o,l) if merged is None else merge_partials((merged,(o,l)))
                maximum_workspace=max(maximum_workspace,work['tracked_explicit_workspace_peak_bytes']+local.numel()*local.element_size())
                maximum_kernel_heads=max(maximum_kernel_heads,work['kernel_query_heads']);subcalls+=1
        if merged is not None:output[a:z]=merged[0];lse[a:z]=merged[1]
    return output,lse,dict(backend='pytorch_exact_head_segmented_component',bank=bank.name,
        native_softmax_scale=float(scale),executed_query_heads=tuple(heads),kernel_query_heads=maximum_kernel_heads,
        padded_query_heads=0,query_rows=query.shape[0],index_slots=bank.indices.shape[1],
        physical_KV_groups=1,row_tile=row_tile,scratch_budget_bytes=scratch_budget_bytes,
        tracked_explicit_workspace_peak_bytes=maximum_workspace,segment_kernel_calls=subcalls,
        bank_segments=len(bank.segments),complete_bank_rows=cursor,KV_concatenation_bytes=0,
        packed_index_elements=packed_slots,index_packing_dispatch_wall_s=packing_wall,
        index_packing_host_syncs=packing_syncs,native_index_multiplicity_preserved=True,
        sink_applied=False,lse_base='e',shared_KV_not_replicated_per_Qhead=True)


def component_attention(query, bank, query_heads, scale, *, row_tile=32, scratch_budget_bytes=128 << 20):
    import torch
    heads = tuple(query_heads)
    if isinstance(bank,SegmentedBankInput):
        return _segmented_attention(query,bank,heads,scale,row_tile,scratch_budget_bytes)
    if (query.ndim != 3 or not query.is_floating_point() or not heads
            or len(set(heads)) != len(heads)
            or any(type(h) is not int or not 0 <= h < query.shape[1] for h in heads)
            or bank.name not in ('global', 'swa')
            or bank.keys.ndim != 3 or bank.values.ndim != 3
            or bank.keys.shape[:2] != bank.values.shape[:2]
            or bank.keys.shape[-1] != query.shape[-1]
            or bank.keys.device != query.device or bank.values.device != query.device
            or not bank.keys.is_floating_point() or not bank.values.is_floating_point()
            or bank.indices.ndim != 2 or bank.indices.shape[0] != query.shape[0]
            or bank.indices.device != query.device
            or bank.indices.dtype not in (torch.int32, torch.int64)
            or len(bank.q_to_physical) != query.shape[1]
            or any(type(g) is not int or not 0 <= g < bank.keys.shape[1] for g in bank.q_to_physical)):
        raise ValueError('Actual unpacked bank/Q/causal-index geometry is required')
    if not isinstance(scale, (float, int)) or not 0 < scale < float('inf'):
        raise ValueError('Finite positive native attention scale required')
    _check_device(((bank.indices >= -1) & (bank.indices < bank.keys.shape[0])).all(),
                  'Indices must be -1 or actual assembled bank rows; native indices require an explicit mapper')
    qrows, _, dim = query.shape
    if bank.keys.shape[1] != 1 or any(bank.q_to_physical[h] != 0 for h in heads):
        raise ValueError('This V4.1 backend requires one actual shared physical KV group')
    if type(row_tile) is not int or row_tile <= 0 or type(scratch_budget_bytes) is not int or scratch_budget_bytes <= 0:
        raise ValueError('Explicit bounded row tile and scratch budget required')
    slots_count = bank.indices.shape[1]; value_dim = bank.values.shape[-1]
    # Conservative explicit tensor bound per row; internal GEMM workspaces are
    # additionally reported by CUDA's tensor-allocator peak when on a GPU.
    per_row = 4 * (2*slots_count*(dim+value_dim) + 6*len(heads)*slots_count
                   + 4*len(heads)*(dim+value_dim) + 12*len(heads)) + 24*slots_count
    actual_tile = min(row_tile, max(1, scratch_budget_bytes // max(1,per_row)))
    if per_row > scratch_budget_bytes:
        raise MemoryError('Even one actual attention row exceeds the explicit scratch budget')
    from .accel_backend import is_accel_device, memory_allocated, max_memory_allocated, supports_bmm_out_dtype, safe_index_select
    cuda_before = None
    if is_accel_device(query):
        cuda_before = memory_allocated(query.device)
    output = torch.zeros((qrows,len(heads),value_dim),device=query.device,dtype=torch.float32)
    lse = torch.full((qrows,len(heads)),-float('inf'),device=query.device,dtype=torch.float32)
    head_ids = _host_tensor(heads,device=query.device)
    q_heads = safe_index_select(query, 1, head_ids)
    observed_workspace = 0
    same_KV = (bank.keys is bank.values)
    for start in range(0,qrows,actual_tile):
        end=min(qrows,start+actual_tile)
        if bank.keys.shape[0] == 0 or slots_count == 0:continue
        indices=bank.indices[start:end].to(torch.long)
        valid=(indices>=0)&(indices<bank.keys.shape[0])
        slots=indices.clamp(0,bank.keys.shape[0]-1)
        keys=bank.keys[:,0][slots]
        values=keys if same_KV else bank.values[:,0][slots]
        selected_q=q_heads[start:end]
        tensorcore=(supports_bmm_out_dtype(query.device) and selected_q.dtype in (torch.float16,torch.bfloat16)
            and keys.dtype==selected_q.dtype)
        if tensorcore:
            logits=torch.bmm(selected_q,keys.transpose(1,2),out_dtype=torch.float32)*scale
        else:
            keys=keys.float();values=keys if same_KV else values.float();selected_q=selected_q.float()
            logits=torch.bmm(selected_q,keys.transpose(1,2))*scale
        logits=logits.masked_fill(~valid[:,None,:],-float('inf'))
        maximum=logits.max(-1).values
        safe=torch.where(torch.isfinite(maximum),maximum,torch.zeros_like(maximum))
        weights=torch.exp(logits-safe[...,None]);denominator=weights.sum(-1)
        if tensorcore and values.dtype in (torch.float16,torch.bfloat16):
            numerator=torch.bmm(weights.to(values.dtype),values,out_dtype=torch.float32)
        else:numerator=torch.bmm(weights,values.float())
        output[start:end]=numerator/denominator.clamp_min(torch.finfo(torch.float32).tiny)[...,None]
        lse[start:end]=torch.where(denominator>0,safe+denominator.log(),torch.full_like(denominator,-float('inf')))
        live=(indices,valid,slots,keys,values,selected_q,logits,maximum,safe,weights,denominator,numerator)
        observed_workspace=max(observed_workspace,sum({(t.untyped_storage().data_ptr(),t.device):t.untyped_storage().nbytes() for t in live}.values()))
        del live,indices,valid,slots,keys,values,selected_q,logits,maximum,safe,weights,denominator,numerator
    output_bytes=output.numel()*output.element_size()+lse.numel()*lse.element_size()
    cuda_peak = None
    if cuda_before is not None:
        cuda_peak=max(0,max_memory_allocated(query.device)-cuda_before)
    return output,lse,dict(
        backend='pytorch_exact_head_component',bank=bank.name,native_softmax_scale=float(scale),
        executed_query_heads=heads,kernel_query_heads=len(heads),padded_query_heads=0,
        query_rows=qrows,index_slots=slots_count,physical_KV_groups=1,
        row_tile=actual_tile,requested_row_tile=row_tile,scratch_budget_bytes=scratch_budget_bytes,
        conservative_explicit_workspace_bound_bytes=actual_tile*per_row,
        tracked_explicit_workspace_peak_bytes=observed_workspace,
        actual_GPU_tensor_allocator_peak_bytes_including_outputs=cuda_peak,
        actual_GPU_transient_tensor_peak_bytes=(None if cuda_peak is None else max(0,cuda_peak-output_bytes)),
        allocator_peak_scope='process_global_high_water_not_reset_by_operator',
        operator_synchronized_for_profiling=False,
        attention_arithmetic=('native_low_precision_bmm_FP32_accumulation' if locals().get('tensorcore',False) else 'FP32_bmm'),
        required_partial_output_bytes=output_bytes,persistent_page_bytes_in_workspace=0,
        sink_applied=False,lse_base='e',empty_bank_lse='-inf',
        shared_KV_not_replicated_per_Qhead=True)


def merge_partials(partials, *, sink=None):
    """Partials are (sink-free normalized context, natural logZ). Sink once.

    In contrast to native's empty-row +inf sentinel, this internal contract uses
    mathematical -inf logZ and zero output for an empty component.
    """
    import torch
    if not partials:
        raise ValueError('At least one actual bank partial required')
    shape = partials[0][0].shape
    for output, lse in partials:
        if output.shape != shape or lse.shape != shape[:-1]:
            raise ValueError('Component outputs must refer to identical query rows/heads')
    logs = torch.stack([lse.float() for _, lse in partials])
    native_lse_without_sink = torch.logsumexp(logs, 0)
    if sink is not None:
        if isinstance(sink, torch.Tensor) and sink.device == logs.device:
            sink = sink.to(dtype=logs.dtype)
        else:
            from .accel_backend import host_to_accel_tensor
            sink = host_to_accel_tensor(sink, device=logs.device, dtype=logs.dtype)
        if sink.ndim == 1:
            sink = sink[None, :].expand_as(logs[0])
        if sink.shape != logs[0].shape:
            raise ValueError('One sink score per actual query head required')
        logs = torch.cat((logs, sink[None]), 0)
    joint = torch.logsumexp(logs, 0)
    safe_joint = torch.where(torch.isfinite(joint), joint, torch.zeros_like(joint))
    result = torch.zeros_like(partials[0][0], dtype=torch.float32)
    for output, lse in partials:
        result += output.float() * torch.exp(lse.float() - safe_joint)[..., None]
    return result, native_lse_without_sink
