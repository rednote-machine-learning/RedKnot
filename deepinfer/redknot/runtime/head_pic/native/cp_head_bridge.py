"""Bridge native token-mirror CP layouts to actual attention-head TP.

The native engine remains responsible for Q projection, causal KV indices and
one post-attention inverse RoPE/Wv. This module gathers actual Q bytes, restores
original varlen row order, and returns the computed context to each native CP
shard. It performs no model/reference forward or tensor-value comparison.
"""
from dataclasses import dataclass
import time


@dataclass(frozen=True)
class NativeCPLayout:
    total_q: int
    local_rows: int
    rank: int
    world_size: int
    local_original_rows: object
    reverse_index: object
    group: object
    evidence_ref: str
    layout_compress_ratio: int = 1
    padded_local_width: int = 0


@dataclass(frozen=True)
class GatheredCPQueries:
    full_q: object
    layout: NativeCPLayout
    receipt: dict


def _context(context):
    if (not isinstance(context, dict) or any(not isinstance(context.get(k), str)
            or not context[k] for k in ('request_uid', 'native_request_id', 'head_request_digest'))):
        raise ValueError('Actual request/native identity and bound envelope digest required')
    return dict(context)


def prepare_native_cp_layout(metadata, *, group, evidence_ref):
    """Prepare once per native prefill, using its authoritative mirror indices.

    The source contract is InputMetadata.prepare_for_mirror_cp: mirror_cp_index
    maps local padded rows to original varlen rows; reverse_index maps original
    varlen rows into the rank-concatenated mirror. Native CP has equal padded
    local row counts. No additional index/Q all-gather or numerical check runs.
    """
    import torch
    import torch.distributed as dist
    if not dist.is_initialized():
        raise ValueError('An actual initialized native CP process group is required')
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    if size < 2 or not isinstance(evidence_ref, str) or not evidence_ref:
        raise ValueError('Actual CP2+ and authoritative native metadata evidence required')
    total, rows = getattr(metadata, 'total_q', None), getattr(metadata, 'cp_mirror_len', None)
    index, reverse = getattr(metadata, 'mirror_cp_index', None), getattr(metadata, 'mirror_cp_reverse_index', None)
    if (type(total) is not int or total <= 0 or type(rows) is not int or rows <= 0
            or total > rows * size
            or not isinstance(index, torch.Tensor) or not isinstance(reverse, torch.Tensor)
            or index.ndim != 1 or index.numel() != rows
            or reverse.ndim != 1 or reverse.numel() != total
            or index.dtype not in (torch.int32, torch.int64)
            or reverse.dtype not in (torch.int32, torch.int64)
            or index.device != reverse.device):
        raise ValueError('Native CP mirror metadata geometry is incomplete')
    ratio = int(getattr(metadata, 'cp_layout_compress_ratio', 1) or 1)
    if ratio < 1:
        raise ValueError('Native CP mirror layout_compress_ratio must be >= 1')
    padded_w = int(getattr(metadata, "_redknot_padded_local_width", 0) or 0)
    return NativeCPLayout(total, rows, rank, size, index, reverse, group, evidence_ref,
                          layout_compress_ratio=ratio, padded_local_width=padded_w)


def gather_native_cp_queries(local_q, layout, *, request_context=None,
                             batch_context=None, batch_members=()):
    """All-gather real Q bytes, then restore original varlen order once.

    Byte transport preserves BF16/FP16/FP8 bit patterns and does not require a
    distributed backend's support for every native query dtype. The gather
    buffer and original-order Q are transient workspace, not cached KV pages.
    """
    import torch
    import torch.distributed as dist
    if batch_context is None:
        context = _context(request_context)
        if batch_members:
            raise ValueError('Batch members require a real native batch context')
        members = ()
    else:
        if (request_context is not None or not isinstance(batch_context, dict)
                or any(not isinstance(batch_context.get(k), str) or not batch_context[k]
                       for k in ('batch_uid', 'native_step_id', 'evidence_ref'))):
            raise ValueError('Use one native transport batch context, separately from logical requests')
        context = None
        members = tuple(dict(m) for m in batch_members)
        identities = set()
        spans = []
        for member in members:
            a,z = member.get('native_rows', (None,None))
            identity = member.get('request_uid'),member.get('native_request_id')
            if (any(not isinstance(v,str) or not v for v in identity)
                    or identity in identities or type(a) is not int or type(z) is not int
                    or not 0<=a<z<=layout.total_q or type(member.get('input_start')) is not int
                    or member['input_start']<0):
                raise ValueError('Exact logical request membership and native query ranges required')
            identities.add(identity);spans.append((a,z))
        ordered = sorted(spans)
        if not members or any(a[1]>b[0] for a,b in zip(ordered,ordered[1:])):
            raise ValueError('Native batch members must have distinct query row ranges')
    if (not isinstance(layout, NativeCPLayout)
            or not isinstance(local_q, torch.Tensor) or local_q.ndim != 3
            or local_q.shape[0] != layout.local_rows
            or local_q.device != layout.local_original_rows.device
            or dist.get_rank(layout.group) != layout.rank
            or dist.get_world_size(layout.group) != layout.world_size):
        raise ValueError('Actual local native Q does not match the CP row layout')
    begun = time.perf_counter()
    contiguous = local_q.contiguous()
    wire = contiguous.view(torch.uint8).reshape(-1)
    gathered = torch.empty(wire.numel()*layout.world_size, dtype=torch.uint8, device=wire.device)
    dist.all_gather_into_tensor(gathered, wire, group=layout.group)
    mirror = gathered.view(local_q.dtype).view(layout.world_size*layout.local_rows,
                                               *local_q.shape[1:])
    from .accel_backend import safe_index_select
    full = safe_index_select(mirror, 0, layout.reverse_index)
    from .accel_backend import is_accel_device
    receipt = dict(schema='actual-native-CP-query-gather-v1',
        request_context=context, actual_CP_query_all_gather=True,
        cp_rank=layout.rank, world_size=layout.world_size,
        process_group_backend=str(dist.get_backend(layout.group)),
        actual_GPU_execution=is_accel_device(local_q),
        native_metadata_evidence=layout.evidence_ref,
        native_local_query_shape=list(local_q.shape), full_query_shape=list(full.shape),
        query_dtype=str(local_q.dtype), wire_dtype='torch.uint8',
        local_query_payload_bytes=wire.numel(), gather_buffer_bytes=gathered.numel(),
        reordered_query_bytes=full.numel()*full.element_size(),
        contiguous_input_copy_bytes=0 if contiguous.data_ptr()==local_q.data_ptr() else wire.numel(),
        dispatch_wall_s=time.perf_counter()-begun,
        dispatch_wall_is_not_GPU_elapsed=True,
        numerical_reference_model_passes=0, LLM_requests=0)
    if batch_context is not None:
        receipt['batch_context']=dict(batch_context)
        receipt['batch_members']=members
    return GatheredCPQueries(full, layout, receipt)


def bind_cp_query_spans(gathered, spans, *, request_context):
    """Bind native varlen slices to absolute request/layer/span TP work keys.

    spans is an iterable of (key, native_row_start, native_row_end), where key is
    (layer, absolute_input_start, absolute_input_end). The native adapter owns
    request CU-seqlens/chunk offsets; this bridge never guesses them from text.
    """
    context = _context(request_context)
    member = None
    if gathered.receipt.get('batch_context') is not None:
        matches=[m for m in gathered.receipt['batch_members']
                 if (m['request_uid'],m['native_request_id']) ==
                    (context['request_uid'],context['native_request_id'])]
        if len(matches)!=1:
            raise ValueError('Logical request is not a member of this native query batch')
        member=matches[0]
    elif context != gathered.receipt['request_context']:
        raise ValueError('CP queries belong to another request or head envelope')
    queries, geometry = {}, []
    for key, start, end in spans:
        key = tuple(key)
        if (len(key)!=3 or any(type(v) is not int for v in key)
                or key[0]<0 or not 0<=key[1]<key[2]
                or type(start) is not int or type(end) is not int
                or not 0<=start<end<=gathered.layout.total_q
                or end-start!=key[2]-key[1] or key in queries):
            raise ValueError('Exact native varlen-to-request query span binding required')
        if member is not None:
            lo,hi=member['native_rows']
            if not lo<=start<end<=hi or key[1]!=member['input_start']+start-lo:
                raise ValueError('Head query span crosses its actual native request membership')
        q = gathered.full_q[start:end]
        queries[key] = q
        geometry.append(dict(key=list(key), native_rows=[start,end], shape=list(q.shape), dtype=str(q.dtype)))
    if not queries:
        raise ValueError('At least one actual request query span required')
    receipt = dict(gathered.receipt, request_context=context, bound_query_geometry=geometry)
    if member is not None:
        receipt['bound_batch_member']=member
    return queries, receipt


def restore_native_cp_rows(full_tensor, gathered):
    """Return original-order context/LSE to this rank's native padded CP rows."""
    import torch
    layout = gathered.layout
    if (not isinstance(full_tensor, torch.Tensor) or full_tensor.ndim < 1
            or full_tensor.shape[0] != layout.total_q
            or full_tensor.device != layout.local_original_rows.device):
        raise ValueError('The full context must cover the native original varlen rows')
    index = layout.local_original_rows
    from .accel_backend import safe_index_select, safe_masked_fill_
    result = safe_index_select(full_tensor, 0, index.clamp(min=0))
    valid = index != -1
    safe_masked_fill_(result, ~valid.view(layout.local_rows, *([1]*(result.ndim-1))), 0)
    return result
