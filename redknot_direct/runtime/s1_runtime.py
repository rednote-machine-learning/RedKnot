"""Query-axis metadata compaction and packed Engram hidden-row gathering."""
from copy import copy
from ..device_backend import fp8_sf_dtype, is_npu, sf_column_stride
from .contract import require


def _index_select_rows(tensor, ids, t, dim=0):
    # Fast-path broadcast/expanded dimension (stride==0): zero copy and avoids aclnn quirks.
    if tensor.ndim > dim and tensor.stride(dim) == 0:
        shape = list(tensor.shape)
        shape[dim] = ids.numel()
        sl = [slice(None)] * tensor.ndim
        sl[dim] = slice(0, 1)
        return tensor[tuple(sl)].expand(*shape)
    # Ascend aclnnIndexSelect rejects:
    #  1) non-zero storage_offset views into shared metadata arenas (EZ9999);
    #  2) 1-byte float8 dtypes directly (use zero-copy uint8 view).
    if tensor.storage_offset() != 0 and is_npu(t):
        tensor = tensor.clone()
    if tensor.element_size() == 1 and tensor.dtype not in (t.uint8, t.int8, t.bool):
        return tensor.view(t.uint8).index_select(dim, ids).view(tensor.dtype)
    return tensor.index_select(dim, ids)


def normalize_metadata_views(full, torch_module=None):
    """Clone any non-zero storage_offset query views once on Ascend NPU to avoid per-layer copies."""
    if torch_module is None:
        import torch as torch_module
    if not is_npu(torch_module):
        return full
    for name in (*QUERY_FIELDS, "input_ids"):
        value = getattr(full, name, None)
        if isinstance(value, torch_module.Tensor) and value.storage_offset() != 0:
            setattr(full, name, value.clone())
    for name in QUERY_MAPS:
        values = getattr(full, name, None)
        if values is not None:
            fixed = {
                k: (v.clone() if isinstance(v, torch_module.Tensor) and v.storage_offset() != 0 else v)
                for k, v in values.items()
            }
            setattr(full, name, fixed)
    return full


def gather_packed_token_rows(hidden, ids, *, torch_module=None, sf_dtype=None, align_bytes=None):
    """Copy data and packed SF token rows, preserving native padded SF ABI.

    SF has logical [tokens, packed_channels], token stride 1, and platform-native
    packed dtype (`int32` with 16-byte TMA alignment on CUDA; `int16` on Ascend NPU).
    Padding is zero-initialized and outputs do not alias either input.
    """
    if torch_module is None:
        import torch as torch_module
    t = torch_module
    require(isinstance(hidden, tuple) and len(hidden) == 2, "packed data/SF tuple required")
    data, sf = hidden
    expected_sf_dtype = sf_dtype if sf_dtype is not None else fp8_sf_dtype(t)
    require(
        isinstance(data, t.Tensor)
        and isinstance(sf, t.Tensor)
        and data.ndim == sf.ndim == 2
        and sf.shape[0] == data.shape[0]
        and sf.dtype == expected_sf_dtype
        and sf.device == data.device
        and sf.shape[1] > 0
        and not data.requires_grad
        and not sf.requires_grad,
        f"packed data/SF input geometry/dtype invalid (got {getattr(sf, 'dtype', None)}, expected {expected_sf_dtype})",
    )
    require(
        isinstance(ids, t.Tensor)
        and ids.ndim == 1
        and ids.dtype == t.int64
        and ids.device == data.device
        and ids.numel() > 0,
        "nonempty same-device token IDs required",
    )
    n = ids.numel()
    col_stride = sf_column_stride(n, sf.dtype, align_bytes=align_bytes)
    copied_data = _index_select_rows(data, ids, t)
    if copied_data.data_ptr() == data.data_ptr():
        copied_data = copied_data.clone()
    storage = t.zeros((sf.shape[1], col_stride), dtype=sf.dtype, device=sf.device)
    copied_sf = storage[:, :n].transpose(0, 1)
    copied_sf.copy_(_index_select_rows(sf, ids, t))
    require(
        copied_data.dtype == data.dtype
        and copied_data.data_ptr() != data.data_ptr()
        and copied_sf.data_ptr() != sf.data_ptr()
        and copied_sf.stride(0) == 1
        and copied_sf.stride(1) == col_stride,
        "packed gather ownership/layout invariant failed",
    )
    return copied_data, copied_sf


QUERY_FIELDS = (
    "positions",
    "valid_token_mask",
    "gate_force_random",
    "images_seq_mask",
    "ngram_token_ids",
    "slot_mapping_store_swa",
    "query_indices",
    "context_lens",
)

QUERY_MAPS = (
    "ks",
    "ke",
    "kv_ca_index",
    "kv_ca_index_len",
    "kv_ca_len",
    "kv_ca_index_offset_len",
    "klen",
)


def unwrap(value):
    return value.move() if callable(getattr(value, "move", None)) else value


def gather_hidden(value, rows, torch, *, sf_dtype=None, align_bytes=None):
    value = unwrap(value)
    if not isinstance(value, tuple):
        return _index_select_rows(value, rows, torch)
    if rows.numel():
        return gather_packed_token_rows(
            value, rows, torch_module=torch, sf_dtype=sf_dtype, align_bytes=align_bytes
        )
    data, sf = value
    # Zero logical rows still retain a nonzero aligned SF column stride for
    # the native zero-local-row EP dispatcher.
    col_stride = sf_column_stride(0, sf.dtype, align_bytes=align_bytes)
    storage = torch.zeros((sf.shape[1], col_stride), dtype=sf.dtype, device=sf.device)
    return _index_select_rows(data, rows, torch), storage[:, :0].transpose(0, 1)


def compact_metadata(full, rows, cu_seqlens_q):
    """Gather query vectors only. Compression/store/load key axes stay full."""
    import torch

    require(full.is_prompt is True and full.num_reqs == 1, "direct prefill requires one prompt in CP1")
    out = copy(full)
    out.total_q = rows.numel()
    out.cu_seqlens_q = cu_seqlens_q
    for name in QUERY_FIELDS:
        value = getattr(full, name, None)
        if value is not None:
            require(value.shape[0] == full.total_q, "query field has foreign row layout: " + name)
            try:
                setattr(out, name, _index_select_rows(value, rows, torch))
            except Exception as exc:
                raise RuntimeError(
                    f"compact_metadata failed on field={name} shape={tuple(value.shape)} "
                    f"dtype={value.dtype} stride={value.stride()} offset={value.storage_offset()}"
                ) from exc
    for name in QUERY_MAPS:
        values = getattr(full, name, None)
        if values is not None:
            setattr(out, name, {key: _index_select_rows(value, rows, torch) for key, value in values.items()})
    # Direct prefill supplies an explicit local-window matrix on its own KV bank;
    # contiguous-query pivots must never be expanded for sparse rows.
    out.kv_swa_full_index = None
    out.kv_swa_full_index_pivots = None
    out.flash_mla_sched_meta_dict = None
    out.mlp_relu_schedule_metadata = None
    out.s1_compact_query_view = True
    out.s1_full_key_metadata = full
    return out
