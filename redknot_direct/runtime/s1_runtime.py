"""Query-axis metadata compaction and packed Engram hidden-row gathering."""
from copy import copy
from .contract import require


def gather_packed_token_rows(hidden, ids, *, torch_module=None):
    """Copy data and packed SF token rows, preserving native padded SF ABI.

    SF has logical [tokens, packed_channels], token stride 1, and channel stride
    roundup(selected_tokens, 4) int32 elements (16-byte column alignment).
    Padding is zero-initialized and outputs do not alias either input.
    """
    if torch_module is None:
        import torch as torch_module
    t = torch_module
    require(isinstance(hidden, tuple) and len(hidden) == 2, "packed data/SF tuple required")
    data, sf = hidden
    require(
        isinstance(data, t.Tensor)
        and isinstance(sf, t.Tensor)
        and data.ndim == sf.ndim == 2
        and sf.shape[0] == data.shape[0]
        and sf.dtype == t.int32
        and sf.device == data.device
        and sf.shape[1] > 0
        and not data.requires_grad
        and not sf.requires_grad,
        "packed data/SF input geometry/dtype invalid",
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
    copied_data = data.index_select(0, ids)
    storage = t.zeros((sf.shape[1], (n + 3) // 4 * 4), dtype=t.int32, device=sf.device)
    copied_sf = storage[:, :n].transpose(0, 1)
    copied_sf.copy_(sf.index_select(0, ids))
    require(
        copied_data.dtype == data.dtype
        and copied_data.data_ptr() != data.data_ptr()
        and copied_sf.data_ptr() != sf.data_ptr()
        and copied_sf.stride(0) == 1
        and copied_sf.stride(1) == (n + 3) // 4 * 4,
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
    "kv_ca_index_offset_len",
    "klen",
)


def unwrap(value):
    return value.move() if callable(getattr(value, "move", None)) else value


def gather_hidden(value, rows, torch):
    value = unwrap(value)
    if not isinstance(value, tuple):
        return value.index_select(0, rows)
    if rows.numel():
        return gather_packed_token_rows(value, rows, torch_module=torch)
    data, sf = value
    # Zero logical rows still retain a nonzero aligned SF column stride for
    # the native zero-local-row EP dispatcher.
    storage = torch.zeros((sf.shape[1], 4), dtype=sf.dtype, device=sf.device)
    return data.index_select(0, rows), storage[:, :0].transpose(0, 1)


def compact_metadata(full, rows, cu_seqlens_q):
    """Gather query vectors only. Compression/store/load key axes stay full."""
    require(full.is_prompt is True and full.num_reqs == 1, "direct prefill requires one prompt in CP1")
    out = copy(full)
    out.total_q = rows.numel()
    out.cu_seqlens_q = cu_seqlens_q
    for name in QUERY_FIELDS:
        value = getattr(full, name, None)
        if value is not None:
            require(value.shape[0] == full.total_q, "query field has foreign row layout: " + name)
            setattr(out, name, value.index_select(0, rows))
    for name in QUERY_MAPS:
        values = getattr(full, name, None)
        if values is not None:
            setattr(out, name, {key: value.index_select(0, rows) for key, value in values.items()})
    # Direct prefill supplies an explicit local-window matrix on its own KV bank;
    # contiguous-query pivots must never be expanded for sparse rows.
    out.kv_swa_full_index = None
    out.kv_swa_full_index_pivots = None
    out.flash_mla_sched_meta_dict = None
    out.mlp_relu_schedule_metadata = None
    out.s1_compact_query_view = True
    out.s1_full_key_metadata = full
    return out
