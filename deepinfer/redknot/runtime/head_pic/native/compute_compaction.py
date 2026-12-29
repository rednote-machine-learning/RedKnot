"""Physical decoder-row compaction for event-qualified complete PIC.

This module does not decide that a KV-only hit can skip decoder computation.
The caller supplies completed-source, complete-deep-state material receipts.
It then removes the approved rows from actual hidden/SF/mHC tensors, transports
only the surviving rows, and preserves the original full key/compression axes.
No model, reference inference, CUDA work, or Torch import occurs on import.
"""
from __future__ import annotations

from copy import copy
from dataclasses import asdict, dataclass
import array
import hashlib
import json
import time

LAZY_FIELDS = ("residual", "post_layer_mix", "comb_res_mix", "pre_layer_mix")
# These axes follow the audited InputMetadataV4.prepare_for_mirror_cp ABI.
CP_QUERY_FIELDS = ("ngram_token_ids", "gate_force_random_cp", "images_seq_mask",
                   "kv_swa_full_index")
ORIGINAL_QUERY_FIELDS = ("gate_force_random", "slot_mapping_store_swa", "query_indices",
                         "context_lens", "kv_swa_full_index_pivots")
CP_QUERY_MAPS = ("ks", "ke", "kv_ca_index", "kv_ca_index_len", "klen")
ORIGINAL_QUERY_MAPS = ("kv_ca_index_offset_len",)
FULL_KEY_FIELDS = ("input_ids", "cu_seqlens_k", "positions_c", "slot_mapping_store_ca",
                   "state_block_idx", "cu_compressed_seqlens_q", "load_segments_swa",
                   "total_k_swa", "load_segments_ca", "total_k_compressed",
                   "compressed_batch_mapping", "block_tables")
MIRROR_SOURCE_REF = "InputMetadata.prepare_for_mirror_cp/per-sequence-zigzag-native-ABI"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


class CompactionContractMismatchError(ValueError):
    """Raised synchronously across all CP ranks when physical tensor manifests differ."""
    pass


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class RequestRows:
    request_uid: str
    native_request_id: str
    native_start: int
    native_end: int
    q_start: int
    q_end: int
    selected_start: int
    selected_end: int


@dataclass(frozen=True)
class FullComputePlan:
    total_original_rows: int
    selected_original_rows: tuple
    selected_positions: tuple
    cu_seqlens_q: tuple
    requests: tuple
    materials: tuple
    sampler_original_rows: tuple
    sampler_compact_rows: tuple
    first_layer: int
    last_layer: int
    digest: str

    @property
    def total_selected_rows(self):
        return len(self.selected_original_rows)

    @property
    def skipped_rows(self):
        return self.total_original_rows - self.total_selected_rows

    def receipt(self):
        return dict(schema="event-qualified-physical-query-plan-v1", **asdict(self),
                    total_selected_rows=self.total_selected_rows, skipped_rows=self.skipped_rows,
                    text_matching_used_for_qualification=False)


@dataclass(frozen=True)
class CompactionCPLayout:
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
class CompactDecoderState:
    hidden: object
    lazy: object
    cross: object
    metadata: object
    plan: FullComputePlan
    layout: CompactionCPLayout
    receipt: dict
    transport: object = None
    extra_tensors: dict = None


def prepare_full_compute_plan(full_metadata, frames, reusable_documents, *, first_layer,
                              last_layer, sampler_rows=(), retained_tail_tokens=128,
                              native_tail_tokens=128, retained_head_tokens=0,
                              extra_keep_rows=()):
    """Bind completed workflow materials to this actual batch's original rows.

    A material record is a *complete-computation* capability produced by the
    registry, not an ordinary SWA-page hit. Required fields are request_uid,
    native_request_id, input_start/end, mechanism_material_key, material_version,
    source_event_ref, completion_event_ref, state_receipt_ref, and
    state_first_layer/state_last_layer. ``retained_tail_tokens`` is a correction
    policy, never a minimum material length or a text matching threshold.
    """
    _require(getattr(full_metadata, "is_prompt", None) is True,
             "Decoder compaction is a prefill operation")
    total = getattr(full_metadata, "total_q", None)
    _require(type(total) is int and total > 0 and type(first_layer) is int
             and type(last_layer) is int and 0 <= first_layer <= last_layer
             and type(retained_head_tokens) is int and retained_head_tokens >= 0
             and type(retained_tail_tokens) is int and retained_tail_tokens >= 0
             and type(native_tail_tokens) is int and native_tail_tokens >= 0,
             "Actual positive row count and explicit decoder layer range required")
    frames = tuple(frames)
    by_identity, geometry, absolute = {}, [], [None] * total
    cursor = 0
    for frame in frames:
        uid, rid = frame.get("request_uid"), frame.get("native_request_id")
        a, z = frame.get("native_rows", (None, None))
        start, end = frame.get("q_start"), frame.get("q_end")
        _require(frame.get("is_prompt", True) is True and isinstance(uid, str) and uid
                 and isinstance(rid, str) and rid and (uid, rid) not in by_identity
                 and type(a) is type(z) is type(start) is type(end) is int
                 and a == cursor and a < z <= total and 0 <= start < end
                 and z-a == end-start,
                 "Frames must exactly cover original varlen rows in real request order")
        by_identity[uid, rid] = frame
        geometry.append((frame, a, z, start, end))
        absolute[a:z] = range(start, end)
        cursor = z
    _require(frames and cursor == total and getattr(full_metadata, "num_reqs", len(frames)) == len(frames),
             "Every real request, including zero-hit requests, must be in the plan")
    keep = [True] * total
    materials, claimed = [], set()
    for raw in reusable_documents:
        material = {k: v for k, v in raw.items() if k not in ("_token_ids", "_token_ids_u32", "_token_ids_sha256_verified", "_verified_donor_slice")}
        identity = material.get("request_uid"), material.get("native_request_id")
        _require(identity in by_identity, "A reusable material must name an actual receiver request")
        frame = by_identity[identity]
        required = ("mechanism_material_key", "material_version", "source_event_ref",
                    "completion_event_ref", "state_receipt_ref")
        _require(all(isinstance(material.get(k), str) and material[k] for k in required),
                 "Complete-deep-state and completed-source event receipts are required")
        lo, hi = material.get("state_first_layer"), material.get("state_last_layer")
        _require(type(lo) is type(hi) is int and lo <= first_layer <= last_layer <= hi,
                 "A SWA-only or partial-layer cache cannot qualify whole decoder-row skipping")
        start, end = material.get("input_start"), material.get("input_end")
        _require(type(start) is type(end) is int and 0 <= start < end,
                 "Material range must be an actual absolute input range")
        head = material.get("retained_head_tokens", retained_head_tokens)
        _require(type(head) is int and head >= 0, "Explicit nonnegative correction head required")
        tail = material.get("retained_tail_tokens", retained_tail_tokens)
        _require(type(tail) is int and tail >= 0, "Explicit nonnegative correction tail required")
        # Retain the leading boundary (covering the SWA window straddling a new
        # preceding prefix) and trailing tail of the material itself across chunks.
        eff_head = head if (start > 0 or int(material.get("material_start", 0) or 0) > 0) else 0
        a, z = frame["native_rows"]
        skip_start = max(start + eff_head, frame["q_start"])
        skip_end = min(end - tail, frame["q_end"])
        skipped_range = None
        if skip_start < skip_end:
            sa = a + skip_start - frame["q_start"]
            sz = a + skip_end - frame["q_start"]
            _require(all(keep[sa:sz]), "Overlapping material capabilities must be unioned by the registry")
            keep[sa:sz] = [False] * (sz - sa)
            skipped_range = (sa, sz)
        materials.append(dict(material, retained_head_tokens=eff_head, retained_tail_tokens=tail,
                              skip_input_start=skip_start, skip_input_end=max(skip_start, skip_end),
                              _skipped_range=skipped_range))
    sampler = set(sampler_rows)
    _require(all(type(row) is int and 0 <= row < total for row in sampler),
             "Sampler rows must use original native varlen coordinates")
    for frame, a, z, _, _ in geometry:
        # Retain the last current row for each real request. A native sampler
        # can additionally supply its exact original row slots explicitly.
        sampler.add(z-1)
        # DFlash/native decode rings consume the real last window even when a
        # prefill chunk ends inside a reusable material. Keep these real rows;
        # expansion later only restores output slots, not missing features.
        for row in range(max(a, z-native_tail_tokens), z):
            keep[row] = True
        for row in frame.get("sampler_rows", ()):
            _require(type(row) is int and a <= row < z, "Sampler row belongs to another request")
            sampler.add(row)
    for row in sampler:
        keep[row] = True
    if extra_keep_rows:
        for row in extra_keep_rows:
            _require(type(row) is int and 0 <= row < total,
                     "Selective interior keep row must use original native varlen coordinates")
            keep[row] = True
    final_materials = []
    digest_materials = []
    for m in materials:
        sr = m.pop("_skipped_range", None)
        if sr is not None:
            sa, sz = sr
            sk_rows = tuple(i for i in range(sa, sz) if not keep[i])
        else:
            sk_rows = ()
        fm = dict(m, skipped_original_rows=sk_rows, native_tail_tokens=native_tail_tokens)
        final_materials.append(fm)
        digest_materials.append({k: v for k, v in fm.items() if k != "skipped_original_rows"})
    materials = final_materials
    selected = tuple(i for i, value in enumerate(keep) if value)
    inverse = {old: new for new, old in enumerate(selected)}
    requests, cu, selected_cursor = [], [0], 0
    for frame, a, z, start, end in geometry:
        count = sum(keep[a:z])
        requests.append(RequestRows(frame["request_uid"], frame["native_request_id"], a, z,
                                    start, end, selected_cursor, selected_cursor+count))
        selected_cursor += count
        cu.append(selected_cursor)
    sample_old = tuple(sorted(sampler))
    selected_pos = tuple(absolute[i] for i in selected)
    sample_compact = tuple(inverse[i] for i in sample_old)
    payload = dict(total_original_rows=total, selected_original_rows=selected,
                   selected_positions=selected_pos, cu_seqlens_q=tuple(cu),
                   requests=tuple(requests), materials=tuple(materials),
                   sampler_original_rows=sample_old,
                   sampler_compact_rows=sample_compact,
                   first_layer=first_layer, last_layer=last_layer)
    # Fast exact deterministic digest without JSON-serializing 70K+ integer tuples.
    h = hashlib.sha256()
    h.update(json.dumps(dict(
        total_original_rows=total, cu_seqlens_q=cu,
        requests=[asdict(r) for r in requests], materials=digest_materials,
        sampler_original_rows=sample_old, sampler_compact_rows=sample_compact,
        first_layer=first_layer, last_layer=last_layer,
    ), sort_keys=True, separators=(",", ":")).encode())
    h.update(b"|sel|")
    h.update(array.array("I", selected).tobytes())
    h.update(b"|pos|")
    h.update(array.array("I", selected_pos).tobytes())
    return FullComputePlan(**payload, digest=h.hexdigest())



def _host_tensor(data, *, device, dtype=None):
    from .accel_backend import host_to_accel_tensor
    return host_to_accel_tensor(data, device=device, dtype=dtype)


def _check_device(condition, message):
    """The scheduler owns sizes; GPU/NPU values can only validate this geometry."""
    from .accel_backend import assert_device_true
    assert_device_true(condition, message)


def _npu_fast_skip_asserts(tensor) -> bool:
    import os
    from .accel_backend import is_npu_device
    if not is_npu_device(tensor):
        return False
    return os.environ.get("REDKNOT_DEBUG_DEVICE_ASSERTS", "0").strip().lower() not in ("1", "true", "yes")


def _check_vector(actual, expected, message):
    import torch
    _require(isinstance(actual, torch.Tensor) and actual.ndim == 1
             and actual.numel() == len(expected) and actual.dtype in (torch.int32, torch.int64), message)
    if _npu_fast_skip_asserts(actual):
        return
    wanted = _host_tensor(expected, dtype=actual.dtype, device=actual.device)
    _check_device((actual == wanted).all(), message)


from functools import lru_cache


_DEFAULT_ASCEND_COMPACT_BUCKETS = (64, 128, 256, 384, 512, 768, 1024)


def _bucket_compact_local_width(local_width: int) -> int:
    """Snap compact per-rank local_rows to a coarse Ascend DeepGEMM JIT bucket.

    On Huawei Ascend 950DT, DeepGEMM-Ascend (bisheng deep-jit) compiles a separate
    ~4.2s C++ kernel for every distinct M=local_rows and executes aligned powers of
    64 much faster than irregular widths. Padding trailing CP slots with -1
    preserves exact token semantics while collapsing JIT shapes to <=5 buckets.
    """
    import os
    if local_width <= 0:
        return local_width
    force = os.environ.get("REDKNOT_FORCE_COMPACT_BUCKETS", "").strip().lower() in ("1", "true", "yes")
    if not force:
        from .accel_backend import is_npu_env
        if not is_npu_env():
            return local_width
    raw_spec = os.environ.get("REDKNOT_ASCEND_COMPACT_BUCKETS", "").strip().lower()
    if raw_spec in ("0", "off", "false", "none"):
        return local_width
    if raw_spec:
        buckets = tuple(sorted({int(x) for x in raw_spec.split(",") if x.strip() and int(x) > 0}))
    else:
        buckets = _DEFAULT_ASCEND_COMPACT_BUCKETS
    for b in buckets:
        if local_width <= b:
            return b
    step = 256
    return ((local_width + step - 1) // step) * step


@lru_cache(maxsize=64)
def _mirror_geometry(cu, world, q_starts=None, layout_compress_ratio=1, min_local_width=0):
    """InputMetadata per-sequence mirror: two blocks per rank, with native -1 tail padding.

    Supports both standard layout (layout_compress_ratio=1) and DeepInfer C2
    group-aligned CP mirror layout (layout_compress_ratio>1, matching
    prepare_cp_mirror_ref), plus optional min_local_width tail -1 bucketing.
    """
    _require(world > 0 and len(cu) >= 2 and cu[0] == 0 and all(b >= a for a, b in zip(cu, cu[1:])),
             "Invalid scheduler batch row offsets")
    _require(type(layout_compress_ratio) is int and layout_compress_ratio >= 1,
             "Invalid CP layout_compress_ratio")
    _require(type(min_local_width) is int and min_local_width >= 0,
             "Invalid CP min_local_width")
    if world == 1:
        ids = tuple(range(cu[-1]))
        return (ids,), ids
    if layout_compress_ratio == 1:
        by_peer = [[] for _ in range(world)]
        reverse = [-1] * cu[-1]
        widths = [(b - a + 2 * world - 1) // (2 * world) for a, b in zip(cu, cu[1:])]
        local_width = max(2 * sum(widths), min_local_width)
        for a, b, width in zip(cu, cu[1:], widths):
            for peer, local in enumerate(by_peer):
                for block in (peer, 2 * world - 1 - peer):
                    for row in range(a + block * width, a + (block + 1) * width):
                        if row < b:
                            reverse[row] = peer * local_width + len(local)
                            local.append(row)
                        else:
                            local.append(-1)
        if min_local_width:
            for local in by_peer:
                if len(local) < local_width:
                    local.extend([-1] * (local_width - len(local)))
        return tuple(tuple(rows) for rows in by_peer), tuple(reverse)
    ratio = layout_compress_ratio
    cached_all = (0,) * (len(cu) - 1) if q_starts is None else tuple(q_starts)
    _require(len(cached_all) == len(cu) - 1, "q_starts must match scheduler batch requests")
    seq_lens = [b - a for a, b in zip(cu, cu[1:])]
    ps_all = [
        ratio * ((((sq + (cached % ratio) + ratio - 1) // ratio) + 2 * world - 1) // (2 * world))
        if sq else 0
        for sq, cached in zip(seq_lens, cached_all)
    ]
    local_width = max(2 * sum(ps_all), min_local_width)
    by_peer = [[] for _ in range(world)]
    reverse = [-1] * cu[-1]
    for a, b, sq, cached, ps in zip(cu, cu[1:], seq_lens, cached_all, ps_all):
        sk = cached + sq
        groups = list(range(cached // ratio, (sk + ratio - 1) // ratio)) if sq else []
        bounds = [(blk * len(groups) + 2 * world - 1) // (2 * world) for blk in range(2 * world + 1)]
        for peer, local in enumerate(by_peer):
            for block in (peer, 2 * world - 1 - peer):
                local_indices = [
                    ratio * g + member - cached
                    for g in groups[bounds[block] : bounds[block + 1]]
                    for member in range(ratio)
                ]
                if len(local_indices) < ps:
                    local_indices.extend([-1] * (ps - len(local_indices)))
                for local_idx in local_indices:
                    if 0 <= local_idx < sq:
                        row = a + local_idx
                        reverse[row] = peer * local_width + len(local)
                        local.append(row)
                    else:
                        local.append(-1)
    if min_local_width:
        for local in by_peer:
            if len(local) < local_width:
                local.extend([-1] * (local_width - len(local)))
    return tuple(tuple(rows) for rows in by_peer), tuple(reverse)


def _check_layout(layout, local, reverse):
    _check_vector(layout.local_original_rows, local, "Actual native CP row ownership disagrees with scheduler geometry")
    if reverse is not None:
        _check_vector(layout.reverse_index, reverse, "Actual native CP reverse owners disagree with scheduler geometry")


def _native_cu(plan):
    return (0, *(request.native_end for request in plan.requests))


def make_compact_cp_layout(plan, *, world_size, rank, device, group=None):
    """Apply the native per-sequence zigzag definition to selected query rows.

    This reconstructs only CP ownership. Sparse-query key visibility is selected
    from the original native fields; it is NEVER recomputed using compact row
    ordinals, which would change absolute causal/compression coordinates.
    """
    import torch
    _require(isinstance(plan, FullComputePlan) and type(world_size) is type(rank) is int
             and world_size >= 1 and 0 <= rank < world_size, "Actual CP group geometry required")
    peers, reverse = _mirror_geometry(plan.cu_seqlens_q, world_size)
    raw_width = len(peers[rank])
    padded_width = _bucket_compact_local_width(raw_width) if world_size > 1 else raw_width
    if padded_width > raw_width:
        peers, reverse = _mirror_geometry(plan.cu_seqlens_q, world_size, min_local_width=padded_width)
    else:
        padded_width = 0
    local = peers[rank]
    return CompactionCPLayout(plan.total_selected_rows, len(local), rank, world_size,
                              _host_tensor(local, dtype=torch.long, device=device),
                              _host_tensor(reverse, dtype=torch.long, device=device), group, MIRROR_SOURCE_REF,
                              padded_local_width=padded_width)


def _source_layout(metadata, plan, hidden, source_layout, group):
    import torch
    import torch.distributed as dist
    if source_layout is not None:
        return source_layout
    device = hidden[0].device if isinstance(hidden, tuple) else hidden.device
    index = getattr(metadata, "mirror_cp_index", None)
    if index is None:
        ids = torch.arange(plan.total_original_rows, dtype=torch.int64, device=device)
        return CompactionCPLayout(plan.total_original_rows, len(ids), 0, 1, ids, ids, group,
                                  "native-CP1-original-query-layout")
    _require(dist.is_initialized(), "Existing CP-mirror tensors require their actual initialized process group")
    ratio = int(getattr(metadata, "cp_layout_compress_ratio", 1) or 1)
    padded_w = int(getattr(metadata, "_redknot_padded_local_width", 0) or 0)
    return CompactionCPLayout(plan.total_original_rows, len(index), dist.get_rank(group),
                              dist.get_world_size(group), index, metadata.mirror_cp_reverse_index,
                              group, "actual-InputMetadata.mirror_cp_index",
                              layout_compress_ratio=ratio, padded_local_width=padded_w)


def _zero_padded_index(value, ids):
    import torch
    from .accel_backend import safe_index_select, safe_masked_fill_
    _require(value.ndim > 0, "Query tensor needs a row axis")
    if not value.shape[0]:
        _check_device((ids < 0).all(), "Nonempty target from empty source")
        return value.new_zeros((len(ids), *value.shape[1:]))
    result = safe_index_select(value, 0, ids.clamp(min=0).to(torch.long))
    safe_masked_fill_(result, (ids < 0).view(len(ids), *([1]*(result.ndim-1))), 0)
    return result


class _SelectedTransport:
    """One actual source selection/map shared by hidden, SF, mHC and queries."""
    def __init__(self, plan, source, target, group, *, source_cu=None, target_host=None):
        import torch
        import torch.distributed as dist
        self.plan, self.source, self.target = plan, source, target
        self.group = group if group is not None else source.group
        self.world, self.rank = source.world_size, source.rank
        _require(source.total_q == plan.total_original_rows and target.total_q == plan.total_selected_rows
                 and source.world_size == target.world_size and source.rank == target.rank
                 and source.local_original_rows.ndim == target.local_original_rows.ndim == 1
                 and len(source.local_original_rows) == source.local_rows
                 and len(target.local_original_rows) == target.local_rows,
                 "Source and compact layouts must describe this actual native row transformation")
        if self.world > 1:
            _require(dist.is_initialized() and dist.get_world_size(self.group) == self.world
                     and dist.get_rank(self.group) == self.rank, "Actual CP process group changed")
        source_cu = _native_cu(plan) if source_cu is None else source_cu
        source_ratio = int(getattr(source, "layout_compress_ratio", 1) or 1)
        source_min_w = int(getattr(source, "padded_local_width", 0) or 0)
        source_q_starts = (tuple(request.q_start for request in plan.requests)
                           if source_ratio > 1 else None)
        peers, reverse = _mirror_geometry(source_cu, self.world,
                                          q_starts=source_q_starts,
                                          layout_compress_ratio=source_ratio,
                                          min_local_width=source_min_w)
        _require(source_cu[-1] == source.total_q, "Original native row count changed")
        _require(len(peers[self.rank]) == source.local_rows,
                 "Source CP mirror local_rows disagrees with scheduler geometry")
        _check_layout(source, peers[self.rank], reverse)
        if target_host is None:
            target_ratio = int(getattr(target, "layout_compress_ratio", 1) or 1)
            target_min_w = int(getattr(target, "padded_local_width", 0) or 0)
            target_q_starts = (tuple(request.q_start for request in plan.requests)
                               if target_ratio > 1 else None)
            target_peers, target_reverse = _mirror_geometry(plan.cu_seqlens_q, self.world,
                                                            q_starts=target_q_starts,
                                                            layout_compress_ratio=target_ratio,
                                                            min_local_width=target_min_w)
            target_host = target_peers[self.rank]
        else:
            target_peers = None
            target_reverse = None  # Restoring original output slots, including removed rows.
        _require(len(target_host) == target.local_rows,
                 "Target CP mirror local_rows disagrees with scheduler geometry")
        _check_layout(target, target_host, target_reverse)
        self._source_reverse = reverse
        self._target_peers = target_peers
        # O(|selected|) owner routing via reverse_index instead of O(total_original_rows) scan.
        local_w = source.local_rows
        sources = [[] for _ in range(self.world)]
        if local_w > 0:
            for new_idx, old_row in enumerate(plan.selected_original_rows):
                pos = reverse[old_row]
                if pos >= 0:
                    sources[pos // local_w].append((pos % local_w, new_idx))
        for route in sources:
            if len(route) > 1:
                route.sort()
        sizes = [len(route) for route in sources]
        maximum = max(sizes)
        wire_slots = [-1] * plan.total_selected_rows
        for peer, route in enumerate(sources):
            for packed_slot, (_, ordinal) in enumerate(route):
                wire_slots[ordinal] = peer * maximum + packed_slot
        _require(sum(sizes) == plan.total_selected_rows and all(slot >= 0 for slot in wire_slots),
                 "Selected decoder rows need exactly one real source CP owner")
        device = source.local_original_rows.device
        self.local_selected = _host_tensor([slot for slot, _ in sources[self.rank]], dtype=torch.long, device=device)
        self.sizes, self.maximum = sizes, maximum
        self.target_valid = sum(row >= 0 for row in target_host)
        self.target_gathered_ids = _host_tensor([wire_slots[row] if row >= 0 else -1 for row in target_host],
                                                dtype=torch.long, device=device)
        self._selected_orig_tensor = None
        self.records = []

    def contract(self, manifest):
        import sys
        import torch.distributed as dist
        if self.world > 1:
            all_manifests = [None] * self.world
            dist.all_gather_object(all_manifests, dict(plan=self.plan.digest, **manifest), group=metadata_group(self.group))
            if not all(x == all_manifests[0] for x in all_manifests):
                if self.rank == 0:
                    diffs = {}
                    m0 = all_manifests[0]
                    for k in set().union(*[m.keys() for m in all_manifests]):
                        vals = [m.get(k) for m in all_manifests]
                        if any(v != vals[0] for v in vals):
                            diffs[k] = vals
                    print(f"[RedKnot:compaction] CP manifest mismatch detected (gracefully falling back to full native step): keys={list(diffs.keys())} detail={str(diffs)[:600]}", file=sys.stderr, flush=True)
                raise CompactionContractMismatchError("All CP ranks must agree on the physical state and query-axis contract")

    def local(self, value, name):
        import torch
        import torch.distributed as dist
        from .accel_backend import is_fp8_dtype, safe_index_select
        _require(isinstance(value, torch.Tensor) and value.ndim > 0
                 and len(value) == self.source.local_rows
                 and value.device == self.source.local_original_rows.device,
                 "Actual source-CP tensor geometry changed: "+name)
        orig_dtype = value.dtype
        work_val = value.view(torch.uint8) if is_fp8_dtype(orig_dtype) else value
        own = safe_index_select(work_val, 0, self.local_selected).contiguous()
        if self.world == 1:
            full = own
            scratch = 0
        else:
            padded = work_val.new_zeros((self.maximum, *work_val.shape[1:]))
            padded[:len(own)] = own
            wire = padded.contiguous().view(torch.uint8).reshape(-1)
            gathered = torch.empty(wire.numel()*self.world, dtype=torch.uint8, device=work_val.device)
            if wire.numel():
                _ag = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
                _ag(gathered, wire, group=self.group)
            full = gathered.view(work_val.dtype).view(self.world*self.maximum, *work_val.shape[1:])
            scratch = padded.numel()*padded.element_size()+gathered.numel()
        out = _zero_padded_index(full, self.target_gathered_ids)
        if out.dtype != orig_dtype:
            out = out.view(orig_dtype)
        self.records.append(dict(field=name, actual_transport=self.world > 1,
                                 source_local_rows=len(value), selected_source_rows=len(own),
                                 output_local_rows=len(out), output_valid_rows=self.target_valid,
                                 selected_payload_bytes=own.numel()*own.element_size(),
                                 transport_padding_rows=self.world*self.maximum-self.plan.total_selected_rows,
                                 transient_transport_bytes=scratch, output_bytes=out.numel()*out.element_size(),
                                 full_original_hidden_gather=False))
        return out

    def local_batch(self, items):
        """Coalesce multiple source-CP tensors into one all_gather_into_tensor collective."""
        import math
        import torch
        import torch.distributed as dist
        from .accel_backend import is_fp8_dtype, safe_index_select
        if not items:
            return []
        if self.world == 1 or len(items) == 1:
            return [self.local(val, name) for val, name in items]
        device = self.source.local_original_rows.device
        meta = []
        total_wire = 0
        for value, name in items:
            _require(isinstance(value, torch.Tensor) and value.ndim > 0
                     and len(value) == self.source.local_rows
                     and value.device == device,
                     "Actual source-CP tensor geometry changed: "+name)
            orig_dtype = value.dtype
            work_val = value.view(torch.uint8) if is_fp8_dtype(orig_dtype) else value
            tail = tuple(work_val.shape[1:])
            row_elems = math.prod(tail) if tail else 1
            row_bytes = row_elems * work_val.element_size()
            seg_bytes = self.maximum * row_bytes
            aligned = (seg_bytes + 15) & ~15
            meta.append((work_val, orig_dtype, name, tail, row_bytes, seg_bytes, total_wire))
            total_wire += aligned
        if total_wire == 0:
            return [self.local(val, name) for val, name in items]
        wire = torch.zeros(total_wire, dtype=torch.uint8, device=device)
        n_own = int(self.local_selected.numel())
        for work_val, _, _, _, row_bytes, seg_bytes, off in meta:
            if n_own > 0 and row_bytes > 0:
                own = safe_index_select(work_val, 0, self.local_selected).contiguous()
                own_bytes = own.view(torch.uint8).reshape(-1)
                wire[off:off + own_bytes.numel()].copy_(own_bytes)
        gathered = torch.empty(total_wire * self.world, dtype=torch.uint8, device=device)
        _ag = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
        _ag(gathered, wire, group=self.group)
        gathered_2d = gathered.view(self.world, total_wire)
        outputs = []
        for work_val, orig_dtype, name, tail, row_bytes, seg_bytes, off in meta:
            if seg_bytes == 0:
                full = work_val.new_empty((self.world * self.maximum, *tail))
            else:
                seg = gathered_2d[:, off:off + seg_bytes].contiguous()
                full = seg.view(work_val.dtype).view(self.world * self.maximum, *tail)
            out = _zero_padded_index(full, self.target_gathered_ids)
            if out.dtype != orig_dtype:
                out = out.view(orig_dtype)
            self.records.append(dict(field=name, actual_transport=True,
                                     source_local_rows=self.source.local_rows, selected_source_rows=n_own,
                                     output_local_rows=len(out), output_valid_rows=self.target_valid,
                                     selected_payload_bytes=n_own * row_bytes,
                                     transport_padding_rows=self.world * self.maximum - self.plan.total_selected_rows,
                                     transient_transport_bytes=seg_bytes * (1 + self.world),
                                     output_bytes=out.numel() * out.element_size(),
                                     full_original_hidden_gather=False,
                                     coalesced_batch_transport=True))
            outputs.append(out)
        return outputs

    def original(self, value, name, *, local):
        import torch
        from .accel_backend import safe_index_select
        _require(isinstance(value, torch.Tensor) and value.ndim > 0
                 and len(value) == self.plan.total_original_rows,
                 "Actual original-query tensor geometry changed: "+name)
        if self._selected_orig_tensor is None or self._selected_orig_tensor.device != value.device:
            self._selected_orig_tensor = _host_tensor(self.plan.selected_original_rows,
                                                      device=value.device, dtype=torch.long)
        selected = safe_index_select(value, 0, self._selected_orig_tensor)
        return _zero_padded_index(selected, self.target.local_original_rows) if local else selected


def _packed_sf(sf):
    import torch
    n, columns = sf.shape
    storage = torch.zeros((columns, max(4, (n+3)//4*4)), dtype=sf.dtype, device=sf.device)
    out = storage[:, :n].transpose(0, 1)
    out.copy_(sf)
    return out


def _compact_hidden(hidden, transport, prefix):
    import torch
    if callable(getattr(hidden, "move", None)):
        hidden = hidden.move()
    if isinstance(hidden, tuple):
        _require(len(hidden) == 2, "Only actual native data/SF packed state is supported")
        data, sf = hidden
        from .accel_backend import valid_fp8_sf_dtypes
        _require(data.ndim == sf.ndim == 2 and sf.dtype in valid_fp8_sf_dtypes()
                 and sf.shape[0] == data.shape[0] and sf.shape[1] > 0,
                 "Native packed hidden/SF geometry changed")
        return transport.local(data, prefix+".data"), _packed_sf(transport.local(sf, prefix+".sf"))
    return transport.local(hidden, prefix)


def _manifest_tensor(value):
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(_manifest_tensor(x) for x in value)
    return str(value.dtype), tuple(value.shape[1:]), str(value.device.type)


def _compact_metadata(full, plan, transport, *, pre_cp_fields=None, pre_cp_maps=None):
    import torch
    out = copy(full)
    # Shallow copy preserves actual full key/cache/compression ownership.
    out.total_q = plan.total_selected_rows
    out.num_reqs = len(plan.requests)
    out.cp_mirror_len = transport.target.local_rows
    device = transport.target.local_original_rows.device
    original_positions = (getattr(full, "positions_cp", None) if transport.world > 1
                          else getattr(full, "positions", None))
    _require(isinstance(original_positions, torch.Tensor) and original_positions.ndim == 1
             and len(original_positions) == plan.total_original_rows,
             "Actual original-varlen absolute positions are required; compact ordinals cannot replace them")
    positions = transport.original(original_positions, "metadata.authoritative_positions", local=False)
    _check_vector(full.cu_seqlens_q, _native_cu(plan), "Actual native cumulative row offsets changed")
    if not _npu_fast_skip_asserts(positions):
        expected_positions = _host_tensor(plan.selected_positions, dtype=positions.dtype, device=positions.device)
        _check_device((positions == expected_positions).all(),
                 "Event request offsets disagree with actual native absolute positions")
    out.positions_cp = positions
    out.positions = _zero_padded_index(positions, transport.target.local_original_rows)
    out.cu_seqlens_q = _host_tensor(plan.cu_seqlens_q, dtype=full.cu_seqlens_q.dtype,
                                    device=full.cu_seqlens_q.device)
    out.mirror_cp_index = transport.target.local_original_rows if transport.world > 1 else None
    out.mirror_cp_reverse_index = transport.target.reverse_index if transport.world > 1 else None
    out.cp_layout_compress_ratio = int(getattr(transport.target, "layout_compress_ratio", 1) or 1)
    if hasattr(full, "cp_compress_qlens"):
        out.cp_compress_qlens = ()
    out.valid_token_mask = transport.target.local_original_rows >= 0
    for name in CP_QUERY_FIELDS:
        if pre_cp_fields is not None and name in pre_cp_fields:
            setattr(out, name, pre_cp_fields[name])
        else:
            value = getattr(full, name, None)
            if value is not None:
                setattr(out, name, transport.local(value, "metadata."+name))
    for name in ORIGINAL_QUERY_FIELDS:
        value = getattr(full, name, None)
        if value is not None:
            setattr(out, name, transport.original(value, "metadata."+name, local=False))
    for name in CP_QUERY_MAPS:
        if pre_cp_maps is not None and name in pre_cp_maps:
            setattr(out, name, pre_cp_maps[name])
        else:
            values = getattr(full, name, None)
            if values is not None:
                setattr(out, name, {k: transport.local(v, "metadata."+name+"."+str(k)) for k, v in values.items()})
    for name in ORIGINAL_QUERY_MAPS:
        values = getattr(full, name, None)
        if values is not None:
            setattr(out, name, {k: transport.original(v, "metadata."+name+"."+str(k), local=False) for k, v in values.items()})
    # Schedules depend on query count. Full key objects deliberately keep their
    # original addresses; the receiver attention owns complete causal assembly.
    out.flash_mla_sched_meta_dict = None
    out.mlp_relu_schedule_metadata = None
    out.full_key_metadata = full
    out.full_compute_plan = plan
    out.selected_original_rows_tensor = (
        transport._selected_orig_tensor if (transport._selected_orig_tensor is not None and transport._selected_orig_tensor.device == device)
        else _host_tensor(plan.selected_original_rows, dtype=torch.int64, device=device)
    )
    out.selected_positions_global = positions
    out.full_compute_query_view = True
    for name in FULL_KEY_FIELDS:
        if hasattr(full, name):
            _require(getattr(out, name) is getattr(full, name), "Compaction copied or rebound full key axis: "+name)
    return out


def build_compaction_manifest(hidden, lazy, cross, full_metadata, *, source_local_rows=None, extra_tensors=None):
    import torch
    if callable(getattr(hidden, "move", None)):
        hidden = hidden.move()
    _require(lazy is not None and all(hasattr(lazy, k) for k in LAZY_FIELDS),
             "All four native mHC lazy fields are required at a shifted-mHC boundary")
    manifest = dict(hidden=_manifest_tensor(hidden), lazy={})
    for name in LAZY_FIELDS:
        value = getattr(lazy, name)
        if value is not None:
            _require(isinstance(value, torch.Tensor) and value.ndim >= 2 and value.shape[0] == 1
                     and (source_local_rows is None or value.shape[1] == source_local_rows),
                     "mHC token axis must remain axis1: "+name)
        manifest["lazy"][name] = None if value is None else (str(value.dtype), tuple(value.shape[2:]))
    manifest["query_fields"] = {k: _manifest_tensor(getattr(full_metadata, k, None))
                                for k in CP_QUERY_FIELDS}
    manifest["query_maps"] = {k: {str(r): _manifest_tensor(v) for r, v in (getattr(full_metadata, k, None) or {}).items()}
                              for k in CP_QUERY_MAPS}
    manifest["cross_query_fields"] = {k: _manifest_tensor(getattr(cross, k, None)) for k in
                                      ("topk_indices", "block_candidate_idxs", "shared_hidden")}
    if extra_tensors:
        manifest["extra_tensors"] = {k: _manifest_tensor(v) for k, v in sorted(extra_tensors.items())}
    return manifest


def compact_native_state(hidden, lazy, cross, full_metadata, plan, *, source_layout=None,
                         target_layout=None, group=None, extra_tensors=None, contract_verified=False):
    """Physically compact and CP-redistribute the actual decoder boundary state."""
    import torch
    begun = time.perf_counter()
    _require(isinstance(plan, FullComputePlan) and full_metadata.total_q == plan.total_original_rows,
             "This actual metadata and physical compaction plan must agree")
    if callable(getattr(hidden, "move", None)):
        hidden = hidden.move()
    source = _source_layout(full_metadata, plan, hidden, source_layout, group)
    device = hidden[0].device if isinstance(hidden, tuple) else hidden.device
    target = target_layout or make_compact_cp_layout(plan, world_size=source.world_size,
                                                     rank=source.rank, device=device, group=source.group)
    transport = _SelectedTransport(plan, source, target, group)
    manifest = build_compaction_manifest(hidden, lazy, cross, full_metadata,
                                         source_local_rows=source.local_rows, extra_tensors=extra_tensors)
    if not contract_verified:
        transport.contract(manifest)

    # Coalesce hidden, mHC lazy, cross, and CP query metadata into ONE all_gather_into_tensor.
    batch_items = []
    batch_tags = []
    hidden_is_tuple = isinstance(hidden, tuple)
    if hidden_is_tuple:
        _require(len(hidden) == 2, "Only actual native data/SF packed state is supported")
        h_data, h_sf = hidden
        from .accel_backend import valid_fp8_sf_dtypes
        _require(h_data.ndim == h_sf.ndim == 2 and h_sf.dtype in valid_fp8_sf_dtypes()
                 and h_sf.shape[0] == h_data.shape[0] and h_sf.shape[1] > 0,
                 "Native packed hidden/SF geometry changed")
        batch_items.append((h_data, "hidden.data")); batch_tags.append(("hidden_data", None))
        batch_items.append((h_sf, "hidden.sf")); batch_tags.append(("hidden_sf", None))
    else:
        batch_items.append((hidden, "hidden")); batch_tags.append(("hidden", None))
    for name in LAZY_FIELDS:
        value = getattr(lazy, name)
        if value is not None:
            batch_items.append((value.movedim(1, 0), "mhc."+name)); batch_tags.append(("lazy", name))
    if cross is not None:
        for name in ("topk_indices", "block_candidate_idxs", "shared_hidden"):
            value = getattr(cross, name, None)
            if value is not None:
                batch_items.append((value, "cross."+name)); batch_tags.append(("cross", name))
    for name in CP_QUERY_FIELDS:
        value = getattr(full_metadata, name, None)
        if value is not None:
            batch_items.append((value, "metadata."+name)); batch_tags.append(("cp_field", name))
    for name in CP_QUERY_MAPS:
        values = getattr(full_metadata, name, None)
        if values is not None:
            for k, v in values.items():
                batch_items.append((v, "metadata."+name+"."+str(k))); batch_tags.append(("cp_map", (name, k)))
    if extra_tensors:
        for k, v in sorted(extra_tensors.items()):
            if v is not None:
                batch_items.append((v, "extra."+k)); batch_tags.append(("extra", k))

    transported = transport.local_batch(batch_items)
    h_out_data = h_out_sf = h_out_single = None
    compact_lazy = copy(lazy)
    compact_cross = copy(cross) if cross is not None else None
    pre_cp_fields = {}
    pre_cp_maps = {}
    compact_extras = {}
    for (kind, key), val in zip(batch_tags, transported):
        if kind == "hidden_data":
            h_out_data = val
        elif kind == "hidden_sf":
            h_out_sf = _packed_sf(val)
        elif kind == "hidden":
            h_out_single = val
        elif kind == "lazy":
            setattr(compact_lazy, key, val.movedim(0, 1))
        elif kind == "cross":
            setattr(compact_cross, key, val)
        elif kind == "cp_field":
            pre_cp_fields[key] = val
        elif kind == "cp_map":
            mname, mkey = key
            pre_cp_maps.setdefault(mname, {})[mkey] = val
        elif kind == "extra":
            compact_extras[key] = val
    for name in CP_QUERY_MAPS:
        values = getattr(full_metadata, name, None)
        if values is not None and name not in pre_cp_maps:
            pre_cp_maps[name] = {}
    compact_hidden = (h_out_data, h_out_sf) if hidden_is_tuple else h_out_single
    if compact_cross is not None:
        if hasattr(compact_cross, "candidate_mqa_lens"):
            compact_cross.candidate_mqa_lens = None
        if hasattr(compact_cross, "candidate_mqa_schedule_metadata"):
            compact_cross.candidate_mqa_schedule_metadata = {}
    metadata = _compact_metadata(full_metadata, plan, transport,
                                 pre_cp_fields=pre_cp_fields, pre_cp_maps=pre_cp_maps)
    receipt = dict(schema="actual-decoder-state-physical-compaction-v1", plan_digest=plan.digest,
                   cp_rank=source.rank, world_size=source.world_size,
                   original_global_query_rows=plan.total_original_rows,
                   selected_global_query_rows=plan.total_selected_rows,
                   physically_removed_global_query_rows=plan.skipped_rows,
                   source_local_padded_rows=source.local_rows,
                   target_local_padded_rows=target.local_rows,
                   target_local_valid_rows=transport.target_valid,
                   actual_hidden_and_four_mhc_fields_compacted=True,
                   full_original_hidden_all_gather=False, hidden_skip_is_not_a_mask=True,
                   full_key_axes_preserved_by_alias=True,
                   native_query_visibility_selected_not_recomputed=True,
                   actual_CP_collectives=source.world_size > 1,
                   dispatch_wall_s=time.perf_counter()-begun, fields=transport.records,
                   operator_execution_claim="boundary-state-physical-compaction-only; model hook records deep operator execution",
                   model_forwards=0, numerical_reference_model_passes=0)
    if isinstance(compact_hidden, tuple):
        receipt["packed_hidden_data_storage_bytes"] = compact_hidden[0].untyped_storage().nbytes()
        receipt["packed_hidden_sf_storage_bytes"] = compact_hidden[1].untyped_storage().nbytes()
        receipt["packed_hidden_sf_logical_bytes"] = compact_hidden[1].numel()*compact_hidden[1].element_size()
        receipt["packed_hidden_sf_token_stride"] = compact_hidden[1].stride(0)
        receipt["packed_hidden_sf_column_stride"] = compact_hidden[1].stride(1)
    return CompactDecoderState(compact_hidden, compact_lazy, compact_cross, metadata, plan, target, receipt,
                               transport=transport, extra_tensors=compact_extras)


# Keep the early proposed name available without two separate implementations.
compact_decoder_state = compact_native_state


def redistribute_token_tensor(value, plan, *, source_layout, target_layout,
                              group=None, token_axis=0):
    """Move an actual token-axis tensor through the same physical CP selection.

    DFlash features and pre-fetched Engram rows use this operation. It does not
    invent a dense hidden state or compute an omitted decoder token.
    """
    import torch
    _require(isinstance(value, torch.Tensor) and -value.ndim <= token_axis < value.ndim,
             "Actual tensor and token axis required")
    transport = _SelectedTransport(plan, source_layout, target_layout, group)
    transport.contract(dict(tensor=_manifest_tensor(value.movedim(token_axis, 0))))
    return transport.local(value.movedim(token_axis, 0), "external.token_tensor").movedim(0, token_axis)


def expand_compact_rows(value, plan, *, source_layout, target_layout,
                        group=None, token_axis=0, transport=None):
    """Restore compact CP rows to original CP slots, zeroing omitted interiors.

    ``source_layout`` is the original pre-compaction layout and ``target_layout``
    is the current compact layout. Native DFlash update_main_cache can consume
    this output because the plan retains every real final native tail row.
    The caller must not treat zero interiors as computed hidden/features.
    """
    import torch
    import torch.distributed as dist
    from .accel_backend import is_fp8_dtype, safe_index_select
    _require(isinstance(value, torch.Tensor) and -value.ndim <= token_axis < value.ndim,
             "Actual compact tensor and token axis required")
    if (transport is not None
            and transport.plan is plan
            and transport.source is source_layout
            and transport.target is target_layout
            and getattr(transport, "_target_peers", None) is not None
            and getattr(transport, "_source_reverse", None) is not None):
        # O(|selected|) inverse scatter reusing already-verified forward compaction geometry
        # (avoids rebuilding 65K _mirror_geometry, _check_layout, and extra GLOO contract).
        work = value.movedim(token_axis, 0)
        _require(len(work) == target_layout.local_rows, "Actual compact tensor geometry changed")
        inv_cache = getattr(transport, "_inverse_expand_cache", None)
        if inv_cache is None:
            world = transport.world
            rank = transport.rank
            n = plan.total_selected_rows
            t_peers = transport._target_peers
            inv_sources = [[] for _ in range(world)]
            for peer, rows in enumerate(t_peers):
                route = inv_sources[peer]
                for slot, compact_row in enumerate(rows):
                    if compact_row >= 0:
                        route.append((slot, compact_row))
            inv_max = max(len(r) for r in inv_sources) if inv_sources else 0
            wire_slots = [-1] * n
            for peer, route in enumerate(inv_sources):
                base = peer * inv_max
                for packed_slot, (_, compact_row) in enumerate(route):
                    wire_slots[compact_row] = base + packed_slot
            src_w = source_layout.local_rows
            src_rev = transport._source_reverse
            target_ids = [-1] * src_w
            if src_w > 0:
                for compact_row, old_row in enumerate(plan.selected_original_rows):
                    pos = src_rev[old_row]
                    if pos >= 0 and (pos // src_w) == rank:
                        target_ids[pos % src_w] = wire_slots[compact_row]
            dev = source_layout.local_original_rows.device
            inv_cache = (
                _host_tensor([slot for slot, _ in inv_sources[rank]], dtype=torch.long, device=dev),
                _host_tensor(target_ids, dtype=torch.long, device=dev),
                inv_max,
                world,
            )
            transport._inverse_expand_cache = inv_cache
        local_sel, target_gathered_ids, inv_max, world = inv_cache
        orig_dtype = work.dtype
        work_val = work.view(torch.uint8) if is_fp8_dtype(orig_dtype) else work
        own = safe_index_select(work_val, 0, local_sel).contiguous()
        if world == 1:
            full = own
        else:
            padded = work_val.new_zeros((inv_max, *work_val.shape[1:]))
            if len(own):
                padded[:len(own)] = own
            wire = padded.contiguous().view(torch.uint8).reshape(-1)
            gathered = torch.empty(wire.numel() * world, dtype=torch.uint8, device=work_val.device)
            if wire.numel():
                grp = group if group is not None else transport.group
                _ag = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
                _ag(gathered, wire, group=grp)
            full = gathered.view(work_val.dtype).view(world * inv_max, *work_val.shape[1:])
        out = _zero_padded_index(full, target_gathered_ids)
        if out.dtype != orig_dtype:
            out = out.view(orig_dtype)
        return out.movedim(0, token_axis)
    n = plan.total_selected_rows
    identity = FullComputePlan(n, tuple(range(n)), plan.selected_positions,
                               plan.cu_seqlens_q, plan.requests, (), (), (),
                               plan.first_layer, plan.last_layer,
                               _digest(dict(inverse_of=plan.digest, selected_rows=n)))
    source_ratio = int(getattr(source_layout, "layout_compress_ratio", 1) or 1)
    source_q_starts = (tuple(request.q_start for request in plan.requests)
                       if source_ratio > 1 else None)
    source_min_w = int(getattr(source_layout, "padded_local_width", 0) or 0)
    peers, reverse = _mirror_geometry(_native_cu(plan), source_layout.world_size,
                                      q_starts=source_q_starts,
                                      layout_compress_ratio=source_ratio,
                                      min_local_width=source_min_w)
    source_rows = peers[source_layout.rank]
    _require(len(source_rows) == source_layout.local_rows,
             "Original CP mirror local_rows disagrees with scheduler geometry")
    _check_layout(source_layout, source_rows, reverse)
    inverse = {old: new for new, old in enumerate(plan.selected_original_rows)}
    target_host = tuple(inverse.get(row, -1) for row in source_rows)
    compact_ids = _host_tensor(target_host, dtype=torch.long, device=source_layout.local_original_rows.device)
    expanded_slots = CompactionCPLayout(n, source_layout.local_rows, source_layout.rank,
                                        source_layout.world_size, compact_ids, None,
                                        source_layout.group, "original-CP-slots-of-"+plan.digest)
    transport = _SelectedTransport(identity, target_layout, expanded_slots, group,
                                   source_cu=plan.cu_seqlens_q, target_host=target_host)
    transport.contract(dict(tensor=_manifest_tensor(value.movedim(token_axis, 0))))
    return transport.local(value.movedim(token_axis, 0), "expanded.original_output_slots").movedim(0, token_axis)


def selected_engram_hook(original_hook, plan, *, source_layout, target_layout, group=None, transport=None):
    """Consume original full-ngram fetch once; physically select embedding rows."""
    consumed = False
    def selected():
        nonlocal consumed
        _require(not consumed, "The actual original Engram fetch hook must be consumed exactly once")
        consumed = True
        value = original_hook()
        tr = transport if transport is not None else _SelectedTransport(plan, source_layout, target_layout, group)
        if callable(getattr(value, "move", None)):
            value = value.move()
        if isinstance(value, tuple):
            _require(len(value) == 2, "Only actual native data/SF packed state is supported")
            data, sf = value
            from .accel_backend import valid_fp8_sf_dtypes
            _require(data.ndim == sf.ndim == 2 and sf.dtype in valid_fp8_sf_dtypes()
                     and sf.shape[0] == data.shape[0] and sf.shape[1] > 0,
                     "Native packed hidden/SF geometry changed")
            out_data, out_sf = tr.local_batch([(data, "engram.original_fetch.data"), (sf, "engram.original_fetch.sf")])
            return out_data, _packed_sf(out_sf)
        return tr.local(value, "engram.original_fetch")
    return selected


def restore_sampler_rows(hidden, plan, *, output_rows=None):
    """Rebind actual required output slots after final CP original-order gather.

    This expands only sampler output storage. No removed decoder/mHC/FFN row is
    computed. Unrequested rows remain zero and must not be sampled.
    """
    import torch
    _require(isinstance(hidden, torch.Tensor) and hidden.ndim >= 1
             and hidden.shape[0] == plan.total_selected_rows,
             "Sampler rebind needs final original-order compact hidden output")
    count = plan.total_original_rows if output_rows is None else output_rows
    _require(type(count) is int and count >= plan.total_original_rows,
             "Native output slots must include every required original sampler row")
    out = hidden.new_zeros((count, *hidden.shape[1:]))
    old = _host_tensor(plan.sampler_original_rows, dtype=torch.long, device=hidden.device)
    new = _host_tensor(plan.sampler_compact_rows, dtype=torch.long, device=hidden.device)
    from .accel_backend import safe_index_select
    out.index_copy_(0, old, safe_index_select(hidden, 0, new))
    return out

from .control_plane import metadata_group
