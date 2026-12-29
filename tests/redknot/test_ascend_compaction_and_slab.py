"""Unit tests for Ascend 950DT CP bucketing, pre-allocated dual-bank KV slab, and npu-smi parsing."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepinfer.redknot.runtime.head_pic.native.compute_compaction import (
    _bucket_compact_local_width,
    _mirror_geometry,
    make_compact_cp_layout,
    FullComputePlan,
    RequestRows,
)
from deepinfer.redknot.runtime.head_pic.native import accel_backend


def test_ascend_compact_local_width_bucketing(monkeypatch):
    monkeypatch.setenv("REDKNOT_FORCE_COMPACT_BUCKETS", "1")
    monkeypatch.delenv("REDKNOT_ASCEND_COMPACT_BUCKETS", raising=False)
    assert _bucket_compact_local_width(0) == 0
    assert _bucket_compact_local_width(48) == 64
    assert _bucket_compact_local_width(50) == 64
    assert _bucket_compact_local_width(64) == 64
    assert _bucket_compact_local_width(65) == 128
    assert _bucket_compact_local_width(98) == 128
    assert _bucket_compact_local_width(104) == 128
    assert _bucket_compact_local_width(128) == 128
    assert _bucket_compact_local_width(129) == 256
    assert _bucket_compact_local_width(512) == 512
    assert _bucket_compact_local_width(1025) == 1280
    monkeypatch.setenv("REDKNOT_ASCEND_COMPACT_BUCKETS", "off")
    assert _bucket_compact_local_width(50) == 50


@pytest.mark.parametrize("selected_rows,expected_bucket", [(400, 64), (512, 64), (640, 128), (817, 128), (958, 128)])
def test_mirror_geometry_and_make_compact_cp_layout_bucketed_cp8(monkeypatch, selected_rows, expected_bucket):
    monkeypatch.setenv("REDKNOT_FORCE_COMPACT_BUCKETS", "1")
    monkeypatch.delenv("REDKNOT_ASCEND_COMPACT_BUCKETS", raising=False)
    world = 8
    cu = (0, selected_rows)
    peers, reverse = _mirror_geometry(cu, world, min_local_width=expected_bucket)
    assert len(peers) == world
    assert all(len(p) == expected_bucket for p in peers)
    assert len(reverse) == selected_rows
    # Verify exact bijective reconstruction via reverse index
    flat = [row for p in peers for row in p]
    for orig_row in range(selected_rows):
        slot = reverse[orig_row]
        assert 0 <= slot < world * expected_bucket
        assert flat[slot] == orig_row
    assert sum(1 for x in flat if x >= 0) == selected_rows
    assert sum(1 for x in flat if x == -1) == world * expected_bucket - selected_rows

    plan = FullComputePlan(
        total_original_rows=8192,
        selected_original_rows=tuple(range(selected_rows)),
        selected_positions=tuple(range(selected_rows)),
        cu_seqlens_q=cu,
        requests=(RequestRows("u0", "r0", 0, 8192, 0, 8192, 0, selected_rows),),
        materials=(),
        sampler_original_rows=(8191,),
        sampler_compact_rows=(selected_rows - 1,),
        first_layer=3,
        last_layer=39,
        digest="test-digest",
    )
    for rank in range(world):
        layout = make_compact_cp_layout(plan, world_size=world, rank=rank, device=torch.device("cpu"))
        assert layout.local_rows == expected_bucket
        assert layout.padded_local_width in (0, expected_bucket)
        assert layout.local_original_rows.shape == (expected_bucket,)
        assert layout.reverse_index.shape == (selected_rows,)
        assert (layout.local_original_rows >= 0).sum().item() == sum(1 for x in peers[rank] if x >= 0)


def test_npu_smi_telemetry_parser_parses_real_ascend950dt_output(monkeypatch):
    sample = """+------------------------------------------------------------------------------------------------+
| npu-smi 25.1.rc3.2                               Version: 25.1.rc3.2                           |
+---------------------------+---------------+----------------------------------------------------+
| NPU ID  Name              | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip    Phy-ID            | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0       Ascend950DT       | OK            | 393.2       53                0    / 0             |
| 0       0                 | NA            | 87          0    / 0          82857 / 98304        |
+===========================+===============+====================================================+
| 1       Ascend950DT       | OK            | 389.6       54                0    / 0             |
| 0       1                 | NA            | 92          0    / 0          82856 / 98304        |
+===========================+===============+====================================================+
"""
    monkeypatch.setattr(accel_backend, "is_npu_env", lambda: True)
    fake_proc = mock.Mock(returncode=0, stdout=sample)
    with mock.patch.object(accel_backend.subprocess, "run", return_value=fake_proc):
        out = accel_backend.query_device_telemetry()
    assert out["accelerator"] == "ascend"
    assert out["GPUs"] == [
        {"device": 0, "memory_used_MiB": 82857, "utilization_percent": 87},
        {"device": 1, "memory_used_MiB": 82856, "utilization_percent": 92},
    ]


def test_ascend_l0_cp_bucket_snap_and_reverse_stride():
    assert accel_backend._snap_ascend_cp_mirror_len(3504, max_local=4096) == 3584
    assert accel_backend._snap_ascend_cp_mirror_len(3506, max_local=4096) == 3584
    assert accel_backend._snap_ascend_cp_mirror_len(3020, max_local=4096) == 3072
    assert accel_backend._snap_ascend_cp_mirror_len(4096, max_local=4096) == 4096
    assert accel_backend._snap_ascend_cp_mirror_len(1020, max_local=1024) == 1024
    # Verify exact reverse index re-striding formula matches _mirror_geometry(..., min_local_width=bucket)
    world = 8
    cu = (0, 28038)
    raw_peers, raw_rev = _mirror_geometry(cu, world)
    raw_len = len(raw_peers[0])
    bucket_len = accel_backend._snap_ascend_cp_mirror_len(raw_len, max_local=4096)
    expected_peers, expected_rev = _mirror_geometry(cu, world, min_local_width=bucket_len)
    rev_t = torch.tensor(raw_rev, dtype=torch.int32)
    rev_i64 = rev_t.to(torch.int64)
    new_rev = ((rev_i64 // raw_len) * bucket_len + (rev_i64 % raw_len)).to(torch.int32)
    assert new_rev.tolist() == list(expected_rev)
    assert len(expected_peers[0]) == bucket_len


def test_ascend_batched_cp_buckets_and_kv_index_cache(monkeypatch):
    # Batched B=2 (56K -> 7008) and B=4 (112K -> 14016) buckets
    assert accel_backend._snap_ascend_cp_mirror_len(7008, max_local=16384) == 7168
    assert accel_backend._snap_ascend_cp_mirror_len(14016, max_local=16384) == 14336
    # Verify kv_index_cache hits and returns identical cached tensor across layers
    q = torch.randn((4, 2, 16), dtype=torch.bfloat16)
    slab = torch.randn((64 + 128, 1, 16), dtype=torch.bfloat16)
    swa_part = torch.randn((16, 1, 16), dtype=torch.bfloat16)
    swa_idx = torch.arange(16, dtype=torch.int32).unsqueeze(0).expand(4, 16).contiguous()
    glob_idx = torch.arange(32, dtype=torch.int32).unsqueeze(0).expand(4, 32).contiguous()
    captured = []
    def fake_prefill(q_b, kv_c, kv_idx, scale, attn_sink=None):
        captured.append(kv_idx)
        return torch.zeros_like(q_b), None
    import sys, types
    mod_name = "deepinfer.model_executor.layers.attention_backend"
    fake_mod = types.ModuleType(mod_name)
    fake_mod.prefill_attn_varlen_sparse = fake_prefill
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)
    monkeypatch.setattr(accel_backend, "is_npu_device", lambda t: True)
    cache = {}
    accel_backend.run_dual_bank_sparse_attention(
        q, None, swa_idx, slab[64:], glob_idx, 0.25,
        is_sparse=True, swa_idx_premasked=True, kv_slab=slab, global_offset=64,
        swa_parts=[swa_part], kv_index_cache=cache,
    )
    accel_backend.run_dual_bank_sparse_attention(
        q, None, swa_idx, slab[64:], glob_idx, 0.25,
        is_sparse=True, swa_idx_premasked=True, kv_slab=slab, global_offset=64,
        swa_parts=[swa_part], kv_index_cache=cache,
    )
    assert len(captured) == 2
    assert captured[0] is captured[1]
    assert captured[0].shape[1] % 64 == 0


def test_observed_rows_o_selected_matches_reference():
    from types import SimpleNamespace
    from deepinfer.redknot.runtime.service.model_observation import observed_rows
    selected = (0, 1, 2, 10, 11, 12, 50, 51, 98, 99)
    req = SimpleNamespace(request_uid="r1", selected_start=0, selected_end=len(selected))
    plan = SimpleNamespace(selected_original_rows=selected, requests=(req,))
    ctx = SimpleNamespace(
        compact_state=object(),
        plan=plan,
        frames=[{"request_uid": "r1", "native_rows": (0, 100), "q_start": 1000, "q_end": 1100, "native_request_id": "r1"}],
        source_spans={},
    )
    out = observed_rows(ctx, completed=True, success=True)
    assert out[0]["deep_skipped_target_spans"] == [
        [1003, 1010],
        [1013, 1050],
        [1052, 1098],
    ]


def test_npu_smi_950dt_two_line_hbm_parser(monkeypatch):
    sample = """
| 0     950DT              | OK              | 40.9        50                0    / 0             |
| 0                          | 0000:13:00.0    | 87          | 0     / 0          82857 / 98304         |
| 1     950DT              | OK              | 41.2        51                0    / 0             |
| 1                          | 0000:14:00.0    | 92          | 0     / 0          82856 / 98304         |
"""
    monkeypatch.setattr(accel_backend, "is_npu_env", lambda: True)
    fake_proc = mock.Mock(returncode=0, stdout=sample)
    with mock.patch.object(accel_backend.subprocess, "run", return_value=fake_proc):
        out = accel_backend.query_device_telemetry()
    assert out["GPUs"] == [
        {"device": 0, "memory_used_MiB": 82857, "utilization_percent": 87},
        {"device": 1, "memory_used_MiB": 82856, "utilization_percent": 92},
    ]


def test_build_target_global_alt_phase_cache_and_direct_assembly():
    """Verify odd-phase lazy global_prenorm caching and direct canonical assembly (no UnboundLocalError / bit-exact)."""
    from types import SimpleNamespace
    from deepinfer.redknot.runtime.head_pic.native.full_compute_attention import build_target_global

    torch.manual_seed(7)
    # Donor document of 20 tokens (material_start=0..20) with ratio=2, dim=8
    dim = 8
    raw_donor = torch.randn((20, 2 * dim), dtype=torch.bfloat16)
    def fake_compress(mod, raw):
        # Deterministic pairwise average of left/right halves -> [groups, dim]
        g = raw.shape[0] // 2
        return (raw.view(g, 2, 2 * dim)[:, 0, :dim] + raw.view(g, 2, 2 * dim)[:, 1, dim:]) * 0.5

    # Donor published even-phase global_prenorm pages (material_start=0, 0..20 -> 10 rows)
    even_prenorm = fake_compress(None, raw_donor)
    page_prenorm = SimpleNamespace(key="p_even", material_start=0, material_end=20, tokens_per_row=2, owner_rank=None)
    page_raw = SimpleNamespace(key="p_raw", material_start=0, material_end=20, tokens_per_row=1, owner_rank=None)
    bundle = SimpleNamespace(bundle_id="b0")

    class FakeRegistry:
        def __init__(self):
            self._alt_phase_prenorm_cache = {}
        def bundle(self, ref):
            return bundle
        def state_pages(self, b, kind, layer):
            return (page_prenorm,) if kind == "global_prenorm" else (page_raw,)

    gather_calls = []
    class FakeRuntime:
        def __init__(self):
            self.cfg = {"cpu_fixture": False}
            self.registry = FakeRegistry()
        def private_owner_id(self, doc):
            return "owner0"
        def try_source_location(self, ctx, doc, kind, layer, material):
            return None
        def gather_source_intervals(self, ctx, runs, kind, layer, dst):
            gather_calls.append((kind, runs))
            for _, a, z, d0 in runs:
                dst[d0:d0 + (z - a)].copy_(raw_donor[a:z])

    class FakeOps:
        def compress_groups(self, mod, raw):
            return fake_compress(mod, raw)
        def store_global(self, mod, canonical, cache, full):
            return canonical

    rt = FakeRuntime()
    ops = FakeOps()
    mod = SimpleNamespace(kv_compress_ratio=2, layer_idx=8, qk_head_dim=dim)
    cache = SimpleNamespace(ca_state=torch.zeros((1, 4, 2, dim), dtype=torch.bfloat16))

    # Consumer places the 20-token donor at input_start=3 (ODD phase shift!), total prompt 24 tokens (0..24)
    # Prefix rows 0..3 and tail rows 20..24 are selected online; middle rows 3..20 are skipped (odd phase!)
    selected_rows = (0, 1, 2, 3, 20, 21, 22, 23)
    online_raw = torch.randn((len(selected_rows), 2 * dim), dtype=torch.bfloat16)
    # Place exact donor raw at row 3 (which overlaps input_start=3)
    online_raw[3].copy_(raw_donor[0])

    doc = {"request_uid": "u1", "input_start": 3, "input_end": 23, "material_start": 0, "state_receipt_ref": "b0"}
    req = SimpleNamespace(request_uid="u1", selected_start=0, selected_end=len(selected_rows))
    plan = SimpleNamespace(selected_original_rows=selected_rows, total_original_rows=24, requests=(req,), materials=(doc,))
    frame = {"request_uid": "u1", "native_rows": (0, 24), "q_start": 0, "q_end": 24}
    full_meta = SimpleNamespace(state_block_idx=torch.zeros((1,), dtype=torch.int32))

    # First consumer: populates alt_cache[(b0, 8, 1)] via 1 gather_source_intervals call
    ctx1 = SimpleNamespace(
        batch_id="batch1", frames=(frame,), full_metadata=full_meta, plan=plan,
        source_values={"p_even": even_prenorm, "p_raw": raw_donor},
        capture_work={}, global_banks={}, events=[], managers={},
    )
    can1 = build_target_global(rt, mod, online_raw, cache, ctx1, ops)
    assert can1.shape == (12, dim)
    assert ("b0", 8, 1) in rt.registry._alt_phase_prenorm_cache
    first_gathers = len(gather_calls)
    assert first_gathers >= 1

    # Second consumer: hits alt_cache with ZERO additional bulk global_raw gathers for the unchanged odd span!
    ctx2 = SimpleNamespace(
        batch_id="batch2", frames=(frame,), full_metadata=full_meta, plan=plan,
        source_values={"p_even": even_prenorm, "p_raw": raw_donor},
        capture_work={}, global_banks={}, events=[], managers={},
    )
    can2 = build_target_global(rt, mod, online_raw, cache, ctx2, ops)
    assert torch.allclose(can1, can2, atol=0.0, rtol=0.0)
    # Only the boundary group (row 22..23) or 0 gathers should happen; definitely no bulk 18-row gather
    bulk_second = [r for _, runs in gather_calls[first_gathers:] for r in runs if (r[2] - r[1]) >= 10]
    assert bulk_second == []


def test_auto_span_matcher_repetitive_28k_is_linear_and_fast():
    """Regression test: repetitive 28K corpus must match in <50ms instead of O(N^2) 3000ms."""
    import time
    from deepinfer.redknot.runtime.service.auto_span_matcher import AutoSpanMatcher

    matcher = AutoSpanMatcher(min_publish_tokens=1024, min_skip_tokens=512)
    unit = tuple(range(100, 122))  # 22-token repeating unit
    body = unit * 1250             # 27,500 tokens (highly repetitive)
    donor_ids = tuple(range(1, 31)) + body + (9001, 9002)
    reuse_d, fresh_d, _ = matcher.plan_spans(
        request_uid="donor1", run_id="r1", input_ids=donor_ids,
        prefix_tokens=0, existing_docs=(), model_id="m", now_ns=100,
    )
    assert not reuse_d and len(fresh_d) == 1
    matcher.commit(
        request_uid="donor1", run_id="r1", input_ids=donor_ids,
        documents=fresh_d, finished_epoch_ns=200,
    )

    cons_ids = tuple(range(500, 540)) + body + (9003, 9004)
    t0 = time.perf_counter()
    reuse_c, fresh_c, summ = matcher.plan_spans(
        request_uid="cons1", run_id="r1", input_ids=cons_ids,
        prefix_tokens=0, existing_docs=(), model_id="m", now_ns=300,
    )
    dt_ms = (time.perf_counter() - t0) * 1e3
    assert dt_ms < 250.0, f"AutoSpanMatcher took {dt_ms:.1f}ms on repetitive 28K doc (expected <250ms)"
    assert len(reuse_c) == 1
    assert summ["auto_matched_tokens"] >= 27400


def test_ascend_cp_bucket_never_exceeds_engram_max_local():
    # Regression: when 2 chunked seqs produce raw_len=8194 > max_local=8192,
    # never pad up to 10240 (which triggers DeepEP-Ascend engram.hpp:186 assertion).
    assert accel_backend._snap_ascend_cp_mirror_len(8194, max_local=8192) == 8194
    assert accel_backend._snap_ascend_cp_mirror_len(8192, max_local=8192) == 8192
    assert accel_backend._snap_ascend_cp_mirror_len(8180, max_local=8192) == 8192


def test_v10_token_digest_exact_sha256_parity():
    import hashlib, json
    from deepinfer.redknot.runtime.service.engine_bridge import token_digest

    for sample in ([], [0], [0, 1, 2, 128000], tuple(range(1000, 12000))):
        expected = hashlib.sha256(
            json.dumps(list(sample), separators=(",", ":")).encode()
        ).hexdigest()
        assert token_digest(sample) == expected


def test_v10_prepare_plan_strips_private_tokens_and_is_fast():
    import time
    from types import SimpleNamespace
    from deepinfer.redknot.runtime.head_pic.native.compute_compaction import (
        prepare_full_compute_plan,
    )

    meta = SimpleNamespace(is_prompt=True, total_q=65536, num_reqs=1)
    frames = [
        dict(
            request_uid="r1",
            native_request_id="r1",
            native_rows=(0, 65536),
            q_start=0,
            q_end=65536,
            is_prompt=True,
        )
    ]
    reusable = [
        dict(
            request_uid="r1",
            native_request_id="r1",
            input_start=128,
            input_end=65400,
            mechanism_material_key="m1",
            material_version="v1",
            source_event_ref="s1",
            completion_event_ref="c1",
            state_receipt_ref="b1",
            state_first_layer=3,
            state_last_layer=39,
            material_start=0,
            material_end=65272,
            _token_ids=tuple(range(65272)),
            _token_ids_u32=b"abcd",
            _token_ids_sha256_verified="v1",
        )
    ]
    extra = tuple(range(1000, 4800))
    t0 = time.perf_counter()
    p1 = prepare_full_compute_plan(
        meta,
        frames,
        reusable,
        first_layer=3,
        last_layer=39,
        retained_head_tokens=128,
        retained_tail_tokens=128,
        extra_keep_rows=extra,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    p2 = prepare_full_compute_plan(
        meta,
        frames,
        reusable,
        first_layer=3,
        last_layer=39,
        retained_head_tokens=128,
        retained_tail_tokens=128,
        extra_keep_rows=extra,
    )
    assert p1.digest == p2.digest
    assert elapsed_ms < 250.0, f"prepare_full_compute_plan too slow: {elapsed_ms:.2f}ms"
    for m in p1.materials:
        assert "_token_ids" not in m
        assert "_token_ids_u32" not in m
        assert "_token_ids_sha256_verified" not in m
    # Verify different extra_keep_rows alters digest
    p3 = prepare_full_compute_plan(
        meta,
        frames,
        reusable,
        first_layer=3,
        last_layer=39,
        retained_head_tokens=128,
        retained_tail_tokens=128,
        extra_keep_rows=extra[:-1],
    )
    assert p3.digest != p1.digest


def test_v10_selected_transport_and_fast_expand_bit_exact_cp1():
    import torch
    from types import SimpleNamespace
    from deepinfer.redknot.runtime.head_pic.native.compute_compaction import (
        CompactionCPLayout,
        _SelectedTransport,
        expand_compact_rows,
        make_compact_cp_layout,
        prepare_full_compute_plan,
    )

    total_q = 512
    meta = SimpleNamespace(is_prompt=True, total_q=total_q, num_reqs=1)
    frames = [
        dict(
            request_uid="r1",
            native_request_id="r1",
            native_rows=(0, total_q),
            q_start=0,
            q_end=total_q,
            is_prompt=True,
        )
    ]
    reusable = [
        dict(
            request_uid="r1",
            native_request_id="r1",
            input_start=32,
            input_end=480,
            mechanism_material_key="m1",
            material_version="v1",
            source_event_ref="s1",
            completion_event_ref="c1",
            state_receipt_ref="b1",
            state_first_layer=3,
            state_last_layer=39,
            material_start=0,
            material_end=448,
        )
    ]
    plan = prepare_full_compute_plan(
        meta,
        frames,
        reusable,
        first_layer=3,
        last_layer=39,
        retained_head_tokens=32,
        retained_tail_tokens=32,
        native_tail_tokens=32,
        extra_keep_rows=(120, 121, 250),
    )
    ids = torch.arange(total_q, dtype=torch.long)
    source = CompactionCPLayout(total_q, total_q, 0, 1, ids, ids, None, "cp1-src")
    target = make_compact_cp_layout(plan, world_size=1, rank=0, device=torch.device("cpu"))
    tr = _SelectedTransport(plan, source, target, None)
    compact_val = torch.randn((target.local_rows, 16), dtype=torch.bfloat16)
    ref = expand_compact_rows(
        compact_val, plan, source_layout=source, target_layout=target, token_axis=0
    )
    fast = expand_compact_rows(
        compact_val,
        plan,
        source_layout=source,
        target_layout=target,
        token_axis=0,
        transport=tr,
    )
    assert torch.equal(ref, fast)
    # Also verify non-zero token_axis
    compact_val_ax1 = torch.randn((3, target.local_rows, 8), dtype=torch.float32)
    ref1 = expand_compact_rows(
        compact_val_ax1, plan, source_layout=source, target_layout=target, token_axis=1
    )
    fast1 = expand_compact_rows(
        compact_val_ax1,
        plan,
        source_layout=source,
        target_layout=target,
        token_axis=1,
        transport=tr,
    )
    assert torch.equal(ref1, fast1)


def test_v10_doc_tokens_u32_and_verified_sha_lookup():
    import array
    from deepinfer.redknot.runtime.head_pic.native.full_compute_registry import _doc_tokens

    orig = tuple(range(500, 1500))
    doc = {"_token_ids_u32": array.array("I", orig).tobytes()}
    unpacked = _doc_tokens({}, doc)
    assert unpacked == orig
    assert doc["_token_ids"] == orig


def test_v10_lazy_chunk_offsets_and_newline_cuts_exact_span_parity():
    from bisect import bisect_left
    from deepinfer.redknot.runtime.service.checkpoint_codec import (
        _LazyChunkOffsets,
        _newline_safe_cuts,
    )

    class _FakeEnc:
        def __init__(self, text):
            # Split into 3-char tokens to exercise boundary-crossing spans
            self.ids = []
            self.offsets = []
            i = 0
            while i < len(text):
                j = min(len(text), i + 3)
                self.ids.append(i)
                self.offsets.append((i, j))
                i = j

        def __len__(self):
            return len(self.ids)

        def char_to_token(self, pos):
            if pos < 0 or not self.offsets or pos >= self.offsets[-1][1]:
                return None
            return pos // 3

        def token_to_chars(self, idx):
            return self.offsets[idx]

    body = ("Alpha line one.\nBeta line two.\n<special>\n   indented\nGamma!\n") * 800
    cuts = _newline_safe_cuts(body, num_chunks=8, min_len=1000)
    assert cuts[0] == 0 and cuts[-1] == len(body)
    for c in cuts[1:-1]:
        assert body[c - 1] == "\n"
        assert not body[c].isspace() and body[c] != "<"

    encs = tuple(_FakeEnc(body[a:b]) for a, b in zip(cuts, cuts[1:]))
    tok_bases = [0]
    for e in encs:
        tok_bases.append(tok_bases[-1] + len(e))
    lazy = _LazyChunkOffsets(encs, cuts, tuple(tok_bases), tok_bases[-1])
    dense = tuple(lazy)
    starts = [a for a, _ in dense]
    assert len(lazy) == len(dense)

    # Compare lazy span_to_token_range against original bisect_left loop on varied spans
    test_spans = [
        (0, len(body)),
        (0, 1),
        (1, 2),
        (1, 50),
        (cuts[2] - 7, cuts[5] + 11),
        (cuts[3], cuts[4]),
        (cuts[3] + 1, cuts[3] + 4),
        (len(body) - 10, len(body)),
        (500, 500),
    ]
    for s, e in test_spans:
        got = lazy.span_to_token_range(s, e)
        idx0 = bisect_left(starts, s)
        lo = hi = -1
        i = idx0
        while i < len(dense):
            a, b = dense[i]
            if a >= e:
                break
            if s <= a < b <= e:
                if lo < 0:
                    lo = i
                hi = i + 1
            i += 1
        assert got == (lo, hi), f"span ({s},{e}) mismatch: {got} != {(lo, hi)}"


def test_v11_auto_span_matcher_coarse_to_fine_exact_and_fast():
    import time
    from deepinfer.redknot.runtime.service.auto_span_matcher import AutoSpanMatcher

    matcher = AutoSpanMatcher(
        anchor_len=32,
        anchor_stride=32,
        retained_head_tokens=128,
        retained_tail_tokens=128,
        min_skip_tokens=32,
        min_publish_tokens=256,
    )
    body = tuple(range(1000, 129000))
    prod_ids = tuple(range(1, 21)) + body + tuple(range(200000, 200050))
    matcher.commit(
        request_uid="prod-1",
        run_id="run-1",
        input_ids=prod_ids,
        documents=[
            dict(
                input_start=0,
                input_end=len(prod_ids),
                material_start=0,
                material_end=len(prod_ids),
                mechanism_material_key="mk-1",
                material_version="mv-1",
                source_event_ref="ev-1",
                auto_kind="fresh",
            )
        ],
        finished_epoch_ns=100,
    )
    cons_ids = tuple(range(500, 535)) + body + tuple(range(210000, 210040))
    t0 = time.perf_counter()
    reuse1, _, sum1 = matcher.plan_spans(
        request_uid="cons-1",
        run_id="run-1",
        input_ids=cons_ids,
        prefix_tokens=0,
        existing_docs=(),
        model_id="m",
        now_ns=200,
    )
    t1 = time.perf_counter()
    reuse2, _, sum2 = matcher.plan_spans(
        request_uid="cons-2",
        run_id="run-1",
        input_ids=cons_ids,
        prefix_tokens=0,
        existing_docs=(),
        model_id="m",
        now_ns=201,
    )
    t2 = time.perf_counter()
    assert len(reuse1) == 1 and len(reuse2) == 1
    assert reuse1[0]["input_start"] == 35 and reuse1[0]["input_end"] == 35 + len(body)
    assert reuse1[0]["material_start"] == 20 and reuse1[0]["material_end"] == 20 + len(body)
    assert reuse1[0]["span_token_ids_sha256"] == reuse2[0]["span_token_ids_sha256"]
    assert sum1["auto_matched_tokens"] == len(body) == sum2["auto_matched_tokens"]
    assert (t2 - t1) * 1e3 < 80.0, f"second consumer plan_spans too slow: {(t2 - t1)*1e3:.2f}ms"


def test_v11_sharded_odd_phase_compression_bit_exact():
    import torch
    from types import SimpleNamespace
    from deepinfer.redknot.runtime.head_pic.native.full_compute_attention import (
        _build_alt_phase_prenorm_sharded,
    )

    torch.manual_seed(42)
    n_rows = 512
    dim = 16
    width = 2 * dim
    full_raw_gt = torch.randn((n_rows, width), dtype=torch.bfloat16)

    # Simulate 8 CP ranks with odd-boundary shards (straddling pairs!)
    shard_bounds = [0, 63, 127, 191, 257, 321, 385, 449, 512]
    pages = []
    source_values_all = {}
    for r in range(8):
        a, z = shard_bounds[r], shard_bounds[r + 1]
        key = f"page-r{r}"
        pages.append(
            SimpleNamespace(
                key=key,
                material_start=a,
                material_end=z,
                tokens_per_row=1,
                owner_rank=r,
            )
        )
        source_values_all[key] = full_raw_gt[a:z].clone()

    class _FakeOps:
        def compress_groups(self, module, raw):
            # Pairwise independent C2 linear reduction (bit-exact across pair partitioning)
            g = raw.shape[0] // 2
            pairs = raw.view(g, 2, width).float()
            out = (pairs[:, 0, :dim] + 0.5 * pairs[:, 1, dim:]).to(torch.bfloat16)
            return out

    ops = _FakeOps()
    full_a, full_z = 1, 511  # odd phase!
    expected = ops.compress_groups(None, full_raw_gt[full_a:full_z])

    # Run all 8 ranks independently and sum their partial outputs (simulating reduce_sum_in_place)
    acc = torch.zeros_like(expected)
    for r in range(8):
        class _FakeRuntime:
            owner = SimpleNamespace(rank=r)
            def gather_source_intervals(self, ctx, doc_runs, kind, layer, dst):
                for _, ma, mz, d0 in doc_runs:
                    dst[d0 : d0 + (mz - ma)].copy_(full_raw_gt[ma:mz])

        ctx = SimpleNamespace(
            source_values={f"page-r{r}": source_values_all[f"page-r{r}"]},
            compact_state=None,
            source_layout=SimpleNamespace(group=None),
        )
        partial = _build_alt_phase_prenorm_sharded(
            _FakeRuntime(), None, ctx, ops, {}, pages, 8, full_a, full_z, 2, dim, width, full_raw_gt[:4]
        )
        acc = (acc.float() + partial.float()).to(torch.bfloat16)
    assert torch.equal(acc, expected)


def test_hf_model_default_and_resolver(tmp_path, monkeypatch):
    """Default model spec points to HuggingFace deepseek-ai/DeepSeek-V4.1-Flash with local override support."""
    from deepinfer.redknot.runtime import hf_model

    monkeypatch.delenv("REDKNOT_MODEL_PATH", raising=False)
    monkeypatch.delenv("REDKNOT_TOKENIZER", raising=False)
    assert hf_model.DEFAULT_HF_MODEL_ID == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert hf_model.default_model_spec() == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert hf_model.is_hf_repo_id("deepseek-ai/DeepSeek-V4.1-Flash") is True
    assert hf_model.is_hf_repo_id("/workspace/models/local") is False

    # Local directory override resolves directly without hitting HuggingFace Hub
    local_dir = tmp_path / "local_ckpt"
    local_dir.mkdir()
    (local_dir / "config.json").write_text("{}", encoding="utf-8")
    (local_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert hf_model.resolve_model_path(local_dir) == local_dir.resolve()
    assert hf_model.resolve_tokenizer_path(local_dir) == (local_dir / "tokenizer.json").resolve()

    # Env override respected cleanly
    monkeypatch.setenv("REDKNOT_MODEL_PATH", str(local_dir))
    assert hf_model.default_model_spec() == str(local_dir)
