"""Comprehensive Unit Tests for Huawei Ascend 950DT Operator Backend (`redknot_attention`).

Runs 100% deterministically on CPU (zero GPU / NPU interference) and verifies:
  1. ACLNN view-safety guards (`safe_index_select` on non-zero `storage_offset`, stride-0
     broadcast tensors, and 1-byte FP8 tensors; `safe_masked_fill_` on FP8 & BF16).
  2. Vectorized CP8 SWA index un-remapping (`unremap_cp_swa_indices`) round-trip exactness
     across 8-rank CP mirror permutations while preserving historical & `-1` entries.
  3. Single-base mask-free sparse MLA packing (`pack_single_base_dual_bank`) &
     `ascend_dual_bank_sparse_attention` parity (< 1e-3) across:
       - Dual-bank sparse + `attn_sink`
       - Dual-bank dense + `dense_lengths` trimming
       - SWA-only + empty global bank
       - `valid_mask` padding zeroing
       - Injected mock Tier-1 Ascend C `prefill_attn_varlen_sparse` verifying single-base
         `+n_S` index shifting and mask-free layout end-to-end.
  4. FP32 sparse MQA indexer logit reduction (`ascend_mqa_logits_fp32`) preventing BF16
     truncation top-k flips + AscendC SIMD header (`ascendc_mqa_logits_fp32.hpp`) check.
  5. Fused Norm-RoPE-Hadamard-FP8 epilogue (`ascend_fused_norm_rope_kv_epilogue`) parity
     and orthogonal Hadamard self-inverse property (`H(H(x)) == x`).
  6. Startup warmup (`warmup_ascend_950dt_kernels` / `warmup_redknot_kernels`) with mock
     native Ascend sparse kernel and full `V41AttentionStack(backend="redknot")` parity
     under `RedKnotConfig(kernel_backend="ascend_950dt")` with zero coupling to
     `multi_agents` or `capsule`.
"""
from __future__ import annotations

import sys

import pytest
import torch

from deepinfer.model_executor.layers.redknot_attention import (
    DeepSeekV41FlashConfig,
    InMemoryDonorKVView,
    RedKnotConfig,
    ReuseSpan,
    V41AttentionStack,
    apply_rope_tail,
    ascend_dual_bank_sparse_attention,
    ascend_fused_norm_rope_kv_epilogue,
    ascend_mqa_logits_fp32,
    dual_bank_sparse_attention,
    dual_bank_sparse_attention_torch,
    get_ascendc_mqa_kernel_path,
    get_ascendc_mqa_kernel_source,
    hadamard_transform_last_dim,
    is_fp8_dtype,
    pack_single_base_dual_bank,
    rms_norm,
    safe_index_select,
    safe_masked_fill_,
    unremap_cp_swa_indices,
    warmup_ascend_950dt_kernels,
    warmup_redknot_kernels,
)


def _mock_prefill_attn_varlen_sparse(
    q_bf16: torch.Tensor,
    kv_combined: torch.Tensor,
    kv_index: torch.Tensor,
    softmax_scale: float,
    *,
    attn_sink: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact single-base reference emulating DeepInfer Ascend C `prefill_attn_varlen_sparse`."""
    m, h, d = q_bf16.shape
    out = dual_bank_sparse_attention_torch(
        q_bf16,
        kv_combined,
        kv_index,
        None,
        None,
        softmax_scale,
        attn_sink=attn_sink,
        is_sparse=True,
    )
    lse = torch.zeros((m, h), dtype=torch.float32, device=q_bf16.device)
    return out, lse


def test_safe_index_select_offset_stride0_and_fp8():
    torch.manual_seed(0)
    base = torch.randn(12, 8, dtype=torch.float32)
    # 1) Non-zero storage_offset sliced view (triggers EZ9999 on raw Ascend aclnnIndexSelect)
    sliced = base[3:10]
    assert sliced.storage_offset() > 0
    idx = torch.tensor([0, 4, 2, 6], dtype=torch.long)
    got = safe_index_select(sliced, 0, idx)
    exp = sliced.contiguous().index_select(0, idx)
    assert torch.equal(got, exp)

    # 2) Stride-0 broadcast tensor fast-path
    row = torch.randn(1, 6, dtype=torch.bfloat16)
    bcast = row.expand(9, 6)
    assert bcast.stride(0) == 0
    got_b = safe_index_select(bcast, 0, torch.tensor([1, 3, 7]))
    assert got_b.shape == (3, 6)
    assert torch.equal(got_b, row.expand(3, 6))

    # 3) 1-byte FP8 view-safe select & masked_fill_
    if hasattr(torch, "float8_e4m3fn"):
        assert is_fp8_dtype(torch.float8_e4m3fn)
        fp8 = torch.randn(10, 8).to(torch.float8_e4m3fn)
        fp8_slice = fp8[2:9]
        assert fp8_slice.storage_offset() > 0
        got_fp8 = safe_index_select(fp8_slice, 0, torch.tensor([1, 5, 0]))
        exp_fp8 = fp8_slice.float().index_select(0, torch.tensor([1, 5, 0])).to(torch.float8_e4m3fn)
        assert got_fp8.dtype == torch.float8_e4m3fn
        assert torch.equal(got_fp8.view(torch.uint8), exp_fp8.view(torch.uint8))

        mask = torch.tensor([True, False, True])[:, None]
        safe_masked_fill_(got_fp8, mask, 0.0)
        assert torch.equal(got_fp8[0].float(), torch.zeros(8))
        assert torch.equal(got_fp8[2].float(), torch.zeros(8))
        assert torch.equal(got_fp8[1].view(torch.uint8), exp_fp8[1].view(torch.uint8))


def test_unremap_cp_swa_indices_exact_roundtrip():
    # Simulate CP8 zigzag mirror permutation for 32 current rows behind 100 historical SWA rows
    count = 100
    world_size = 8
    local_rows = 4
    n_cur = world_size * local_rows  # 32
    perm = torch.randperm(n_cur, dtype=torch.long)  # mirror_cp_reverse_index[orig] = cp_pos

    # Build indices mixing -1 (masked), historical [0..99], and CP-remapped current [100..131]
    orig_cur_rows = torch.tensor([[0, 5, 17, 31], [3, 12, 24, 29]], dtype=torch.long)
    remapped_cur = count + perm[orig_cur_rows]
    hist = torch.tensor([[-1, 0, 42, 99], [-1, 7, 50, 98]], dtype=torch.long)
    remapped_all = torch.cat([hist, remapped_cur], dim=1).to(torch.int32)

    restored = unremap_cp_swa_indices(
        remapped_all,
        perm,
        count,
        world_size=world_size,
        local_rows=local_rows,
        force=True,
    )
    expected = torch.cat([hist, count + orig_cur_rows], dim=1).to(torch.int32)
    assert restored.dtype == torch.int32
    assert torch.equal(restored, expected)


@pytest.mark.parametrize("use_sink", [True, False])
@pytest.mark.parametrize("is_sparse", [True, False])
def test_ascend_dual_bank_sparse_attention_tier1_and_tier3_parity(use_sink: bool, is_sparse: bool):
    torch.manual_seed(42)
    m, h, d = 5, 8, 64
    swa_n, g_n = 20, 24
    scale = d ** -0.5

    q = torch.randn(m, h, d, dtype=torch.bfloat16)
    swa_kv = torch.randn(swa_n, 1, d, dtype=torch.bfloat16)
    g_kv = torch.randn(g_n, 1, d, dtype=torch.bfloat16)
    swa_idx = torch.randint(-1, swa_n, (m, 12), dtype=torch.int32)
    if is_sparse:
        g_idx = torch.randint(-1, g_n, (m, 10), dtype=torch.int32)
        dense_lengths = None
    else:
        g_idx = torch.arange(g_n + 4, dtype=torch.int32).unsqueeze(0).expand(m, -1).contiguous()
        dense_lengths = torch.tensor([6, 12, 18, 24, 9], dtype=torch.int32)

    valid_mask = torch.tensor([True, True, False, True, True], dtype=torch.bool)
    attn_sink = torch.randn(h, dtype=torch.float32) * 0.25 if use_sink else None

    ref = dual_bank_sparse_attention_torch(
        q,
        swa_kv,
        swa_idx,
        g_kv,
        g_idx,
        scale,
        attn_sink=attn_sink,
        valid_mask=valid_mask,
        is_sparse=is_sparse,
        dense_lengths=dense_lengths,
    )

    # Verify Tier-1 single-base Ascend C dispatch path via injected exact mock kernel
    out_t1, name_t1 = ascend_dual_bank_sparse_attention(
        q,
        swa_kv,
        swa_idx,
        g_kv,
        g_idx,
        scale,
        attn_sink=attn_sink,
        valid_mask=valid_mask,
        is_sparse=is_sparse,
        dense_lengths=dense_lengths,
        native_sparse_fn=_mock_prefill_attn_varlen_sparse,
    )
    assert name_t1 == "ascend_950dt_flash_mla_sparse"
    assert torch.equal(out_t1[2], torch.zeros_like(out_t1[2]))  # masked row zeroed
    err_t1 = (out_t1.float() - ref.float()).abs().max().item()
    assert err_t1 < 1e-3, f"Tier-1 parity drift: {err_t1}"

    # Verify Tier-3 portable exact path via top-level `dual_bank_sparse_attention(..., backend='ascend_950dt')`
    out_t3, name_t3 = dual_bank_sparse_attention(
        q,
        swa_kv,
        swa_idx,
        g_kv,
        g_idx,
        scale,
        attn_sink=attn_sink,
        valid_mask=valid_mask,
        is_sparse=is_sparse,
        dense_lengths=dense_lengths,
        backend="ascend_950dt",
    )
    assert name_t3 == "ascend_950dt_torch_exact"
    assert torch.equal(out_t3, ref)

    # Verify single-base packing invariants (+n_S shift and -1 mask on padded row)
    kv_comb, kv_idx = pack_single_base_dual_bank(
        swa_kv, swa_idx, g_kv, g_idx, head_dim=d, valid_mask=valid_mask, is_sparse=is_sparse, dense_lengths=dense_lengths
    )
    assert kv_comb.shape == (swa_n + g_n, 1, d)
    assert (kv_idx[2] == -1).all()


def test_ascend_mqa_logits_fp32_beats_bf16_truncation_and_header_complete():
    # Construct near-tied candidates across 32 indexer heads where sequential BF16 sum drifts
    h_idx, d_idx, g = 32, 16, 8
    q = torch.zeros(1, h_idx, d_idx, dtype=torch.bfloat16)
    k = torch.zeros(g, d_idx, dtype=torch.bfloat16)
    w = torch.ones(1, h_idx, dtype=torch.bfloat16)

    # Head 0 has a large base score (256.0), heads 1..31 add small positive increments (0.5 each)
    # In BF16, 256.0 + 0.5 rounds back to 256.0 (loses all 31 heads!), whereas FP32 sums to 271.5!
    q[0, 0, 0] = 16.0
    q[0, 1:, 1] = 1.0
    k[0, 0] = 16.0
    k[0, 1] = 0.5  # exact FP32 = 256 + 31*0.5 = 271.5
    k[1, 0] = 16.25  # exact FP32 = 260.0 (no small-head contributions)
    k[1, 1] = 0.0

    # Sequential BF16 accumulation (stock DeepGEMM-Ascend bug) wrongly ranks candidate 1 > candidate 0
    bf16_acc = torch.zeros(1, g, dtype=torch.bfloat16)
    for hh in range(h_idx):
        dot = torch.relu((q[:, hh, :] * k).sum(dim=-1)).to(torch.bfloat16)
        bf16_acc = (bf16_acc + dot * w[:, hh : hh + 1]).to(torch.bfloat16)
    assert bf16_acc[0, 1].item() > bf16_acc[0, 0].item()  # BF16 bug flipped order!

    # RedKnot Ascend FP32 MQA reduction preserves exact top-1 ordering (candidate 0 = 271.5 > 260.0)
    fp32_scores = ascend_mqa_logits_fp32(q, k, w, use_relu=True, out_dtype=torch.float32)
    assert abs(fp32_scores[0, 0].item() - 271.5) < 1e-4
    assert abs(fp32_scores[0, 1].item() - 260.0) < 1e-4
    assert int(fp32_scores.argmax(dim=-1).item()) == 0

    # Verify Ascend C SIMD header file exists and exports required symbols
    hdr_path = get_ascendc_mqa_kernel_path()
    assert hdr_path.is_file()
    src = get_ascendc_mqa_kernel_source()
    for sym in ("vf_mqa_logits_reduce", "vf_mqa_logits_store_bf16", "asc_bfloat162float", "asc_loadalign_postupdate", "asc_mula"):
        assert sym in src


def test_ascend_fused_norm_rope_hadamard_fp8_epilogue():
    torch.manual_seed(7)
    x = torch.randn(6, 64, dtype=torch.float32)
    pos = torch.arange(10, 16, dtype=torch.long)
    w = torch.ones(64, dtype=torch.float32)

    # Hadamard transform is orthogonal & self-inverse: H(H(x)) == x
    h_once = hadamard_transform_last_dim(x)
    h_twice = hadamard_transform_last_dim(h_once)
    assert (h_twice - x).abs().max().item() < 1e-5

    # Exact parity against separate rms_norm + apply_rope_tail
    y_ep, scale_none, tag = ascend_fused_norm_rope_kv_epilogue(
        x, pos, norm_weight=w, rope_dim=16, apply_hadamard=False, quantize_fp8=False
    )
    ref = apply_rope_tail(rms_norm(x, weight=w), pos, 16)
    assert tag == "ascend_950dt_epilogue_torch_exact"
    assert scale_none is None
    assert (y_ep - ref).abs().max().item() < 1e-6

    # FP8 quantization roundtrip
    if hasattr(torch, "float8_e4m3fn"):
        y_q, scale, tag_q = ascend_fused_norm_rope_kv_epilogue(
            x, pos, norm_weight=w, rope_dim=16, apply_hadamard=True, quantize_fp8=True
        )
        assert tag_q == "ascend_950dt_epilogue_torch_fp8"
        assert y_q.dtype == torch.float8_e4m3fn
        assert scale is not None and scale.shape == (6,)
        deq = y_q.float() * scale.unsqueeze(-1)
        ref_h = hadamard_transform_last_dim(ref)
        rel_err = (deq - ref_h).abs().mean().item() / ref_h.abs().mean().item()
        assert rel_err < 0.05


def test_warmup_and_end_to_end_v41_stack_ascend_backend_zero_coupling():
    # Warmup with injected mock Ascend C kernel executes all 5 specializations cleanly
    info = warmup_ascend_950dt_kernels(
        device="cpu",
        head_num=8,
        head_dim=64,
        index_n_heads=4,
        index_head_dim=32,
        native_sparse_fn=_mock_prefill_attn_varlen_sparse,
    )
    assert info["warmed"] is True
    assert info["specializations"] == 5
    assert "ascend_950dt_flash_mla_sparse" in info["backends"]

    # Top-level warmup_redknot_kernels gracefully reports non-NPU when no NPU hardware is attached
    info_cpu = warmup_redknot_kernels(device="cpu", backend="ascend_950dt")
    assert info_cpu["platform"] == "ascend_950dt"

    # End-to-end V41AttentionStack under backend="redknot" + kernel_backend="ascend_950dt"
    torch.manual_seed(123)
    cfg = DeepSeekV41FlashConfig.tiny_for_test(sliding_window=16, index_topk=32)
    rk_cfg = RedKnotConfig(
        kernel_backend="ascend_950dt",
        compaction_start_layer=2,
        retained_head_tokens=4,
        retained_tail_tokens=4,
        native_tail_tokens=4,
        selective_block_size=8,
        min_compaction_skip_ratio=0.10,
        min_compaction_skip_rows=4,
    )
    layer_ids = (0, 1, 2, 8, 9, 20, 21)
    std_stack = V41AttentionStack(config=cfg, backend="standard", layer_ids=layer_ids)
    rk_stack = V41AttentionStack(config=cfg, backend="redknot", redknot_config=rk_cfg, layer_ids=layer_ids)
    rk_stack.load_state_dict(std_stack.state_dict())

    h_donor = torch.randn(48, cfg.hidden_size, dtype=torch.float32)
    _, donor_ctx, _ = rk_stack(h_donor, capture_donor=True, capture_source_id="doc-ascend-1")
    assert donor_ctx.capture_view is not None

    # Consumer with shifted prefix reusing donor tokens [0..39] at target [8..47]
    h_cons = torch.cat([torch.randn(8, cfg.hidden_size), h_donor[:40]], dim=0)
    span = ReuseSpan(target_start=8, target_end=48, donor_start=0, donor_end=40, source_id="doc-ascend-1")
    out_rk, cons_ctx, layer_stats = rk_stack(
        h_cons,
        reuse_spans=(span,),
        donor_view=donor_ctx.capture_view,
        enforce_profitability_gate=False,
    )
    assert out_rk.shape == h_cons.shape
    assert torch.isfinite(out_rk).all()
    assert cons_ctx.compaction_plan is not None and cons_ctx.compaction_plan.profitable
    assert any(st.get("kernel_backend") == "ascend_950dt_torch_exact" for st in layer_stats)

    # Zero coupling guarantee verified in a clean subprocess (immune to shared pytest collection)
    import subprocess
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, deepinfer.npu_ops.redknot_ascend_backend, "
                "deepinfer.model_executor.layers.redknot_attention; "
                "bad = [m for m in sys.modules if m.startswith(("
                "'deepinfer.redknot.TransparentModule', 'eval.redknot_multiagent', 'capsule'))]; "
                "assert not bad, f'unexpected coupling: {bad}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
