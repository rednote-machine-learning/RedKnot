// =============================================================================
// RedKnot-MLA Ascend 950DT (CANN 9.3, Da Vinci dav-3510) SIMD FP32 MQA Kernel
//
// Eliminates BF16 accumulation truncation drift during multi-head sparse MQA
// indexer logit reduction (`mqa_logits.hpp`), preserving exact FP32 top-512
// candidate ordering after Layer-3 boundary compaction at zero latency cost.
//
// Pipeline inside Da Vinci AI Vector (AIV) Unified Buffer (UB) SRAM:
//   1. Promote per-head BF16 scalar weights via `asc_bfloat162float`.
//   2. Unroll aligned FP32 UB vector loads (`asc_loadalign_postupdate`) into
//      split low/high FP32 accumulators (`sum_lo`, `sum_hi` under `mask_b32`).
//   3. Fuse optional ReLU (`asc_relu`) and vector FMA (`asc_mula`) strictly in
//      FP32 across all `num_heads` indexer heads.
//   4. Round from FP32 back to BF16 only at final UB store
//      (`vf_mqa_logits_store_bf16`).
// =============================================================================
#pragma once

#include <cstdint>

#if defined(__CCE_KT_TEST__) || defined(__DAV_C220__) || defined(__DAV_C310__) || defined(__ASCENDC__)
#define REDKNOT_ASCEND_SIMD_VF __simd_vf__
#else
#define REDKNOT_ASCEND_SIMD_VF inline
#endif

namespace redknot::ascend950dt {

#if defined(__CCE_KT_TEST__) || defined(__DAV_C220__) || defined(__DAV_C310__) || defined(__ASCENDC__)

// Vectorized FP32 store -> BF16 UB output epilogue (128 FP32 lanes per block).
REDKNOT_ASCEND_SIMD_VF void vf_mqa_logits_store_bf16(
    __ubuf__ bfloat16_t* dst_bf16,
    const __ubuf__ float* src_f32,
    int32_t num_elems) {
    constexpr int32_t kVecF32 = 64;  // 256B UB vector width (64 x FP32)
    int32_t offset = 0;
    for (; offset + 2 * kVecF32 <= num_elems; offset += 2 * kVecF32) {
        auto mask_b32 = asc_create_mask_b32(kVecF32);
        auto v_lo = asc_loadalign_postupdate<float>(src_f32 + offset, kVecF32);
        auto v_hi = asc_loadalign_postupdate<float>(src_f32 + offset + kVecF32, kVecF32);
        auto b_lo = asc_float2bfloat16(mask_b32, v_lo);
        auto b_hi = asc_float2bfloat16(mask_b32, v_hi);
        asc_storealign(dst_bf16 + offset, b_lo);
        asc_storealign(dst_bf16 + offset + kVecF32, b_hi);
    }
    for (; offset < num_elems; ++offset) {
        dst_bf16[offset] = asc_float2bfloat16_scalar(src_f32[offset]);
    }
}

// SIMD FP32 sparse MQA logit reduction across `num_heads` indexer heads.
//   head_dots_f32 : [num_heads, seq_tile] FP32 dot products in UB SRAM
//   weights_bf16  : [num_heads]           BF16 per-head indexer weights
//   out_f32       : [seq_tile]            FP32 workspace accumulator in UB SRAM
//   out_bf16      : [seq_tile]            final BF16 logits in UB SRAM (optional)
template <bool kApplyRelu = true, bool kStoreBf16 = true>
REDKNOT_ASCEND_SIMD_VF void vf_mqa_logits_reduce(
    __ubuf__ float* out_f32,
    __ubuf__ bfloat16_t* out_bf16,
    const __ubuf__ float* head_dots_f32,
    const __ubuf__ bfloat16_t* weights_bf16,
    int32_t num_heads,
    int32_t seq_tile) {
    constexpr int32_t kVecF32 = 64;
    const auto mask_b32 = asc_create_mask_b32(kVecF32);

    // Process 128 sequence elements per unrolled iteration using split sum_lo / sum_hi.
    int32_t col = 0;
    for (; col + 2 * kVecF32 <= seq_tile; col += 2 * kVecF32) {
        auto sum_lo = asc_dup_f32(mask_b32, 0.0f);
        auto sum_hi = asc_dup_f32(mask_b32, 0.0f);

        for (int32_t h = 0; h < num_heads; ++h) {
            const float w_f32 = asc_bfloat162float(weights_bf16[h]);
            const __ubuf__ float* row_ptr = head_dots_f32 + h * seq_tile + col;
            auto d_lo = asc_loadalign_postupdate<float>(row_ptr, kVecF32);
            auto d_hi = asc_loadalign_postupdate<float>(row_ptr + kVecF32, kVecF32);
            if constexpr (kApplyRelu) {
                d_lo = asc_relu(mask_b32, d_lo);
                d_hi = asc_relu(mask_b32, d_hi);
            }
            sum_lo = asc_mula(mask_b32, sum_lo, d_lo, w_f32);
            sum_hi = asc_mula(mask_b32, sum_hi, d_hi, w_f32);
        }

        asc_storealign(out_f32 + col, sum_lo);
        asc_storealign(out_f32 + col + kVecF32, sum_hi);
    }

    // Scalar tail for non-128-aligned sequence remainder.
    for (; col < seq_tile; ++col) {
        float acc = 0.0f;
        for (int32_t h = 0; h < num_heads; ++h) {
            const float w_f32 = asc_bfloat162float(weights_bf16[h]);
            float d_val = head_dots_f32[h * seq_tile + col];
            if constexpr (kApplyRelu) {
                d_val = d_val > 0.0f ? d_val : 0.0f;
            }
            acc += d_val * w_f32;
        }
        out_f32[col] = acc;
    }

    if constexpr (kStoreBf16) {
        if (out_bf16 != nullptr) {
            vf_mqa_logits_store_bf16(out_bf16, out_f32, seq_tile);
        }
    }
}

#else

// Portable C++ host reference matching exact FP32 accumulation semantics.
template <bool kApplyRelu = true>
inline void vf_mqa_logits_reduce_host_ref(
    float* out_f32,
    const float* head_dots_f32,
    const float* weights_f32,
    int32_t num_heads,
    int32_t seq_tile) {
    for (int32_t col = 0; col < seq_tile; ++col) {
        float acc = 0.0f;
        for (int32_t h = 0; h < num_heads; ++h) {
            float d_val = head_dots_f32[h * seq_tile + col];
            if constexpr (kApplyRelu) {
                d_val = d_val > 0.0f ? d_val : 0.0f;
            }
            acc += d_val * weights_f32[h];
        }
        out_f32[col] = acc;
    }
}

#endif

}  // namespace redknot::ascend950dt
