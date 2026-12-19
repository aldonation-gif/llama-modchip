#pragma once

#include "ggml.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "simd-mappings.h"

#include <stdlib.h>

#define GGML_FA_TILE_Q  64
#define GGML_FA_TILE_KV 64
#define GGML_FA_GQA_MAX 4

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(__AVX512F__)
#define GGML_FA_USE_AVX2 1
#else
#define GGML_FA_USE_AVX2 0
#endif

// Default (LLAMA_MODCHIP_GQA_FA=1) enables GQA batching strictly on non-AVX-512 x86-64 AVX2+FMA+F16C,
// leaving AVX-512 (including L3 NTA Window=2048 & DeepSeek MLA), ARM/SVE/NEON, RISC-V, and MSVC 100% untouched.
// Set LLAMA_MODCHIP_GQA_FA=0 to disable everywhere, or =2 to opt in on AVX-512/ARM/RISC-V.
static inline bool ggml_fa_gqa_is_active(void) {
    const char * e = getenv("LLAMA_MODCHIP_GQA_FA");
    const int mode = e ? atoi(e) : 1;
    return (GGML_FA_USE_AVX2 && mode > 0) || (mode >= 2);
}

// modchip: the GQA decode path also takes batches of up to GGML_FA_GQA_ROWS_MAX query rows (MTP verify, short
// speculative batches): one task per (row, KV head, head group, KV chunk) instead of the per-head generic path, which
// re-reads and re-dequantizes K/V for every query head. MODCHIP_FA_GQA_ROWS=N lowers the limit (=1: single-token only).
#define GGML_FA_GQA_ROWS_MAX 8
static inline int64_t ggml_fa_gqa_rows(void) {
    const char * e = getenv("MODCHIP_FA_GQA_ROWS");
    const int v = (e && e[0] != '\0') ? atoi(e) : GGML_FA_GQA_ROWS_MAX;
    return v < 1 ? 1 : (v > GGML_FA_GQA_ROWS_MAX ? GGML_FA_GQA_ROWS_MAX : v);
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
#define GGML_HC_USE_AVX2 1
#else
#define GGML_HC_USE_AVX2 0
#endif

// Compute GQA head-group batch size for tiled FlashAttention scratch sharing.
static inline int64_t ggml_fa_gqa_blk(
        int64_t neq1, int64_t neq2, int64_t nek2, int64_t nev2, int64_t neq3, int64_t nek3, int64_t nev3) {
    if (neq1 >= GGML_FA_TILE_Q && nek2 > 0 && nek2 == nev2 && nek3 > 0 && nek3 == nev3 && (neq2 % nek2) == 0 && (neq3 % nek3) == 0) {
        const int64_t gqa = neq2 / nek2;
        if (gqa > 1) {
            return gqa < GGML_FA_GQA_MAX ? gqa : GGML_FA_GQA_MAX;
        }
    }
    return 1;
}

static inline size_t ggml_fa_tiled_scratch_floats(int64_t gqa_blk, int64_t DK, int64_t DV, int64_t pad_f32) {
    return (size_t) (gqa_blk * (GGML_FA_TILE_Q * DK + GGML_FA_TILE_Q * GGML_FA_TILE_KV + GGML_FA_TILE_Q * DV)
                     + GGML_FA_TILE_Q * GGML_FA_TILE_KV + GGML_FA_TILE_KV * DV + GGML_FA_TILE_KV * DK + DK + pad_f32);
}

#ifdef __cplusplus

#include <utility>

// convenience functions/macros for use in template calls
// note: these won't be required after the 'traits' lookup table is used.
static inline ggml_fp16_t f32_to_f16(float x) {
    return GGML_CPU_FP32_TO_FP16(x);
}

static inline float f16_to_f32(ggml_fp16_t x) {
    return GGML_CPU_FP16_TO_FP32(x);
}

static inline ggml_bf16_t f32_to_bf16(float x) {
    return GGML_FP32_TO_BF16(x);
}

static inline float bf16_to_f32(ggml_bf16_t x) {
    return GGML_BF16_TO_FP32(x);
}

static inline float i32_to_f32(int32_t x) {
    return x;
}

static inline int32_t f32_to_i32(float x) {
    return x;
}

static inline float f32_to_f32(float x) {
    return x;
}

static inline float f8_e4m3_to_f32(ggml_fp8_e4m3_t x) {
    return ggml_f8_e4m3_to_fp32(x.bits);
}

static inline ggml_fp8_e4m3_t f32_to_f8_e4m3(float x) {
    return { ggml_fp32_to_f8_e4m3(x) };
}

// TODO - merge this into the traits table, after using row-based conversions
template <class T>
struct type_conversion_table;

template <>
struct type_conversion_table<ggml_fp16_t> {
    static constexpr float (*to_f32)(ggml_fp16_t) = f16_to_f32;
    static constexpr ggml_fp16_t (*from_f32)(float) = f32_to_f16;
};

template <>
struct type_conversion_table<float> {
    static constexpr float (*to_f32)(float) = f32_to_f32;
    static constexpr float (*from_f32)(float) = f32_to_f32;
};

template <>
struct type_conversion_table<ggml_bf16_t> {
    static constexpr float (*to_f32)(ggml_bf16_t) = bf16_to_f32;
    static constexpr ggml_bf16_t (*from_f32)(float) = f32_to_bf16;
};

template <>
struct type_conversion_table<ggml_fp8_e4m3_t> {
    static constexpr float (*to_f32)(ggml_fp8_e4m3_t) = f8_e4m3_to_f32;
    static constexpr ggml_fp8_e4m3_t (*from_f32)(float) = f32_to_f8_e4m3;
};

template <>
struct type_conversion_table<int32_t> {
    static constexpr float (*to_f32)(int32_t) = i32_to_f32;
    static constexpr int32_t (*from_f32)(float) = f32_to_i32;
};

static std::pair<int64_t, int64_t> get_thread_range(const struct ggml_compute_params * params, const struct ggml_tensor * src0) {
    const int64_t ith = params->ith;
    const int64_t nth = params->nth;

    const int64_t nr  = ggml_nrows(src0);

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    return {ir0, ir1};
}

struct ggml_fa_tile_config {
    static constexpr size_t Q  = GGML_FA_TILE_Q;
    static constexpr size_t KV = GGML_FA_TILE_KV;
};

#endif
