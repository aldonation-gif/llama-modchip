#pragma once

// SOTA AVX2 + FMA + F16C FlashAttention kernels for GGML CPU backend
// Accelerates both Prefill (tiled FlashAttention) and Decode (one_chunk / Split-KV)
// for F16, F32, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL (symmetric and asymmetric KV).

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#undef GGML_COMMON_DECL_CPP
#include "ggml-cpu-impl.h"
#include "simd-mappings.h"

#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(__AVX512F__)

static inline float fa_fp16_to_fp32(ggml_fp16_t h) {
    return _cvtsh_ss(h);
}

static inline void fa_avx2_transpose_8x8_ps(
        __m256 & r0, __m256 & r1, __m256 & r2, __m256 & r3,
        __m256 & r4, __m256 & r5, __m256 & r6, __m256 & r7) {
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
    r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
    r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
    r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
    r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
    r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
    r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
    r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// Fast AVX2 check whether an entire [tile_rows x kv_tile] FP16 mask slice is -INFINITY (0xFC00),
// avoiding scalar FP16->FP32 conversion for skipped SWA / upper-triangle tiles.
static inline bool fa_avx2_mask_all_neginf_f16(
        const ggml_tensor * mask,
        int iq1, int iq2, int iq3, int tile_rows,
        int64_t ic, int kv_tile) {
    const __m256i v_neginf = _mm256_set1_epi16((short) 0xFC00);
    const int64_t m_nb1 = mask->nb[1];
    const char * m_base = (const char *) mask->data
        + iq1 * m_nb1
        + (iq2 % mask->ne[2]) * mask->nb[2]
        + (iq3 % mask->ne[3]) * mask->nb[3];

    for (int tq = 0; tq < tile_rows; ++tq) {
        const ggml_fp16_t * mp = (const ggml_fp16_t *) (m_base + tq * m_nb1) + ic;
        int tk = 0;
        for (; tk + 16 <= kv_tile; tk += 16) {
            const __m256i v  = _mm256_loadu_si256((const __m256i *) (mp + tk));
            const __m256i eq = _mm256_cmpeq_epi16(v, v_neginf);
            if (_mm256_movemask_epi8(eq) != -1) {
                return false;
            }
        }
        for (; tk < kv_tile; ++tk) {
            if (mp[tk] != (ggml_fp16_t) 0xFC00) {
                return false;
            }
        }
    }
    return true;
}

static inline bool fa_avx2_mask8_all_neginf_f16(const ggml_fp16_t * mp) {
    const __m128i v_neginf = _mm_set1_epi16((short) 0xFC00);
    const __m128i v = _mm_loadu_si128((const __m128i *) mp);
    return _mm_movemask_epi8(_mm_cmpeq_epi16(v, v_neginf)) == 0xFFFF;
}

static inline float fa_avx2_hsum_ps(__m256 v) {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline __m256 fa_avx2_exp_ps(__m256 x) {
    const __m256 v_min   = _mm256_set1_ps(-87.33654475f);
    const __m256 v_max   = _mm256_set1_ps(88.37626266f);
    const __m256 v_log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 v_ln2hi = _mm256_set1_ps(-0.693145751953125f);
    const __m256 v_ln2lo = _mm256_set1_ps(-1.42860682030941723212e-6f);
    const __m256 v_one   = _mm256_set1_ps(1.0f);
    const __m256 v_c2    = _mm256_set1_ps(0.5f);
    const __m256 v_c3    = _mm256_set1_ps(0.16666666666666666f);
    const __m256 v_c4    = _mm256_set1_ps(0.041666666666666664f);
    const __m256 v_c5    = _mm256_set1_ps(0.008333333333333333f);
    const __m256 v_c6    = _mm256_set1_ps(0.001388888888888889f);

    const __m256 m_nan     = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    const __m256 underflow = _mm256_cmp_ps(x, v_min, _CMP_LT_OQ);
    const __m256 xc = _mm256_min_ps(_mm256_max_ps(x, v_min), v_max);
    const __m256 n  = _mm256_round_ps(_mm256_mul_ps(xc, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 f = _mm256_fmadd_ps(n, v_ln2hi, xc);
    f = _mm256_fmadd_ps(n, v_ln2lo, f);

    __m256 p = _mm256_fmadd_ps(v_c6, f, v_c5);
    p = _mm256_fmadd_ps(p, f, v_c4);
    p = _mm256_fmadd_ps(p, f, v_c3);
    p = _mm256_fmadd_ps(p, f, v_c2);
    p = _mm256_fmadd_ps(p, f, v_one);
    p = _mm256_fmadd_ps(p, f, v_one);

    const __m256i ni    = _mm256_cvtps_epi32(n);
    const __m256i pow2i = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    const __m256  res   = _mm256_mul_ps(p, _mm256_castsi256_ps(pow2i));
    return _mm256_blendv_ps(_mm256_andnot_ps(underflow, res), x, m_nan);
}

// fa_avx2_exp_ps with the lanes below v_min computed on 0 instead of v_min. Their result is masked to 0 either way,
// and for x = -inf the clamped lane gives 2^-126 * p with p just below 1: a denormal, whose multiply costs a microcode
// assist on the E-cores. Same values.
static inline __m256 fa_avx2_exp_ps_nodn(__m256 x) {
    const __m256 v_min   = _mm256_set1_ps(-87.33654475f);
    const __m256 v_max   = _mm256_set1_ps(88.37626266f);
    const __m256 v_log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 v_ln2hi = _mm256_set1_ps(-0.693145751953125f);
    const __m256 v_ln2lo = _mm256_set1_ps(-1.42860682030941723212e-6f);
    const __m256 v_one   = _mm256_set1_ps(1.0f);
    const __m256 v_c2    = _mm256_set1_ps(0.5f);
    const __m256 v_c3    = _mm256_set1_ps(0.16666666666666666f);
    const __m256 v_c4    = _mm256_set1_ps(0.041666666666666664f);
    const __m256 v_c5    = _mm256_set1_ps(0.008333333333333333f);
    const __m256 v_c6    = _mm256_set1_ps(0.001388888888888889f);

    const __m256 m_nan     = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    const __m256 underflow = _mm256_cmp_ps(x, v_min, _CMP_LT_OQ);
    const __m256 xc = _mm256_blendv_ps(_mm256_min_ps(_mm256_max_ps(x, v_min), v_max), _mm256_setzero_ps(), underflow);
    const __m256 n  = _mm256_round_ps(_mm256_mul_ps(xc, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 f = _mm256_fmadd_ps(n, v_ln2hi, xc);
    f = _mm256_fmadd_ps(n, v_ln2lo, f);

    __m256 p = _mm256_fmadd_ps(v_c6, f, v_c5);
    p = _mm256_fmadd_ps(p, f, v_c4);
    p = _mm256_fmadd_ps(p, f, v_c3);
    p = _mm256_fmadd_ps(p, f, v_c2);
    p = _mm256_fmadd_ps(p, f, v_one);
    p = _mm256_fmadd_ps(p, f, v_one);

    const __m256i ni    = _mm256_cvtps_epi32(n);
    const __m256i pow2i = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    const __m256  res   = _mm256_mul_ps(p, _mm256_castsi256_ps(pow2i));
    return _mm256_blendv_ps(_mm256_andnot_ps(underflow, res), x, m_nan);
}

static inline void fa_avx2_scale_f32(int64_t n, float * GGML_RESTRICT y, float s) {
    const __m256 vs = _mm256_set1_ps(s);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), vs));
    }
    for (; i < n; ++i) {
        y[i] *= s;
    }
}

// modchip: the UE4M3 scales of NVFP4 as ggml_ue4m3_to_fp32 gives them, from a table (that one calls ldexpf)
static inline const float * fa_ue4m3_lut() {
    static const struct lut_t {
        float v[256];
        lut_t() {
            for (int i = 0; i < 256; ++i) {
                v[i] = ggml_ue4m3_to_fp32((uint8_t) i);
            }
        }
    } t;
    return t.v;
}

// modchip: the K/V cache types with int8 paths: 0 q8_0, 1 q4_0, 2 nvfp4; -1 none
static inline int fa_avx2_kv_i8_kind(ggml_type t) {
    return t == GGML_TYPE_Q8_0 ? 0 : t == GGML_TYPE_Q4_0 ? 1 : t == GGML_TYPE_NVFP4 ? 2 : -1;
}

// modchip: the 32 values ib*32.. of a q8_0 / q4_0 / nvfp4 (KT 0/1/2) row as int8 in value order, exact, and their scales
// per int32 lane of a vpdpbusd over them: lanes 0-3 hold values 0-15, lanes 4-7 values 16-31 (the two NVFP4 groups of
// 16). q4_0: nibble - 8. NVFP4: 2 x E2M1 in -12..12; with the scale of ggml_ue4m3_to_fp32 (which has the 0.5)
template <int KT>
static inline __m256i fa_avx2_row_chunk_i8(const void * vx, int64_t ib, __m256 * dv, const float * ue) {
    if (KT == 0) {
        const block_q8_0 * b = (const block_q8_0 *) vx + ib;
        *dv = _mm256_set1_ps(fa_fp16_to_fp32(b->d));
        return _mm256_loadu_si256((const __m256i *) b->qs);
    }
    const __m128i m4 = _mm_set1_epi8(0x0F);
    if (KT == 1) {
        const block_q4_0 * b = (const block_q4_0 *) vx + ib;
        *dv = _mm256_set1_ps(fa_fp16_to_fp32(b->d));
        const __m128i x = _mm_loadu_si128((const __m128i *) b->qs);
        const __m256i u = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(x, 4), m4), _mm_and_si128(x, m4));
        return _mm256_sub_epi8(u, _mm256_set1_epi8(8));
    }
    const block_nvfp4 * b = (const block_nvfp4 *) vx + ib/2;
    const int c = (int) (ib & 1);
    *dv = _mm256_set_m128(_mm_set1_ps(ue[b->d[2*c + 1]]), _mm_set1_ps(ue[b->d[2*c]]));
    const __m128i x  = _mm_loadu_si128((const __m128i *) (b->qs + 16*c));
    const __m128i lo = _mm_and_si128(x, m4);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), m4);
    const __m256i lut = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                         0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    return _mm256_shuffle_epi8(lut, _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi)));
}

// Shared K-row dot product across G (1..4) Q8_0 query heads for GQA decode. modchip: the K row q8_0, q4_0 or nvfp4 (KT),
// converted to int8 once per 32 values for all the heads; per int32 lane the K scale (two per 32 values for nvfp4)
template <int G, int KT>
static inline void fa_avx2_kq_vec_dot_q8_0_gqa_t(
        int64_t DK,
        const void * GGML_RESTRICT vk,
        const void * const * q_ptrs,
        float * GGML_RESTRICT s_out) {
    const block_q8_0 * bq[G];
    __m256 acc[G];
    for (int g = 0; g < G; ++g) {
        bq[g] = (const block_q8_0 *) q_ptrs[g];
        acc[g] = _mm256_setzero_ps();
    }
    const float * ue = KT == 2 ? fa_ue4m3_lut() : nullptr;
    const int64_t nb = DK / QK8_0;
#if !defined(__AVXVNNI__)
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    for (int64_t ib = 0; ib < nb; ++ib) {
        __m256 dk;
        const __m256i qk = fa_avx2_row_chunk_i8<KT>(vk, ib, &dk, ue);
        const __m256i ak = _mm256_sign_epi8(qk, qk);
        for (int g = 0; g < G; ++g) {
            const float dq = fa_fp16_to_fp32(bq[g][ib].d);
            const __m256i qv = _mm256_loadu_si256((const __m256i *) bq[g][ib].qs);
            const __m256i sq = _mm256_sign_epi8(qv, qk);
#if defined(__AVXVNNI__)
            const __m256i dot32 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ak, sq);
#else
            const __m256i dot16 = _mm256_maddubs_epi16(ak, sq);
            const __m256i dot32 = _mm256_madd_epi16(dot16, ones);
#endif
            acc[g] = _mm256_fmadd_ps(_mm256_mul_ps(dk, _mm256_set1_ps(dq)), _mm256_cvtepi32_ps(dot32), acc[g]);
        }
    }
    for (int g = 0; g < G; ++g) {
        s_out[g] = fa_avx2_hsum_ps(acc[g]);
    }
}

template <int KT>
static inline void fa_avx2_kq_vec_dot_gqa_kt(int64_t DK, const void * vk, const void * const * q_ptrs, int g_cnt, float * s_out) {
    switch (g_cnt) {
        case 1: fa_avx2_kq_vec_dot_q8_0_gqa_t<1, KT>(DK, vk, q_ptrs, s_out); return;
        case 2: fa_avx2_kq_vec_dot_q8_0_gqa_t<2, KT>(DK, vk, q_ptrs, s_out); return;
        case 3: fa_avx2_kq_vec_dot_q8_0_gqa_t<3, KT>(DK, vk, q_ptrs, s_out); return;
        case 4: fa_avx2_kq_vec_dot_q8_0_gqa_t<4, KT>(DK, vk, q_ptrs, s_out); return;
        default: break;
    }
}

// kind: fa_avx2_kv_i8_kind of the K type (0..2); the queries are q8_0
static inline void fa_avx2_kq_vec_dot_q8_0_gqa(
        int64_t DK,
        const void * GGML_RESTRICT vk,
        const void * const * q_ptrs,
        int g_cnt,
        float * GGML_RESTRICT s_out,
        int kind = 0) {
    switch (kind) {
        case 0: fa_avx2_kq_vec_dot_gqa_kt<0>(DK, vk, q_ptrs, g_cnt, s_out); return;
        case 1: fa_avx2_kq_vec_dot_gqa_kt<1>(DK, vk, q_ptrs, g_cnt, s_out); return;
        case 2: fa_avx2_kq_vec_dot_gqa_kt<2>(DK, vk, q_ptrs, g_cnt, s_out); return;
        default: break;
    }
}

static inline void fa_avx2_pack_mask_f16(
        const ggml_tensor * mask,
        int iq1, int iq2, int iq3, int tile_rows,
        int64_t ic, int kv_tile, int kv_tile_sz, float slope,
        float * GGML_RESTRICT mask32) {
    const __m256 v_slope = _mm256_set1_ps(slope);
    const int64_t m_nb1 = mask->nb[1];
    const char * m_base = (const char *) mask->data
        + iq1 * m_nb1
        + (iq2 % mask->ne[2]) * mask->nb[2]
        + (iq3 % mask->ne[3]) * mask->nb[3];

    for (int tq = 0; tq < tile_rows; ++tq) {
        const ggml_fp16_t * mp = (const ggml_fp16_t *) (m_base + tq * m_nb1) + ic;
        float * dst_row = mask32 + tq * kv_tile_sz;
        int tk = 0;
        for (; tk + 8 <= kv_tile; tk += 8) {
            const __m128i h8 = _mm_loadu_si128((const __m128i *) (mp + tk));
            const __m256  f8 = _mm256_mul_ps(_mm256_cvtph_ps(h8), v_slope);
            _mm256_storeu_ps(dst_row + tk, f8);
        }
        for (; tk < kv_tile; ++tk) {
            dst_row[tk] = slope * fa_fp16_to_fp32(mp[tk]);
        }
        for (; tk < kv_tile_sz; ++tk) {
            dst_row[tk] = -INFINITY;
        }
    }
}

// modchip: mask plus the indexed relative bias of one head (FA src[6]/src[7]), times the slope, as the scalar loop of
// the tiled FA computes it (one rounding for the add, one for the product); 8 columns per step with a gather of the bias
// bins. The bins are range checked as there. Returns true when every packed value of the tile is -inf. With rows the
// bias rows of the tile come from there (tile_rows x n_bins, see mc_fa_bias_row) instead of the table.
// With runs (see fa_avx2_bias_runs_enabled) 8 bins b, b-1, ..., b-7 (a row of distances) are one load and a lane reverse,
// 8 equal bins one broadcast, other patterns the gather; the same floats either way.
static inline bool fa_avx2_pack_mask_f16_bias(
        const ggml_tensor * mask, const ggml_tensor * bias, const ggml_tensor * bias_idxs,
        int64_t neq1, int iq1, int iq2, int iq3, int tile_rows,
        int64_t ic, int kv_tile, int kv_tile_sz, float slope,
        float * GGML_RESTRICT mask32, const float * rows, bool runs = false) {
    const int64_t n_bins = bias->ne[0];
    const __m256  v_slope = _mm256_set1_ps(slope);
    const __m256  v_ninf  = _mm256_set1_ps(-INFINITY);
    const __m256i v_zero  = _mm256_setzero_si256();
    const __m256i v_bmax  = _mm256_set1_epi32((int32_t) (n_bins - 1));
    const __m256i v_lane  = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const __m256i v_rev   = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    const __m256i v_ones  = _mm256_set1_epi32(-1);
    __m256 v_vis = _mm256_setzero_ps();
    bool vis = false;
    for (int tq = 0; tq < tile_rows; ++tq) {
        const ggml_fp16_t * mp = (const ggml_fp16_t *) ((const char *) mask->data + (iq1 + tq)*mask->nb[1] +
            (iq2 % mask->ne[2])*mask->nb[2] + (iq3 % mask->ne[3])*mask->nb[3]) + ic;
        const float   * brow = rows ? rows + (size_t) tq * n_bins :
                               (const float *) ((const char *) bias->data + (iq3*neq1 + iq1 + tq)*bias->nb[2] + iq2*bias->nb[1]);
        const int32_t * bins = (const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1 + tq)*bias_idxs->nb[1]) + ic;
        float * dst_row = mask32 + tq * kv_tile_sz;
        int tk = 0;
        for (; tk + 8 <= kv_tile; tk += 8) {
            const __m256i idx = _mm256_loadu_si256((const __m256i *) (bins + tk));
            const __m256i bad = _mm256_or_si256(_mm256_cmpgt_epi32(v_zero, idx), _mm256_cmpgt_epi32(idx, v_bmax));
            GGML_ASSERT(_mm256_testz_si256(bad, bad));
            __m256 b;
            const __m256i first = _mm256_set1_epi32(bins[tk]);
            if (runs && _mm256_testc_si256(_mm256_cmpeq_epi32(_mm256_add_epi32(idx, v_lane), first), v_ones)) {
                b = _mm256_permutevar8x32_ps(_mm256_loadu_ps(brow + bins[tk] - 7), v_rev);
            } else if (runs && _mm256_testc_si256(_mm256_cmpeq_epi32(idx, first), v_ones)) {
                b = _mm256_broadcast_ss(brow + bins[tk]);
            } else {
                b = _mm256_i32gather_ps(brow, idx, 4);
            }
            const __m256 m = _mm256_add_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (mp + tk))), b);
            const __m256 r = _mm256_mul_ps(v_slope, m);
            _mm256_storeu_ps(dst_row + tk, r);
            v_vis = _mm256_or_ps(v_vis, _mm256_cmp_ps(r, v_ninf, _CMP_NEQ_UQ));
        }
        for (; tk < kv_tile; ++tk) {
            GGML_ASSERT(bins[tk] >= 0 && bins[tk] < n_bins);
            float m = fa_fp16_to_fp32(mp[tk]);
            m += brow[bins[tk]];
            dst_row[tk] = slope * m;
            vis |= dst_row[tk] != -INFINITY;
        }
        for (; tk < kv_tile_sz; ++tk) {
            dst_row[tk] = -INFINITY;
        }
    }
    return !vis && _mm256_movemask_ps(v_vis) == 0;
}

static inline __m128i fa_iq4nl_lut128() {
    return _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
}

// Fast AVX2+FMA+F16C row dequantizer (32 elems/iter) for contiguous V rows and K tail rows.
static inline bool fa_avx2_dequant_row(ggml_type type, const void * GGML_RESTRICT src, float * GGML_RESTRICT dst, int64_t n) {
    switch (type) {
        case GGML_TYPE_Q8_0: {
            if ((n % QK8_0) != 0) return false;
            const block_q8_0 * GGML_RESTRICT b = (const block_q8_0 *) src;
            const int64_t nb = n / QK8_0;
            for (int64_t i = 0; i < nb; ++i) {
                const __m256 vd = _mm256_set1_ps(fa_fp16_to_fp32(b[i].d));
                const __m128i q0 = _mm_loadu_si128((const __m128i *) (b[i].qs + 0));
                const __m128i q1 = _mm_loadu_si128((const __m128i *) (b[i].qs + 16));
                float * y = dst + i * 32;
                _mm256_storeu_ps(y + 0,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vd));
                _mm256_storeu_ps(y + 8,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), vd));
                _mm256_storeu_ps(y + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vd));
                _mm256_storeu_ps(y + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), vd));
            }
            return true;
        }
        case GGML_TYPE_NVFP4: {
            // 64 values: 4 groups of 16 E2M1 values (8 low nibbles, then 8 high nibbles), one UE4M3 scale each
            if ((n % QK_NVFP4) != 0) return false;
            const block_nvfp4 * GGML_RESTRICT b = (const block_nvfp4 *) src;
            const __m128i lut  = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
            const __m128i m4   = _mm_set1_epi8(0x0F);
            for (int64_t i = 0; i < n / QK_NVFP4; ++i) {
                for (int s = 0; s < 4; ++s) {
                    const __m256  vd = _mm256_set1_ps(fa_ue4m3_lut()[b[i].d[s]]);
                    const __m128i q  = _mm_loadl_epi64((const __m128i *) (b[i].qs + s * 8));
                    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m4));
                    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
                    float * y = dst + i * 64 + s * 16;
                    _mm256_storeu_ps(y + 0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd));
                    _mm256_storeu_ps(y + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd));
                }
            }
            return true;
        }
        case GGML_TYPE_Q4_0: {
            const block_q4_0 * GGML_RESTRICT b = (const block_q4_0 *) src;
            if ((n % QK4_0) != 0) return false;
            const int64_t nb = n / QK4_0;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fa_fp16_to_fp32(b[i].d);
                const __m256 vd   = _mm256_set1_ps(d);
                const __m256 vmin = _mm256_set1_ps(-8.0f * d);
                const __m128i q = _mm_loadu_si128((const __m128i *) b[i].qs);
                const __m128i lo = _mm_and_si128(q, mask_lo);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo);
                float * y = dst + i * 32;
                _mm256_storeu_ps(y + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vd, vmin));
                _mm256_storeu_ps(y + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), vd, vmin));
                _mm256_storeu_ps(y + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vd, vmin));
                _mm256_storeu_ps(y + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), vd, vmin));
            }
            return true;
        }
        case GGML_TYPE_Q4_1: {
            const block_q4_1 * GGML_RESTRICT b = (const block_q4_1 *) src;
            if ((n % QK4_1) != 0) return false;
            const int64_t nb = n / QK4_1;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            for (int64_t i = 0; i < nb; ++i) {
                const __m256 vd = _mm256_set1_ps(fa_fp16_to_fp32(b[i].data.data.d));
                const __m256 vm = _mm256_set1_ps(fa_fp16_to_fp32(b[i].data.data.m));
                const __m128i q = _mm_loadu_si128((const __m128i *) b[i].qs);
                const __m128i lo = _mm_and_si128(q, mask_lo);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo);
                float * y = dst + i * 32;
                _mm256_storeu_ps(y + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), vd, vm));
                _mm256_storeu_ps(y + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), vd, vm));
                _mm256_storeu_ps(y + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), vd, vm));
                _mm256_storeu_ps(y + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), vd, vm));
            }
            return true;
        }
        case GGML_TYPE_Q5_0: {
            const block_q5_0 * GGML_RESTRICT b = (const block_q5_0 *) src;
            if ((n % QK5_0) != 0) return false;
            const int64_t nb = n / QK5_0;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m256i b0 = _mm256_setr_epi32(1<<0,  1<<1,  1<<2,  1<<3,  1<<4,  1<<5,  1<<6,  1<<7);
            const __m256i b1 = _mm256_setr_epi32(1<<8,  1<<9,  1<<10, 1<<11, 1<<12, 1<<13, 1<<14, 1<<15);
            const __m256i b2 = _mm256_setr_epi32(1<<16, 1<<17, 1<<18, 1<<19, 1<<20, 1<<21, 1<<22, 1<<23);
            const __m256i b3 = _mm256_setr_epi32(1<<24, 1<<25, 1<<26, 1<<27, 1<<28, 1<<29, 1<<30, (int)(1u<<31));
            const __m256i vzero = _mm256_setzero_si256();
            const __m256i v0x10 = _mm256_set1_epi32(0x10);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fa_fp16_to_fp32(b[i].d);
                const __m256 vd   = _mm256_set1_ps(d);
                const __m256 vmin = _mm256_set1_ps(-16.0f * d);
                uint32_t qh;
                memcpy(&qh, b[i].qh, sizeof(qh));
                const __m256i vqh = _mm256_set1_epi32((int) qh);
                const __m128i q = _mm_loadu_si128((const __m128i *) b[i].qs);
                const __m128i lo = _mm_and_si128(q, mask_lo);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo);
                const __m256i x0 = _mm256_or_si256(_mm256_cvtepu8_epi32(lo),                       _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b0), vzero), v0x10));
                const __m256i x1 = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b1), vzero), v0x10));
                const __m256i x2 = _mm256_or_si256(_mm256_cvtepu8_epi32(hi),                       _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b2), vzero), v0x10));
                const __m256i x3 = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b3), vzero), v0x10));
                float * y = dst + i * 32;
                _mm256_storeu_ps(y + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(x0), vd, vmin));
                _mm256_storeu_ps(y + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(x1), vd, vmin));
                _mm256_storeu_ps(y + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(x2), vd, vmin));
                _mm256_storeu_ps(y + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(x3), vd, vmin));
            }
            return true;
        }
        case GGML_TYPE_Q5_1: {
            const block_q5_1 * GGML_RESTRICT b = (const block_q5_1 *) src;
            if ((n % QK5_1) != 0) return false;
            const int64_t nb = n / QK5_1;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m256i b0 = _mm256_setr_epi32(1<<0,  1<<1,  1<<2,  1<<3,  1<<4,  1<<5,  1<<6,  1<<7);
            const __m256i b1 = _mm256_setr_epi32(1<<8,  1<<9,  1<<10, 1<<11, 1<<12, 1<<13, 1<<14, 1<<15);
            const __m256i b2 = _mm256_setr_epi32(1<<16, 1<<17, 1<<18, 1<<19, 1<<20, 1<<21, 1<<22, 1<<23);
            const __m256i b3 = _mm256_setr_epi32(1<<24, 1<<25, 1<<26, 1<<27, 1<<28, 1<<29, 1<<30, (int)(1u<<31));
            const __m256i vzero = _mm256_setzero_si256();
            const __m256i v0x10 = _mm256_set1_epi32(0x10);
            for (int64_t i = 0; i < nb; ++i) {
                const __m256 vd = _mm256_set1_ps(fa_fp16_to_fp32(b[i].data.data.d));
                const __m256 vm = _mm256_set1_ps(fa_fp16_to_fp32(b[i].data.data.m));
                uint32_t qh;
                memcpy(&qh, b[i].qh, sizeof(qh));
                const __m256i vqh = _mm256_set1_epi32((int) qh);
                const __m128i q = _mm_loadu_si128((const __m128i *) b[i].qs);
                const __m128i lo = _mm_and_si128(q, mask_lo);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo);
                const __m256i x0 = _mm256_or_si256(_mm256_cvtepu8_epi32(lo),                       _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b0), vzero), v0x10));
                const __m256i x1 = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b1), vzero), v0x10));
                const __m256i x2 = _mm256_or_si256(_mm256_cvtepu8_epi32(hi),                       _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b2), vzero), v0x10));
                const __m256i x3 = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b3), vzero), v0x10));
                float * y = dst + i * 32;
                _mm256_storeu_ps(y + 0,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(x0), vd, vm));
                _mm256_storeu_ps(y + 8,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(x1), vd, vm));
                _mm256_storeu_ps(y + 16, _mm256_fmadd_ps(_mm256_cvtepi32_ps(x2), vd, vm));
                _mm256_storeu_ps(y + 24, _mm256_fmadd_ps(_mm256_cvtepi32_ps(x3), vd, vm));
            }
            return true;
        }
        case GGML_TYPE_IQ4_NL: {
            const block_iq4_nl * GGML_RESTRICT b = (const block_iq4_nl *) src;
            if ((n % QK4_NL) != 0) return false;
            const int64_t nb = n / QK4_NL;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m128i lut = fa_iq4nl_lut128();
            for (int64_t i = 0; i < nb; ++i) {
                const __m256 vd = _mm256_set1_ps(fa_fp16_to_fp32(b[i].d));
                const __m128i q = _mm_loadu_si128((const __m128i *) b[i].qs);
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, mask_lo));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo));
                float * y = dst + i * 32;
                _mm256_storeu_ps(y + 0,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd));
                _mm256_storeu_ps(y + 8,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd));
                _mm256_storeu_ps(y + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd));
                _mm256_storeu_ps(y + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd));
            }
            return true;
        }
        default:
            return false;
    }
}

// Single-pass fused V dequant + multiply-accumulate across G (1..4) GQA query heads:
// y_ptrs[g][0..n-1] += vs[g] * dequant(vx) without V32 scratch or repeated KV loads.
template <int G>
static inline bool fa_avx2_vec_mad_q_f32_gqa_t(
        ggml_type type, int64_t n, float * const * y_ptrs, const void * GGML_RESTRICT vx, const float * vs) {
    switch (type) {
        case GGML_TYPE_F16: {
            if ((n % 8) != 0) return false;
            const ggml_fp16_t * GGML_RESTRICT xp = (const ggml_fp16_t *) vx;
            __m256 vvs[G];
            for (int g = 0; g < G; ++g) vvs[g] = _mm256_set1_ps(vs[g]);
            for (int64_t i = 0; i < n; i += 8) {
                const __m256 xf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (xp + i)));
                for (int g = 0; g < G; ++g) {
                    float * yi = y_ptrs[g] + i;
                    _mm256_storeu_ps(yi, _mm256_fmadd_ps(xf, vvs[g], _mm256_loadu_ps(yi)));
                }
            }
            return true;
        }
        case GGML_TYPE_F32: {
            if ((n % 8) != 0) return false;
            const float * GGML_RESTRICT xp = (const float *) vx;
            __m256 vvs[G];
            for (int g = 0; g < G; ++g) vvs[g] = _mm256_set1_ps(vs[g]);
            for (int64_t i = 0; i < n; i += 8) {
                const __m256 xf = _mm256_loadu_ps(xp + i);
                for (int g = 0; g < G; ++g) {
                    float * yi = y_ptrs[g] + i;
                    _mm256_storeu_ps(yi, _mm256_fmadd_ps(xf, vvs[g], _mm256_loadu_ps(yi)));
                }
            }
            return true;
        }
        case GGML_TYPE_Q8_0: {
            if ((n % QK8_0) != 0) return false;
            const block_q8_0 * GGML_RESTRICT b = (const block_q8_0 *) vx;
            const int64_t nb = n / QK8_0;
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fa_fp16_to_fp32(b[i].d);
                const __m128i q0 = _mm_loadu_si128((const __m128i *) (b[i].qs + 0));
                const __m128i q1 = _mm_loadu_si128((const __m128i *) (b[i].qs + 16));
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
                const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
                const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
                const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));
                for (int g = 0; g < G; ++g) {
                    const __m256 va = _mm256_set1_ps(vs[g] * d);
                    float * yi = y_ptrs[g] + i * 32;
                    _mm256_storeu_ps(yi + 0,  _mm256_fmadd_ps(f0, va, _mm256_loadu_ps(yi + 0)));
                    _mm256_storeu_ps(yi + 8,  _mm256_fmadd_ps(f1, va, _mm256_loadu_ps(yi + 8)));
                    _mm256_storeu_ps(yi + 16, _mm256_fmadd_ps(f2, va, _mm256_loadu_ps(yi + 16)));
                    _mm256_storeu_ps(yi + 24, _mm256_fmadd_ps(f3, va, _mm256_loadu_ps(yi + 24)));
                }
            }
            return true;
        }
        case GGML_TYPE_Q4_0: {
            if ((n % QK4_0) != 0) return false;
            const block_q4_0 * GGML_RESTRICT b = (const block_q4_0 *) vx;
            const int64_t nb = n / QK4_0;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m128i v8 = _mm_set1_epi8(8);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fa_fp16_to_fp32(b[i].d);
                const __m128i q = _mm_loadu_si128((const __m128i *) b[i].qs);
                const __m128i lo = _mm_sub_epi8(_mm_and_si128(q, mask_lo), v8);
                const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), mask_lo), v8);
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
                const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
                const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
                const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
                for (int g = 0; g < G; ++g) {
                    const __m256 va = _mm256_set1_ps(vs[g] * d);
                    float * yi = y_ptrs[g] + i * 32;
                    _mm256_storeu_ps(yi + 0,  _mm256_fmadd_ps(f0, va, _mm256_loadu_ps(yi + 0)));
                    _mm256_storeu_ps(yi + 8,  _mm256_fmadd_ps(f1, va, _mm256_loadu_ps(yi + 8)));
                    _mm256_storeu_ps(yi + 16, _mm256_fmadd_ps(f2, va, _mm256_loadu_ps(yi + 16)));
                    _mm256_storeu_ps(yi + 24, _mm256_fmadd_ps(f3, va, _mm256_loadu_ps(yi + 24)));
                }
            }
            return true;
        }
        case GGML_TYPE_NVFP4: {
            // 4 groups of 16 E2M1 values per 64-value block (8 low nibbles, then 8 high nibbles), one UE4M3 scale each
            if ((n % QK_NVFP4) != 0) return false;
            const block_nvfp4 * GGML_RESTRICT b = (const block_nvfp4 *) vx;
            const float * ue = fa_ue4m3_lut();
            const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
            const __m128i m4  = _mm_set1_epi8(0x0F);
            for (int64_t i = 0; i < n / QK_NVFP4; ++i) {
                for (int s = 0; s < 4; ++s) {
                    const float   d  = ue[b[i].d[s]];
                    const __m128i q  = _mm_loadl_epi64((const __m128i *) (b[i].qs + s * 8));
                    const __m256  f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(q, m4))));
                    const __m256  f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m4))));
                    for (int g = 0; g < G; ++g) {
                        const __m256 va = _mm256_set1_ps(vs[g] * d);
                        float * yi = y_ptrs[g] + i * 64 + s * 16;
                        _mm256_storeu_ps(yi + 0, _mm256_fmadd_ps(f0, va, _mm256_loadu_ps(yi + 0)));
                        _mm256_storeu_ps(yi + 8, _mm256_fmadd_ps(f1, va, _mm256_loadu_ps(yi + 8)));
                    }
                }
            }
            return true;
        }
        case GGML_TYPE_Q4_1: {
            if ((n % QK4_1) != 0) return false;
            const block_q4_1 * GGML_RESTRICT b = (const block_q4_1 *) vx;
            const int64_t nb = n / QK4_1;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fa_fp16_to_fp32(b[i].data.data.d);
                const float m = fa_fp16_to_fp32(b[i].data.data.m);
                const __m128i q = _mm_loadu_si128((const __m128i *) b[i].qs);
                const __m128i lo = _mm_and_si128(q, mask_lo);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo);
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo));
                const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)));
                const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi));
                const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)));
                for (int g = 0; g < G; ++g) {
                    const __m256 va = _mm256_set1_ps(vs[g] * d);
                    const __m256 vb = _mm256_set1_ps(vs[g] * m);
                    float * yi = y_ptrs[g] + i * 32;
                    _mm256_storeu_ps(yi + 0,  _mm256_fmadd_ps(f0, va, _mm256_add_ps(_mm256_loadu_ps(yi + 0),  vb)));
                    _mm256_storeu_ps(yi + 8,  _mm256_fmadd_ps(f1, va, _mm256_add_ps(_mm256_loadu_ps(yi + 8),  vb)));
                    _mm256_storeu_ps(yi + 16, _mm256_fmadd_ps(f2, va, _mm256_add_ps(_mm256_loadu_ps(yi + 16), vb)));
                    _mm256_storeu_ps(yi + 24, _mm256_fmadd_ps(f3, va, _mm256_add_ps(_mm256_loadu_ps(yi + 24), vb)));
                }
            }
            return true;
        }
        case GGML_TYPE_Q5_0: {
            if ((n % QK5_0) != 0) return false;
            const block_q5_0 * GGML_RESTRICT b = (const block_q5_0 *) vx;
            const int64_t nb = n / QK5_0;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m256i b0 = _mm256_setr_epi32(1<<0,  1<<1,  1<<2,  1<<3,  1<<4,  1<<5,  1<<6,  1<<7);
            const __m256i b1 = _mm256_setr_epi32(1<<8,  1<<9,  1<<10, 1<<11, 1<<12, 1<<13, 1<<14, 1<<15);
            const __m256i b2 = _mm256_setr_epi32(1<<16, 1<<17, 1<<18, 1<<19, 1<<20, 1<<21, 1<<22, 1<<23);
            const __m256i b3 = _mm256_setr_epi32(1<<24, 1<<25, 1<<26, 1<<27, 1<<28, 1<<29, 1<<30, (int)(1u<<31));
            const __m256i vzero = _mm256_setzero_si256();
            const __m256i v16 = _mm256_set1_epi32(16);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fa_fp16_to_fp32(b[i].d);
                uint32_t qh;
                memcpy(&qh, b[i].qh, sizeof(qh));
                const __m256i vqh = _mm256_set1_epi32((int) qh);
                const __m128i q = _mm_loadu_si128((const __m128i *) b[i].qs);
                const __m128i lo = _mm_and_si128(q, mask_lo);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo);
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo),                       _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b0), vzero), v16)));
                const __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b1), vzero), v16)));
                const __m256 f2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi),                       _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b2), vzero), v16)));
                const __m256 f3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b3), vzero), v16)));
                for (int g = 0; g < G; ++g) {
                    const __m256 va = _mm256_set1_ps(vs[g] * d);
                    float * yi = y_ptrs[g] + i * 32;
                    _mm256_storeu_ps(yi + 0,  _mm256_fmadd_ps(f0, va, _mm256_loadu_ps(yi + 0)));
                    _mm256_storeu_ps(yi + 8,  _mm256_fmadd_ps(f1, va, _mm256_loadu_ps(yi + 8)));
                    _mm256_storeu_ps(yi + 16, _mm256_fmadd_ps(f2, va, _mm256_loadu_ps(yi + 16)));
                    _mm256_storeu_ps(yi + 24, _mm256_fmadd_ps(f3, va, _mm256_loadu_ps(yi + 24)));
                }
            }
            return true;
        }
        case GGML_TYPE_Q5_1: {
            if ((n % QK5_1) != 0) return false;
            const block_q5_1 * GGML_RESTRICT b = (const block_q5_1 *) vx;
            const int64_t nb = n / QK5_1;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m256i b0 = _mm256_setr_epi32(1<<0,  1<<1,  1<<2,  1<<3,  1<<4,  1<<5,  1<<6,  1<<7);
            const __m256i b1 = _mm256_setr_epi32(1<<8,  1<<9,  1<<10, 1<<11, 1<<12, 1<<13, 1<<14, 1<<15);
            const __m256i b2 = _mm256_setr_epi32(1<<16, 1<<17, 1<<18, 1<<19, 1<<20, 1<<21, 1<<22, 1<<23);
            const __m256i b3 = _mm256_setr_epi32(1<<24, 1<<25, 1<<26, 1<<27, 1<<28, 1<<29, 1<<30, (int)(1u<<31));
            const __m256i vzero = _mm256_setzero_si256();
            const __m256i v0x10 = _mm256_set1_epi32(0x10);
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fa_fp16_to_fp32(b[i].data.data.d);
                const float m = fa_fp16_to_fp32(b[i].data.data.m);
                uint32_t qh;
                memcpy(&qh, b[i].qh, sizeof(qh));
                const __m256i vqh = _mm256_set1_epi32((int) qh);
                const __m128i q = _mm_loadu_si128((const __m128i *) b[i].qs);
                const __m128i lo = _mm_and_si128(q, mask_lo);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo);
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_cvtepu8_epi32(lo),                       _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b0), vzero), v0x10)));
                const __m256 f1 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b1), vzero), v0x10)));
                const __m256 f2 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_cvtepu8_epi32(hi),                       _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b2), vzero), v0x10)));
                const __m256 f3 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh, b3), vzero), v0x10)));
                for (int g = 0; g < G; ++g) {
                    const __m256 va = _mm256_set1_ps(vs[g] * d);
                    const __m256 vb = _mm256_set1_ps(vs[g] * m);
                    float * yi = y_ptrs[g] + i * 32;
                    _mm256_storeu_ps(yi + 0,  _mm256_add_ps(_mm256_loadu_ps(yi + 0),  _mm256_fmadd_ps(f0, va, vb)));
                    _mm256_storeu_ps(yi + 8,  _mm256_add_ps(_mm256_loadu_ps(yi + 8),  _mm256_fmadd_ps(f1, va, vb)));
                    _mm256_storeu_ps(yi + 16, _mm256_add_ps(_mm256_loadu_ps(yi + 16), _mm256_fmadd_ps(f2, va, vb)));
                    _mm256_storeu_ps(yi + 24, _mm256_add_ps(_mm256_loadu_ps(yi + 24), _mm256_fmadd_ps(f3, va, vb)));
                }
            }
            return true;
        }
        case GGML_TYPE_IQ4_NL: {
            if ((n % QK4_NL) != 0) return false;
            const block_iq4_nl * GGML_RESTRICT b = (const block_iq4_nl *) vx;
            const int64_t nb = n / QK4_NL;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m128i lut = fa_iq4nl_lut128();
            for (int64_t i = 0; i < nb; ++i) {
                const float d = fa_fp16_to_fp32(b[i].d);
                const __m128i q = _mm_loadu_si128((const __m128i *) b[i].qs);
                const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, mask_lo));
                const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo));
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
                const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
                const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
                const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
                for (int g = 0; g < G; ++g) {
                    const __m256 va = _mm256_set1_ps(vs[g] * d);
                    float * yi = y_ptrs[g] + i * 32;
                    _mm256_storeu_ps(yi + 0,  _mm256_fmadd_ps(f0, va, _mm256_loadu_ps(yi + 0)));
                    _mm256_storeu_ps(yi + 8,  _mm256_fmadd_ps(f1, va, _mm256_loadu_ps(yi + 8)));
                    _mm256_storeu_ps(yi + 16, _mm256_fmadd_ps(f2, va, _mm256_loadu_ps(yi + 16)));
                    _mm256_storeu_ps(yi + 24, _mm256_fmadd_ps(f3, va, _mm256_loadu_ps(yi + 24)));
                }
            }
            return true;
        }
        default:
            return false;
    }
}

// modchip: y_ptrs[g][0..n) += vs[m][g] * V row m for the nm q8_0 rows vrow[0..nm), in that order: per q8_0 block the
// scale va = vs[m][g] * d and the FMAs of fa_avx2_vec_mad_q_f32_gqa_t, with the 2 x G accumulators of 16 floats kept in
// registers across the rows. n % 32 == 0, nm <= 8. LD8 (MODCHIP_FA_DEC_VLOAD): each half of 8 int8 is loaded by its
// vpmovsxbd (no 16-byte load + psrldq) and va is broadcast from memory: same values, fewer shuffle uops.
// modchip: VT 1 (q4_0) and 2 (nvfp4) rows the same way, their 16 values of a half converted to int8 and then to float as the
// q8_0 ones (exact); nvfp4 has one scale per half (group of 16), so va per half.
template <int G, bool LD8, int VT>
static inline void fa_avx2_vec_mad_q8_0_gqa_rows_t(int64_t n, float * const * y_ptrs, const char * const * vrow,
                                                    const float (*vs)[GGML_FA_GQA_MAX], int nm) {
    const int64_t nb = n / QK8_0;
    const float * ue = VT == 2 ? fa_ue4m3_lut() : nullptr;
    const __m128i m4  = _mm_set1_epi8(0x0F);
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    for (int64_t i = 0; i < nb; ++i) {
        float va[8][G];
        float vb[8][G];      // nvfp4: the second half
        for (int m = 0; m < nm; ++m) {
            if (VT == 2) {
                const block_nvfp4 * b = (const block_nvfp4 *) vrow[m] + i/2;
                const float d0 = ue[b->d[2*(i & 1)]];
                const float d1 = ue[b->d[2*(i & 1) + 1]];
                for (int g = 0; g < G; ++g) {
                    va[m][g] = vs[m][g] * d0;
                    vb[m][g] = vs[m][g] * d1;
                }
                continue;
            }
            const float d = VT == 1 ? fa_fp16_to_fp32(((const block_q4_0 *) vrow[m])[i].d)
                                    : fa_fp16_to_fp32(((const block_q8_0 *) vrow[m])[i].d);
            for (int g = 0; g < G; ++g) {
                va[m][g] = vs[m][g] * d;
            }
        }
        for (int h = 0; h < 2; ++h) {
            __m256 acc[G][2];
            for (int g = 0; g < G; ++g) {
                acc[g][0] = _mm256_loadu_ps(y_ptrs[g] + i*32 + h*16);
                acc[g][1] = _mm256_loadu_ps(y_ptrs[g] + i*32 + h*16 + 8);
            }
            for (int m = 0; m < nm; ++m) {
                __m256 f0, f1;
                if (VT == 1) {
                    const __m128i x = _mm_loadu_si128((const __m128i *) ((const block_q4_0 *) vrow[m])[i].qs);
                    const __m128i q = _mm_sub_epi8(_mm_and_si128(h ? _mm_srli_epi16(x, 4) : x, m4), _mm_set1_epi8(8));
                    f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
                    f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8)));
                } else if (VT == 2) {
                    const __m128i x = _mm_loadl_epi64((const __m128i *) (((const block_nvfp4 *) vrow[m] + i/2)->qs + (2*(i & 1) + h)*8));
                    f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(x, m4))));
                    f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(x, 4), m4))));
                } else if (LD8) {
                    const int8_t * qs = ((const block_q8_0 *) vrow[m])[i].qs + h*16;
                    f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) qs)));
                    f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (qs + 8))));
                } else {
                    const int8_t * qs = ((const block_q8_0 *) vrow[m])[i].qs + h*16;
                    const __m128i q = _mm_loadu_si128((const __m128i *) qs);
                    f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
                    f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8)));
                }
                const float (*vam)[G] = (VT == 2 && h) ? vb : va;
                for (int g = 0; g < G; ++g) {
                    const __m256 vva = LD8 ? _mm256_broadcast_ss(&vam[m][g]) : _mm256_set1_ps(vam[m][g]);
                    acc[g][0] = _mm256_fmadd_ps(f0, vva, acc[g][0]);
                    acc[g][1] = _mm256_fmadd_ps(f1, vva, acc[g][1]);
                }
            }
            for (int g = 0; g < G; ++g) {
                _mm256_storeu_ps(y_ptrs[g] + i*32 + h*16,     acc[g][0]);
                _mm256_storeu_ps(y_ptrs[g] + i*32 + h*16 + 8, acc[g][1]);
            }
        }
    }
}

template <int VT>
static inline bool fa_avx2_vec_mad_gqa_rows_vt(int g_cnt, int64_t n, float * const * y_ptrs, const char * const * vrow,
                                               const float (*vs)[GGML_FA_GQA_MAX], int nm, bool ld8) {
    if (ld8) {
        switch (g_cnt) {
            case 1: fa_avx2_vec_mad_q8_0_gqa_rows_t<1, true, VT>(n, y_ptrs, vrow, vs, nm); return true;
            case 2: fa_avx2_vec_mad_q8_0_gqa_rows_t<2, true, VT>(n, y_ptrs, vrow, vs, nm); return true;
            case 3: fa_avx2_vec_mad_q8_0_gqa_rows_t<3, true, VT>(n, y_ptrs, vrow, vs, nm); return true;
            case 4: fa_avx2_vec_mad_q8_0_gqa_rows_t<4, true, VT>(n, y_ptrs, vrow, vs, nm); return true;
            default: return false;
        }
    }
    switch (g_cnt) {
        case 1: fa_avx2_vec_mad_q8_0_gqa_rows_t<1, false, VT>(n, y_ptrs, vrow, vs, nm); return true;
        case 2: fa_avx2_vec_mad_q8_0_gqa_rows_t<2, false, VT>(n, y_ptrs, vrow, vs, nm); return true;
        case 3: fa_avx2_vec_mad_q8_0_gqa_rows_t<3, false, VT>(n, y_ptrs, vrow, vs, nm); return true;
        case 4: fa_avx2_vec_mad_q8_0_gqa_rows_t<4, false, VT>(n, y_ptrs, vrow, vs, nm); return true;
        default: return false;
    }
}

// kind: fa_avx2_kv_i8_kind of the V type (0..2)
static inline bool fa_avx2_vec_mad_q8_0_gqa_rows(int g_cnt, int64_t n, float * const * y_ptrs, const char * const * vrow,
                                                 const float (*vs)[GGML_FA_GQA_MAX], int nm, bool ld8, int kind = 0) {
    if ((n % (kind == 2 ? 64 : QK8_0)) != 0 || nm > 8) return false;
    switch (kind) {
        case 0: return fa_avx2_vec_mad_gqa_rows_vt<0>(g_cnt, n, y_ptrs, vrow, vs, nm, ld8);
        case 1: return fa_avx2_vec_mad_gqa_rows_vt<1>(g_cnt, n, y_ptrs, vrow, vs, nm, ld8);
        case 2: return fa_avx2_vec_mad_gqa_rows_vt<2>(g_cnt, n, y_ptrs, vrow, vs, nm, ld8);
        default: return false;
    }
}

static inline bool fa_avx2_vec_mad_q_f32_gqa(
        ggml_type type, int64_t n, int g_cnt, float * const * y_ptrs, const void * GGML_RESTRICT vx, const float * vs) {
    switch (g_cnt) {
        case 1: return fa_avx2_vec_mad_q_f32_gqa_t<1>(type, n, y_ptrs, vx, vs);
        case 2: return fa_avx2_vec_mad_q_f32_gqa_t<2>(type, n, y_ptrs, vx, vs);
        case 3: return fa_avx2_vec_mad_q_f32_gqa_t<3>(type, n, y_ptrs, vx, vs);
        case 4: return fa_avx2_vec_mad_q_f32_gqa_t<4>(type, n, y_ptrs, vx, vs);
        default: return false;
    }
}

static inline bool fa_avx2_vec_mad_q_f32(ggml_type type, int64_t n, float * GGML_RESTRICT y, const void * GGML_RESTRICT vx, float vs) {
    float * yp = y;
    return fa_avx2_vec_mad_q_f32_gqa_t<1>(type, n, &yp, vx, &vs);
}

// Helper: transpose 8 rows x 8 floats and scale/shift across row-scales [d0..d7] and [m0..m7], storing into K_f32[dk_base..dk_base+7][tk..tk+7]
static inline void fa_avx2_store_transposed_scaled_8x8(
        __m256 r0, __m256 r1, __m256 r2, __m256 r3,
        __m256 r4, __m256 r5, __m256 r6, __m256 r7,
        __m256 vd, __m256 vm, bool has_bias,
        float * GGML_RESTRICT dst_k, int64_t kv_tile_sz) {
    fa_avx2_transpose_8x8_ps(r0, r1, r2, r3, r4, r5, r6, r7);
    if (has_bias) {
        r0 = _mm256_fmadd_ps(r0, vd, vm); r1 = _mm256_fmadd_ps(r1, vd, vm);
        r2 = _mm256_fmadd_ps(r2, vd, vm); r3 = _mm256_fmadd_ps(r3, vd, vm);
        r4 = _mm256_fmadd_ps(r4, vd, vm); r5 = _mm256_fmadd_ps(r5, vd, vm);
        r6 = _mm256_fmadd_ps(r6, vd, vm); r7 = _mm256_fmadd_ps(r7, vd, vm);
    } else {
        r0 = _mm256_mul_ps(r0, vd); r1 = _mm256_mul_ps(r1, vd);
        r2 = _mm256_mul_ps(r2, vd); r3 = _mm256_mul_ps(r3, vd);
        r4 = _mm256_mul_ps(r4, vd); r5 = _mm256_mul_ps(r5, vd);
        r6 = _mm256_mul_ps(r6, vd); r7 = _mm256_mul_ps(r7, vd);
    }
    _mm256_storeu_ps(dst_k + 0 * kv_tile_sz, r0);
    _mm256_storeu_ps(dst_k + 1 * kv_tile_sz, r1);
    _mm256_storeu_ps(dst_k + 2 * kv_tile_sz, r2);
    _mm256_storeu_ps(dst_k + 3 * kv_tile_sz, r3);
    _mm256_storeu_ps(dst_k + 4 * kv_tile_sz, r4);
    _mm256_storeu_ps(dst_k + 5 * kv_tile_sz, r5);
    _mm256_storeu_ps(dst_k + 6 * kv_tile_sz, r6);
    _mm256_storeu_ps(dst_k + 7 * kv_tile_sz, r7);
}

// Fused 8-row AVX2+FMA+F16C dequantize + 8x8 in-register transpose into K_f32[DK][kv_tile_sz] + tk.
static inline bool fa_avx2_pack_k_8rows(
        ggml_type k_type,
        const char * const * k_ptrs,
        float * GGML_RESTRICT dst_k_col,
        int64_t DK,
        int64_t kv_tile_sz) {
    switch (k_type) {
        case GGML_TYPE_F16: {
            if ((DK % 8) != 0) return false;
            for (int64_t dk = 0; dk < DK; dk += 8) {
                __m256 r0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) ((const ggml_fp16_t *) k_ptrs[0] + dk)));
                __m256 r1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) ((const ggml_fp16_t *) k_ptrs[1] + dk)));
                __m256 r2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) ((const ggml_fp16_t *) k_ptrs[2] + dk)));
                __m256 r3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) ((const ggml_fp16_t *) k_ptrs[3] + dk)));
                __m256 r4 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) ((const ggml_fp16_t *) k_ptrs[4] + dk)));
                __m256 r5 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) ((const ggml_fp16_t *) k_ptrs[5] + dk)));
                __m256 r6 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) ((const ggml_fp16_t *) k_ptrs[6] + dk)));
                __m256 r7 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) ((const ggml_fp16_t *) k_ptrs[7] + dk)));
                fa_avx2_transpose_8x8_ps(r0, r1, r2, r3, r4, r5, r6, r7);
                float * d = dst_k_col + dk * kv_tile_sz;
                _mm256_storeu_ps(d + 0 * kv_tile_sz, r0);
                _mm256_storeu_ps(d + 1 * kv_tile_sz, r1);
                _mm256_storeu_ps(d + 2 * kv_tile_sz, r2);
                _mm256_storeu_ps(d + 3 * kv_tile_sz, r3);
                _mm256_storeu_ps(d + 4 * kv_tile_sz, r4);
                _mm256_storeu_ps(d + 5 * kv_tile_sz, r5);
                _mm256_storeu_ps(d + 6 * kv_tile_sz, r6);
                _mm256_storeu_ps(d + 7 * kv_tile_sz, r7);
            }
            return true;
        }
        case GGML_TYPE_F32: {
            if ((DK % 8) != 0) return false;
            for (int64_t dk = 0; dk < DK; dk += 8) {
                __m256 r0 = _mm256_loadu_ps((const float *) k_ptrs[0] + dk);
                __m256 r1 = _mm256_loadu_ps((const float *) k_ptrs[1] + dk);
                __m256 r2 = _mm256_loadu_ps((const float *) k_ptrs[2] + dk);
                __m256 r3 = _mm256_loadu_ps((const float *) k_ptrs[3] + dk);
                __m256 r4 = _mm256_loadu_ps((const float *) k_ptrs[4] + dk);
                __m256 r5 = _mm256_loadu_ps((const float *) k_ptrs[5] + dk);
                __m256 r6 = _mm256_loadu_ps((const float *) k_ptrs[6] + dk);
                __m256 r7 = _mm256_loadu_ps((const float *) k_ptrs[7] + dk);
                fa_avx2_transpose_8x8_ps(r0, r1, r2, r3, r4, r5, r6, r7);
                float * d = dst_k_col + dk * kv_tile_sz;
                _mm256_storeu_ps(d + 0 * kv_tile_sz, r0);
                _mm256_storeu_ps(d + 1 * kv_tile_sz, r1);
                _mm256_storeu_ps(d + 2 * kv_tile_sz, r2);
                _mm256_storeu_ps(d + 3 * kv_tile_sz, r3);
                _mm256_storeu_ps(d + 4 * kv_tile_sz, r4);
                _mm256_storeu_ps(d + 5 * kv_tile_sz, r5);
                _mm256_storeu_ps(d + 6 * kv_tile_sz, r6);
                _mm256_storeu_ps(d + 7 * kv_tile_sz, r7);
            }
            return true;
        }
        case GGML_TYPE_Q8_0: {
            if ((DK % QK8_0) != 0) return false;
            const int64_t nb = DK / QK8_0;
            for (int64_t b = 0; b < nb; ++b) {
                const block_q8_0 * b0 = (const block_q8_0 *) k_ptrs[0] + b;
                const block_q8_0 * b1 = (const block_q8_0 *) k_ptrs[1] + b;
                const block_q8_0 * b2 = (const block_q8_0 *) k_ptrs[2] + b;
                const block_q8_0 * b3 = (const block_q8_0 *) k_ptrs[3] + b;
                const block_q8_0 * b4 = (const block_q8_0 *) k_ptrs[4] + b;
                const block_q8_0 * b5 = (const block_q8_0 *) k_ptrs[5] + b;
                const block_q8_0 * b6 = (const block_q8_0 *) k_ptrs[6] + b;
                const block_q8_0 * b7 = (const block_q8_0 *) k_ptrs[7] + b;
                const __m256 vd = _mm256_setr_ps(
                    fa_fp16_to_fp32(b0->d), fa_fp16_to_fp32(b1->d), fa_fp16_to_fp32(b2->d), fa_fp16_to_fp32(b3->d),
                    fa_fp16_to_fp32(b4->d), fa_fp16_to_fp32(b5->d), fa_fp16_to_fp32(b6->d), fa_fp16_to_fp32(b7->d));
                const __m256 vzero = _mm256_setzero_ps();
                for (int g = 0; g < 32; g += 8) {
                    const __m256 r0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (b0->qs + g))));
                    const __m256 r1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (b1->qs + g))));
                    const __m256 r2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (b2->qs + g))));
                    const __m256 r3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (b3->qs + g))));
                    const __m256 r4 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (b4->qs + g))));
                    const __m256 r5 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (b5->qs + g))));
                    const __m256 r6 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (b6->qs + g))));
                    const __m256 r7 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (b7->qs + g))));
                    fa_avx2_store_transposed_scaled_8x8(r0, r1, r2, r3, r4, r5, r6, r7, vd, vzero, false, dst_k_col + (b * 32 + g) * kv_tile_sz, kv_tile_sz);
                }
            }
            return true;
        }
        case GGML_TYPE_Q4_0: {
            if ((DK % QK4_0) != 0) return false;
            const int64_t nb = DK / QK4_0;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            for (int64_t b = 0; b < nb; ++b) {
                const block_q4_0 * bs[8] = {
                    (const block_q4_0 *) k_ptrs[0] + b, (const block_q4_0 *) k_ptrs[1] + b,
                    (const block_q4_0 *) k_ptrs[2] + b, (const block_q4_0 *) k_ptrs[3] + b,
                    (const block_q4_0 *) k_ptrs[4] + b, (const block_q4_0 *) k_ptrs[5] + b,
                    (const block_q4_0 *) k_ptrs[6] + b, (const block_q4_0 *) k_ptrs[7] + b
                };
                const __m256 vd = _mm256_setr_ps(
                    fa_fp16_to_fp32(bs[0]->d), fa_fp16_to_fp32(bs[1]->d), fa_fp16_to_fp32(bs[2]->d), fa_fp16_to_fp32(bs[3]->d),
                    fa_fp16_to_fp32(bs[4]->d), fa_fp16_to_fp32(bs[5]->d), fa_fp16_to_fp32(bs[6]->d), fa_fp16_to_fp32(bs[7]->d));
                const __m256 vmin = _mm256_mul_ps(vd, _mm256_set1_ps(-8.0f));
                __m128i lo[8], hi[8];
                for (int r = 0; r < 8; ++r) {
                    const __m128i q = _mm_loadu_si128((const __m128i *) bs[r]->qs);
                    lo[r] = _mm_and_si128(q, mask_lo);
                    hi[r] = _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo);
                }
                fa_avx2_store_transposed_scaled_8x8(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[0])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[1])),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[2])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[3])),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[4])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[5])),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[6])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[7])),
                    vd, vmin, true, dst_k_col + (b * 32 + 0) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[0], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[1], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[2], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[3], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[4], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[5], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[6], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[7], 8))),
                    vd, vmin, true, dst_k_col + (b * 32 + 8) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[0])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[1])),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[2])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[3])),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[4])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[5])),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[6])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[7])),
                    vd, vmin, true, dst_k_col + (b * 32 + 16) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[0], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[1], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[2], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[3], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[4], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[5], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[6], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[7], 8))),
                    vd, vmin, true, dst_k_col + (b * 32 + 24) * kv_tile_sz, kv_tile_sz);
            }
            return true;
        }
        case GGML_TYPE_Q4_1: {
            if ((DK % QK4_1) != 0) return false;
            const int64_t nb = DK / QK4_1;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            for (int64_t b = 0; b < nb; ++b) {
                const block_q4_1 * bs[8] = {
                    (const block_q4_1 *) k_ptrs[0] + b, (const block_q4_1 *) k_ptrs[1] + b,
                    (const block_q4_1 *) k_ptrs[2] + b, (const block_q4_1 *) k_ptrs[3] + b,
                    (const block_q4_1 *) k_ptrs[4] + b, (const block_q4_1 *) k_ptrs[5] + b,
                    (const block_q4_1 *) k_ptrs[6] + b, (const block_q4_1 *) k_ptrs[7] + b
                };
                const __m256 vd = _mm256_setr_ps(
                    fa_fp16_to_fp32(bs[0]->data.data.d), fa_fp16_to_fp32(bs[1]->data.data.d), fa_fp16_to_fp32(bs[2]->data.data.d), fa_fp16_to_fp32(bs[3]->data.data.d),
                    fa_fp16_to_fp32(bs[4]->data.data.d), fa_fp16_to_fp32(bs[5]->data.data.d), fa_fp16_to_fp32(bs[6]->data.data.d), fa_fp16_to_fp32(bs[7]->data.data.d));
                const __m256 vm = _mm256_setr_ps(
                    fa_fp16_to_fp32(bs[0]->data.data.m), fa_fp16_to_fp32(bs[1]->data.data.m), fa_fp16_to_fp32(bs[2]->data.data.m), fa_fp16_to_fp32(bs[3]->data.data.m),
                    fa_fp16_to_fp32(bs[4]->data.data.m), fa_fp16_to_fp32(bs[5]->data.data.m), fa_fp16_to_fp32(bs[6]->data.data.m), fa_fp16_to_fp32(bs[7]->data.data.m));
                __m128i lo[8], hi[8];
                for (int r = 0; r < 8; ++r) {
                    const __m128i q = _mm_loadu_si128((const __m128i *) bs[r]->qs);
                    lo[r] = _mm_and_si128(q, mask_lo);
                    hi[r] = _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo);
                }
                fa_avx2_store_transposed_scaled_8x8(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[0])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[1])),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[2])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[3])),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[4])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[5])),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[6])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo[7])),
                    vd, vm, true, dst_k_col + (b * 32 + 0) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[0], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[1], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[2], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[3], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[4], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[5], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[6], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo[7], 8))),
                    vd, vm, true, dst_k_col + (b * 32 + 8) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[0])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[1])),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[2])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[3])),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[4])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[5])),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[6])), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi[7])),
                    vd, vm, true, dst_k_col + (b * 32 + 16) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[0], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[1], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[2], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[3], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[4], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[5], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[6], 8))), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi[7], 8))),
                    vd, vm, true, dst_k_col + (b * 32 + 24) * kv_tile_sz, kv_tile_sz);
            }
            return true;
        }
        case GGML_TYPE_Q5_0: {
            if ((DK % QK5_0) != 0) return false;
            const int64_t nb = DK / QK5_0;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m256i b0 = _mm256_setr_epi32(1<<0,  1<<1,  1<<2,  1<<3,  1<<4,  1<<5,  1<<6,  1<<7);
            const __m256i b1 = _mm256_setr_epi32(1<<8,  1<<9,  1<<10, 1<<11, 1<<12, 1<<13, 1<<14, 1<<15);
            const __m256i b2 = _mm256_setr_epi32(1<<16, 1<<17, 1<<18, 1<<19, 1<<20, 1<<21, 1<<22, 1<<23);
            const __m256i b3 = _mm256_setr_epi32(1<<24, 1<<25, 1<<26, 1<<27, 1<<28, 1<<29, 1<<30, (int)(1u<<31));
            const __m256i vzero = _mm256_setzero_si256();
            const __m256i v0x10 = _mm256_set1_epi32(0x10);
            for (int64_t b = 0; b < nb; ++b) {
                const block_q5_0 * bs[8] = {
                    (const block_q5_0 *) k_ptrs[0] + b, (const block_q5_0 *) k_ptrs[1] + b,
                    (const block_q5_0 *) k_ptrs[2] + b, (const block_q5_0 *) k_ptrs[3] + b,
                    (const block_q5_0 *) k_ptrs[4] + b, (const block_q5_0 *) k_ptrs[5] + b,
                    (const block_q5_0 *) k_ptrs[6] + b, (const block_q5_0 *) k_ptrs[7] + b
                };
                const __m256 vd = _mm256_setr_ps(
                    fa_fp16_to_fp32(bs[0]->d), fa_fp16_to_fp32(bs[1]->d), fa_fp16_to_fp32(bs[2]->d), fa_fp16_to_fp32(bs[3]->d),
                    fa_fp16_to_fp32(bs[4]->d), fa_fp16_to_fp32(bs[5]->d), fa_fp16_to_fp32(bs[6]->d), fa_fp16_to_fp32(bs[7]->d));
                const __m256 vmin = _mm256_mul_ps(vd, _mm256_set1_ps(-16.0f));
                __m128i lo[8], hi[8];
                __m256i vqh[8];
                for (int r = 0; r < 8; ++r) {
                    const __m128i q = _mm_loadu_si128((const __m128i *) bs[r]->qs);
                    lo[r] = _mm_and_si128(q, mask_lo);
                    hi[r] = _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo);
                    uint32_t qh;
                    memcpy(&qh, bs[r]->qh, sizeof(qh));
                    vqh[r] = _mm256_set1_epi32((int) qh);
                }
                auto q5_grp = [&](int r, __m128i nib8, __m256i bm) -> __m256 {
                    const __m256i xh = _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh[r], bm), vzero), v0x10);
                    return _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_cvtepu8_epi32(nib8), xh));
                };
                fa_avx2_store_transposed_scaled_8x8(
                    q5_grp(0, lo[0], b0), q5_grp(1, lo[1], b0), q5_grp(2, lo[2], b0), q5_grp(3, lo[3], b0),
                    q5_grp(4, lo[4], b0), q5_grp(5, lo[5], b0), q5_grp(6, lo[6], b0), q5_grp(7, lo[7], b0),
                    vd, vmin, true, dst_k_col + (b * 32 + 0) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    q5_grp(0, _mm_srli_si128(lo[0], 8), b1), q5_grp(1, _mm_srli_si128(lo[1], 8), b1),
                    q5_grp(2, _mm_srli_si128(lo[2], 8), b1), q5_grp(3, _mm_srli_si128(lo[3], 8), b1),
                    q5_grp(4, _mm_srli_si128(lo[4], 8), b1), q5_grp(5, _mm_srli_si128(lo[5], 8), b1),
                    q5_grp(6, _mm_srli_si128(lo[6], 8), b1), q5_grp(7, _mm_srli_si128(lo[7], 8), b1),
                    vd, vmin, true, dst_k_col + (b * 32 + 8) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    q5_grp(0, hi[0], b2), q5_grp(1, hi[1], b2), q5_grp(2, hi[2], b2), q5_grp(3, hi[3], b2),
                    q5_grp(4, hi[4], b2), q5_grp(5, hi[5], b2), q5_grp(6, hi[6], b2), q5_grp(7, hi[7], b2),
                    vd, vmin, true, dst_k_col + (b * 32 + 16) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    q5_grp(0, _mm_srli_si128(hi[0], 8), b3), q5_grp(1, _mm_srli_si128(hi[1], 8), b3),
                    q5_grp(2, _mm_srli_si128(hi[2], 8), b3), q5_grp(3, _mm_srli_si128(hi[3], 8), b3),
                    q5_grp(4, _mm_srli_si128(hi[4], 8), b3), q5_grp(5, _mm_srli_si128(hi[5], 8), b3),
                    q5_grp(6, _mm_srli_si128(hi[6], 8), b3), q5_grp(7, _mm_srli_si128(hi[7], 8), b3),
                    vd, vmin, true, dst_k_col + (b * 32 + 24) * kv_tile_sz, kv_tile_sz);
            }
            return true;
        }
        case GGML_TYPE_Q5_1: {
            if ((DK % QK5_1) != 0) return false;
            const int64_t nb = DK / QK5_1;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m256i b0 = _mm256_setr_epi32(1<<0,  1<<1,  1<<2,  1<<3,  1<<4,  1<<5,  1<<6,  1<<7);
            const __m256i b1 = _mm256_setr_epi32(1<<8,  1<<9,  1<<10, 1<<11, 1<<12, 1<<13, 1<<14, 1<<15);
            const __m256i b2 = _mm256_setr_epi32(1<<16, 1<<17, 1<<18, 1<<19, 1<<20, 1<<21, 1<<22, 1<<23);
            const __m256i b3 = _mm256_setr_epi32(1<<24, 1<<25, 1<<26, 1<<27, 1<<28, 1<<29, 1<<30, (int)(1u<<31));
            const __m256i vzero = _mm256_setzero_si256();
            const __m256i v0x10 = _mm256_set1_epi32(0x10);
            for (int64_t b = 0; b < nb; ++b) {
                const block_q5_1 * bs[8] = {
                    (const block_q5_1 *) k_ptrs[0] + b, (const block_q5_1 *) k_ptrs[1] + b,
                    (const block_q5_1 *) k_ptrs[2] + b, (const block_q5_1 *) k_ptrs[3] + b,
                    (const block_q5_1 *) k_ptrs[4] + b, (const block_q5_1 *) k_ptrs[5] + b,
                    (const block_q5_1 *) k_ptrs[6] + b, (const block_q5_1 *) k_ptrs[7] + b
                };
                const __m256 vd = _mm256_setr_ps(
                    fa_fp16_to_fp32(bs[0]->data.data.d), fa_fp16_to_fp32(bs[1]->data.data.d), fa_fp16_to_fp32(bs[2]->data.data.d), fa_fp16_to_fp32(bs[3]->data.data.d),
                    fa_fp16_to_fp32(bs[4]->data.data.d), fa_fp16_to_fp32(bs[5]->data.data.d), fa_fp16_to_fp32(bs[6]->data.data.d), fa_fp16_to_fp32(bs[7]->data.data.d));
                const __m256 vm = _mm256_setr_ps(
                    fa_fp16_to_fp32(bs[0]->data.data.m), fa_fp16_to_fp32(bs[1]->data.data.m), fa_fp16_to_fp32(bs[2]->data.data.m), fa_fp16_to_fp32(bs[3]->data.data.m),
                    fa_fp16_to_fp32(bs[4]->data.data.m), fa_fp16_to_fp32(bs[5]->data.data.m), fa_fp16_to_fp32(bs[6]->data.data.m), fa_fp16_to_fp32(bs[7]->data.data.m));
                __m128i lo[8], hi[8];
                __m256i vqh[8];
                for (int r = 0; r < 8; ++r) {
                    const __m128i q = _mm_loadu_si128((const __m128i *) bs[r]->qs);
                    lo[r] = _mm_and_si128(q, mask_lo);
                    hi[r] = _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo);
                    uint32_t qh;
                    memcpy(&qh, bs[r]->qh, sizeof(qh));
                    vqh[r] = _mm256_set1_epi32((int) qh);
                }
                auto q5_grp = [&](int r, __m128i nib8, __m256i bm) -> __m256 {
                    const __m256i xh = _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(vqh[r], bm), vzero), v0x10);
                    return _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_cvtepu8_epi32(nib8), xh));
                };
                fa_avx2_store_transposed_scaled_8x8(
                    q5_grp(0, lo[0], b0), q5_grp(1, lo[1], b0), q5_grp(2, lo[2], b0), q5_grp(3, lo[3], b0),
                    q5_grp(4, lo[4], b0), q5_grp(5, lo[5], b0), q5_grp(6, lo[6], b0), q5_grp(7, lo[7], b0),
                    vd, vm, true, dst_k_col + (b * 32 + 0) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    q5_grp(0, _mm_srli_si128(lo[0], 8), b1), q5_grp(1, _mm_srli_si128(lo[1], 8), b1),
                    q5_grp(2, _mm_srli_si128(lo[2], 8), b1), q5_grp(3, _mm_srli_si128(lo[3], 8), b1),
                    q5_grp(4, _mm_srli_si128(lo[4], 8), b1), q5_grp(5, _mm_srli_si128(lo[5], 8), b1),
                    q5_grp(6, _mm_srli_si128(lo[6], 8), b1), q5_grp(7, _mm_srli_si128(lo[7], 8), b1),
                    vd, vm, true, dst_k_col + (b * 32 + 8) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    q5_grp(0, hi[0], b2), q5_grp(1, hi[1], b2), q5_grp(2, hi[2], b2), q5_grp(3, hi[3], b2),
                    q5_grp(4, hi[4], b2), q5_grp(5, hi[5], b2), q5_grp(6, hi[6], b2), q5_grp(7, hi[7], b2),
                    vd, vm, true, dst_k_col + (b * 32 + 16) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    q5_grp(0, _mm_srli_si128(hi[0], 8), b3), q5_grp(1, _mm_srli_si128(hi[1], 8), b3),
                    q5_grp(2, _mm_srli_si128(hi[2], 8), b3), q5_grp(3, _mm_srli_si128(hi[3], 8), b3),
                    q5_grp(4, _mm_srli_si128(hi[4], 8), b3), q5_grp(5, _mm_srli_si128(hi[5], 8), b3),
                    q5_grp(6, _mm_srli_si128(hi[6], 8), b3), q5_grp(7, _mm_srli_si128(hi[7], 8), b3),
                    vd, vm, true, dst_k_col + (b * 32 + 24) * kv_tile_sz, kv_tile_sz);
            }
            return true;
        }
        case GGML_TYPE_IQ4_NL: {
            if ((DK % QK4_NL) != 0) return false;
            const int64_t nb = DK / QK4_NL;
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m128i lut = fa_iq4nl_lut128();
            const __m256 vzero = _mm256_setzero_ps();
            for (int64_t b = 0; b < nb; ++b) {
                const block_iq4_nl * bs[8] = {
                    (const block_iq4_nl *) k_ptrs[0] + b, (const block_iq4_nl *) k_ptrs[1] + b,
                    (const block_iq4_nl *) k_ptrs[2] + b, (const block_iq4_nl *) k_ptrs[3] + b,
                    (const block_iq4_nl *) k_ptrs[4] + b, (const block_iq4_nl *) k_ptrs[5] + b,
                    (const block_iq4_nl *) k_ptrs[6] + b, (const block_iq4_nl *) k_ptrs[7] + b
                };
                const __m256 vd = _mm256_setr_ps(
                    fa_fp16_to_fp32(bs[0]->d), fa_fp16_to_fp32(bs[1]->d), fa_fp16_to_fp32(bs[2]->d), fa_fp16_to_fp32(bs[3]->d),
                    fa_fp16_to_fp32(bs[4]->d), fa_fp16_to_fp32(bs[5]->d), fa_fp16_to_fp32(bs[6]->d), fa_fp16_to_fp32(bs[7]->d));
                __m128i lo[8], hi[8];
                for (int r = 0; r < 8; ++r) {
                    const __m128i q = _mm_loadu_si128((const __m128i *) bs[r]->qs);
                    lo[r] = _mm_shuffle_epi8(lut, _mm_and_si128(q, mask_lo));
                    hi[r] = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), mask_lo));
                }
                fa_avx2_store_transposed_scaled_8x8(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo[0])), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo[1])),
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo[2])), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo[3])),
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo[4])), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo[5])),
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo[6])), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo[7])),
                    vd, vzero, false, dst_k_col + (b * 32 + 0) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo[0], 8))), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo[1], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo[2], 8))), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo[3], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo[4], 8))), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo[5], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo[6], 8))), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo[7], 8))),
                    vd, vzero, false, dst_k_col + (b * 32 + 8) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi[0])), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi[1])),
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi[2])), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi[3])),
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi[4])), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi[5])),
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi[6])), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi[7])),
                    vd, vzero, false, dst_k_col + (b * 32 + 16) * kv_tile_sz, kv_tile_sz);
                fa_avx2_store_transposed_scaled_8x8(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi[0], 8))), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi[1], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi[2], 8))), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi[3], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi[4], 8))), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi[5], 8))),
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi[6], 8))), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi[7], 8))),
                    vd, vzero, false, dst_k_col + (b * 32 + 24) * kv_tile_sz, kv_tile_sz);
            }
            return true;
        }
        default:
            return false;
    }
}

#endif // (__x86_64__ || _M_X64) && __AVX2__ && __FMA__ && __F16C__ && !__AVX512F__
