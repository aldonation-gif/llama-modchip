#include "ops.h"

#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "binary-ops.h"
#include "simd-gemm.h"
#include "ggml.h"
#include "unary-ops.h"
#include "vec.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <regex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include "arch/x86/fa-avx2.h"
#endif

#if GGML_FA_USE_AVX2
static inline void fa_prefetch_t0(const void * p) {
    _mm_prefetch((const char *) p, _MM_HINT_T0);
}
#else
static inline void fa_prefetch_t0(const void * p) {
    (void) p;
}
#endif

// modchip: inkling2 can give FA the relative bias as a lazy descriptor instead of the table (MODCHIP_INK2_BIAS_IN_FA):
// a GGML_OP_CUSTOM node of the table shape [NB + 1, H, T] with MC_FA_LAZY_BIAS_MAGIC in op_params[12] and K in
// op_params[13], whose data starts with the weights in blocks of 8 bins ([NB/8][K][8]), then the K inputs of every
// column c = query*H + head, then the sink logit of every column. FA computes a row where it reads it, with the
// arithmetic of the table (see fused_rel_bias_op in llama-inkling2-fused.h), so the values are the same.
#define MC_FA_LAZY_BIAS_MAGIC 0x4D435242

static bool mc_fa_bias_lazy(const ggml_tensor * bias) {
    return bias && bias->op == GGML_OP_CUSTOM && ggml_get_op_params_i32(bias, 12) == MC_FA_LAZY_BIAS_MAGIC;
}

// out[b] = dot(w[:, b], rc) - sc for the blocks of 8 bins [q0, q1) and the zero pad bin NB: products rounded, added in
// order from +0
static void mc_fa_rel_bias_row_ref(const float * wt, int64_t K, int64_t NB, const float * rc, float sc, float * out,
                                   int64_t q0, int64_t q1) {
    auto bin = [&](int64_t b) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            volatile float pr = (b < NB ? wt[((b/8)*K + k)*8 + b%8] : 0.0f) * rc[k]; // no FMA contraction
            acc = acc + pr;
        }
        out[b] = acc - sc;
    };
    for (int64_t b = q0*8; b < q1*8; ++b) {
        bin(b);
    }
    bin(NB);
}

#if defined(__AVX2__) && defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))
// modchip: MODCHIP_INK2_BIAS_ROWS8=0 interleaves 4 blocks of 8 bins in the bias rows; unset or 1: 8 blocks (faster on
// both core types) on hosts without AVX-512, 2: everywhere. Every block keeps its own chain: same values.
static bool mc_fa_bias_rows8_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_INK2_BIAS_ROWS8");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}

// same values 8 bins at a time, 8 (or 4) blocks interleaved; the empty asm keeps every product rounded
static void mc_fa_rel_bias_row_avx2(const float * wt, int64_t K, int64_t NB, const float * rc, float sc, float * out,
                                    int64_t q0, int64_t q1) {
    const __m256  vs  = _mm256_set1_ps(sc);
    const int64_t nbk = q1;
    int64_t q = q0;
    if (mc_fa_bias_rows8_enabled()) {
        for (; q + 8 <= nbk; q += 8) {
            const float * w0 = wt + q*K*8;
            __m256 a[8];
            for (int b = 0; b < 8; ++b) {
                a[b] = _mm256_setzero_ps();
            }
            for (int64_t k = 0; k < K; ++k) {
                const __m256 vr = _mm256_broadcast_ss(rc + k);
                __m256 p[8];
                for (int b = 0; b < 8; ++b) {
                    p[b] = _mm256_mul_ps(_mm256_loadu_ps(w0 + (b*K + k)*8), vr);
                    __asm__("" : "+x"(p[b]));
                }
                for (int b = 0; b < 8; ++b) {
                    a[b] = _mm256_add_ps(a[b], p[b]);
                }
            }
            for (int b = 0; b < 8; ++b) {
                _mm256_storeu_ps(out + (q + b)*8, _mm256_sub_ps(a[b], vs));
            }
        }
    }
    for (; q + 4 <= nbk; q += 4) {
        const float * w0 = wt + q*K*8;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int64_t k = 0; k < K; ++k) {
            const __m256 vr = _mm256_broadcast_ss(rc + k);
            __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(w0 + (0*K + k)*8), vr);
            __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(w0 + (1*K + k)*8), vr);
            __m256 p2 = _mm256_mul_ps(_mm256_loadu_ps(w0 + (2*K + k)*8), vr);
            __m256 p3 = _mm256_mul_ps(_mm256_loadu_ps(w0 + (3*K + k)*8), vr);
            __asm__("" : "+x"(p0), "+x"(p1), "+x"(p2), "+x"(p3));
            a0 = _mm256_add_ps(a0, p0);
            a1 = _mm256_add_ps(a1, p1);
            a2 = _mm256_add_ps(a2, p2);
            a3 = _mm256_add_ps(a3, p3);
        }
        _mm256_storeu_ps(out + q*8,      _mm256_sub_ps(a0, vs));
        _mm256_storeu_ps(out + q*8 +  8, _mm256_sub_ps(a1, vs));
        _mm256_storeu_ps(out + q*8 + 16, _mm256_sub_ps(a2, vs));
        _mm256_storeu_ps(out + q*8 + 24, _mm256_sub_ps(a3, vs));
    }
    for (; q < nbk; ++q) {
        const float * w0 = wt + q*K*8;
        __m256 a0 = _mm256_setzero_ps();
        for (int64_t k = 0; k < K; ++k) {
            __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(w0 + k*8), _mm256_broadcast_ss(rc + k));
            __asm__("" : "+x"(p0));
            a0 = _mm256_add_ps(a0, p0);
        }
        _mm256_storeu_ps(out + q*8, _mm256_sub_ps(a0, vs));
    }
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        float pr = 0.0f * rc[k];
        __asm__("" : "+x"(pr));
        acc = acc + pr;
    }
    out[NB] = acc - sc;
}
#endif

#if defined(__AVX2__)
// modchip: MODCHIP_INK2_BINS_RANGE=0 scans the bins indices of a lazy bias row one at a time; unset or 1: 8 at a time
// (AVX2 integer min/max) on hosts without AVX-512, 2: everywhere. Same range.
static bool mc_fa_bins_range_avx2_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_INK2_BINS_RANGE");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}
#endif

// [lo, hi) of the distance bins (below the pad bin NB) in a row of n bins indices; lo == hi when every bin is NB
static void mc_fa_bins_range(const int32_t * bins, int64_t n, int32_t NB, int64_t * lo, int64_t * hi) {
    int32_t mn = NB, mx = -1;
    int64_t j = 0;
#if defined(__AVX2__)
    if (n >= 8 && mc_fa_bins_range_avx2_enabled()) {
        // a bin >= NB gives NB to the min and -1 to the max: skipped, as below
        const __m256i vnb = _mm256_set1_epi32(NB);
        const __m256i vm1 = _mm256_set1_epi32(-1);
        __m256i vmn = vnb;
        __m256i vmx = vm1;
        for (; j + 8 <= n; j += 8) {
            const __m256i b  = _mm256_loadu_si256((const __m256i *) (bins + j));
            const __m256i ok = _mm256_cmpgt_epi32(vnb, b);
            vmn = _mm256_min_epi32(vmn, _mm256_blendv_epi8(vnb, b, ok));
            vmx = _mm256_max_epi32(vmx, _mm256_blendv_epi8(vm1, b, ok));
        }
        __m128i m = _mm_min_epi32(_mm256_castsi256_si128(vmn), _mm256_extracti128_si256(vmn, 1));
        __m128i x = _mm_max_epi32(_mm256_castsi256_si128(vmx), _mm256_extracti128_si256(vmx, 1));
        m = _mm_min_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
        x = _mm_max_epi32(x, _mm_shuffle_epi32(x, _MM_SHUFFLE(1, 0, 3, 2)));
        m = _mm_min_epi32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
        x = _mm_max_epi32(x, _mm_shuffle_epi32(x, _MM_SHUFFLE(2, 3, 0, 1)));
        mn = _mm_cvtsi128_si32(m);
        mx = _mm_cvtsi128_si32(x);
    }
#endif
    for (; j < n; ++j) {
        const int32_t b = bins[j];
        if (b < NB) {
            mn = b < mn ? b : mn;
            mx = b > mx ? b : mx;
        }
    }
    *lo = mx < 0 ? 0 : mn;
    *hi = mx < 0 ? 0 : mx + 1;
}

// bias row of the flattened query qi and head h: a pointer into the table, or the row computed into out (n_bins floats);
// a lazy row holds the bins [lo, hi) rounded out to blocks of 8, and the pad bin
static const float * mc_fa_bias_row(const ggml_tensor * bias, int64_t qi, int64_t h, float * out,
                                     int64_t lo = 0, int64_t hi = INT64_MAX) {
    if (!mc_fa_bias_lazy(bias)) {
        return (const float *) ((const char *) bias->data + qi*bias->nb[2] + h*bias->nb[1]);
    }
    const int64_t K  = ggml_get_op_params_i32(bias, 13);
    const int64_t NB = bias->ne[0] - 1;
    const int64_t H  = bias->ne[1];
    const int64_t nc = H * bias->ne[2];
    const float * wt = (const float *) bias->data;
    const int64_t c  = qi*H + h;
    GGML_ASSERT(K > 0 && NB % 8 == 0 && c < nc);
    const int64_t q0 = std::min<int64_t>(lo, NB) / 8;
    const int64_t q1 = hi > lo ? (std::min<int64_t>(hi, NB) + 7) / 8 : q0;
#if defined(__AVX2__) && defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))
    mc_fa_rel_bias_row_avx2(wt, K, NB, wt + NB*K + c*K, wt[NB*K + nc*K + c], out, q0, q1);
#else
    mc_fa_rel_bias_row_ref(wt, K, NB, wt + NB*K + c*K, wt[NB*K + nc*K + c], out, q0, q1);
#endif
    return out;
}

// ggml_compute_forward_dup

static void ggml_compute_forward_dup_same_cont(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));
    GGML_ASSERT(src0->type == dst->type);

    const size_t nb0 = ggml_type_size(src0->type);

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by blocks
    const int nk = ggml_nelements(src0)/ggml_blck_size(src0->type);
    const int dr = (nk + nth - 1) / nth;
    const int k0 = dr * ith;
    const int k1 = MIN(k0 + dr, nk);

    if (k0 < k1) {
        memcpy(
            ((char *)  dst->data + k0*nb0),
            ((char *) src0->data + k0*nb0),
            (k1 - k0) * nb0);
    }
}

template<typename src_t, typename dst_t>
static void ggml_compute_forward_dup_flt(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(!ggml_is_quantized(src0->type) && !ggml_is_quantized(dst->type));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // case: type & row size equal
    if (src0->type == dst->type &&
        ne00 == ne0 &&
        nb00 == ggml_type_size(src0->type) && nb0 == ggml_type_size(dst->type)) {
        // copy by rows
        const size_t rs = ne00*nb00;
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    memcpy(
                        ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03),
                        rs);
                }
            }
        }
        return;
    }

    // case: dst tensor is contiguous
    if (ggml_is_contiguous(dst)) {
        if (nb00 == sizeof(src_t)) {
            if constexpr (std::is_same_v<dst_t, src_t>) {
                // same type
                size_t id = 0;
                const size_t rs = ne00 * nb00;
                char * dst_ptr = (char *) dst->data;

                for (int i03 = 0; i03 < ne03; i03++) {
                    for (int i02 = 0; i02 < ne02; i02++) {
                        id += rs * ir0;
                        for (int i01 = ir0; i01 < ir1; i01++) {
                            const char * src0_ptr = (char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                            memcpy(dst_ptr + id, src0_ptr, rs);
                            id += rs;
                        }
                        id += rs * (ne01 - ir1);
                    }
                }
            } else {
                // casting between non-quantized types
                size_t id = 0;
                dst_t * dst_ptr = (dst_t *) dst->data;

                for (int i03 = 0; i03 < ne03; i03++) {
                    for (int i02 = 0; i02 < ne02; i02++) {
                        id += ne00 * ir0;
                        for (int i01 = ir0; i01 < ir1; i01++) {
                            const src_t * src0_ptr = (src_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                            for (int i00 = 0; i00 < ne00; i00++) {
                                float tmp = type_conversion_table<src_t>::to_f32(src0_ptr[i00]);
                                dst_ptr[id] = type_conversion_table<dst_t>::from_f32(tmp);
                                id++;
                            }
                        }
                        id += ne00 * (ne01 - ir1);
                    }
                }
            }
        } else {
            //printf("%s: this is not optimal - fix me\n", __func__);

            size_t id = 0;
            dst_t * dst_ptr = (dst_t *) dst->data;

            for (int i03 = 0; i03 < ne03; i03++) {
                for (int i02 = 0; i02 < ne02; i02++) {
                    id += ne00 * ir0;
                    for (int i01 = ir0; i01 < ir1; i01++) {
                        for (int i00 = 0; i00 < ne00; i00++) {
                            const src_t * src0_ptr = (src_t *) ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);

                            float tmp = type_conversion_table<src_t>::to_f32(*src0_ptr);
                            dst_ptr[id] = type_conversion_table<dst_t>::from_f32(tmp);
                            id++;
                        }
                    }
                    id += ne00 * (ne01 - ir1);
                }
            }
        }
        return;
    }

    // dst counters
    int64_t i10 = 0;
    int64_t i11 = 0;
    int64_t i12 = 0;
    int64_t i13 = 0;

    if constexpr (std::is_same_v<dst_t, src_t>) {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                i10 += ne00 * ir0;
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const char * src0_ptr = ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              char * dst_ptr  = ((char *)  dst->data + i10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                        memcpy(dst_ptr, src0_ptr, sizeof(dst_t));

                        if (++i10 == ne00) {
                            i10 = 0;
                            if (++i11 == ne01) {
                                i11 = 0;
                                if (++i12 == ne02) {
                                    i12 = 0;
                                    if (++i13 == ne03) {
                                        i13 = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                i10 += ne00 * (ne01 - ir1);
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
            }
        }

    } else {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                i10 += ne00 * ir0;
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const char * src0_ptr = ((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              char * dst_ptr  = ((char *)  dst->data + i10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                        float tmp = type_conversion_table<src_t>::to_f32(*(const src_t *) src0_ptr);
                        *(dst_t *) dst_ptr = type_conversion_table<dst_t>::from_f32(tmp);

                        if (++i10 == ne0) {
                            i10 = 0;
                            if (++i11 == ne1) {
                                i11 = 0;
                                if (++i12 == ne2) {
                                    i12 = 0;
                                    if (++i13 == ne3) {
                                        i13 = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                i10 += ne00 * (ne01 - ir1);
                while (i10 >= ne0) {
                    i10 -= ne0;
                    if (++i11 == ne1) {
                        i11 = 0;
                        if (++i12 == ne2) {
                            i12 = 0;
                            if (++i13 == ne3) {
                                i13 = 0;
                            }
                        }
                    }
                }
            }
        }
    }
}


template<typename src_t>
static void ggml_compute_forward_dup_to_q(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(!ggml_is_quantized(src0->type));

    GGML_TENSOR_UNARY_OP_LOCALS

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    if (ggml_is_contiguous(dst) &&
            nb00 == sizeof(src_t) &&
            ggml_get_type_traits_cpu(dst->type)->from_float) {
        // casting non-quantized types --> intermediate f32 --> quantized
        ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(dst->type)->from_float;
        float * src0_f32 = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

        size_t id = 0;
        size_t rs = nb0 * (ne00 / ggml_blck_size(dst->type));
        char * dst_ptr = (char *) dst->data;

        for (int i03 = 0; i03 < ne03; i03++) {
            for (int i02 = 0; i02 < ne02; i02++) {
                id += rs * ir0;
                for (int i01 = ir0; i01 < ir1; i01++) {
                    const src_t * src0_ptr = (src_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

                    for (int i00 = 0; i00 < ne00; i00++) {
                        src0_f32[i00] = type_conversion_table<src_t>::to_f32(src0_ptr[i00]);
                    }

                    quantize_row_q(src0_f32, dst_ptr + id, ne00);
                    id += rs;
                }
                id += rs * (ne01 - ir1);
            }
        }
    } else {
        // printf("%s %s\n", ggml_type_name(src0->type), ggml_type_name(dst->type));
        GGML_ABORT("not implemented");
    }
}

// A simplified version of ggml_compute_forward_dup that doesn't do float upcasting, and just plain old memcpy.
static void ggml_compute_forward_dup_bytes(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(src0));
    GGML_ASSERT(src0->type == dst->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        ggml_compute_forward_dup_same_cont(params, dst);
        return;
    }

    const size_t type_size = ggml_type_size(src0->type);

    const int ith = params->ith; // thread index
    const int nth = params->nth; // number of threads

    // parallelize by rows
    const int nr = ne01;
    // number of rows per thread
    const int dr = (nr + nth - 1) / nth;
    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    if (src0->type == dst->type &&
        ggml_are_same_shape(src0, dst) &&
        nb00 == type_size && nb0 == type_size) {
        // copy by rows
        const size_t rs = ggml_row_size(src0->type, ne00);
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = ir0; i01 < ir1; i01++) {
                    memcpy(
                        ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03),
                        rs);
                }
            }
        }
        return;
    }

    if (ggml_is_contiguous(dst)) {
        size_t id = 0;
        char * dst_ptr = (char *) dst->data;
        const size_t rs = ne00 * type_size;

        if (nb00 == type_size) {
            // src0 is contiguous on first dimension, copy by rows
            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    id += rs * ir0;
                    for (int64_t i01 = ir0; i01 < ir1; i01++) {
                        const char * src0_ptr = (char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                        memcpy(dst_ptr + id, src0_ptr, rs);
                        id += rs;
                    }
                    id += rs * (ne01 - ir1);
                }
            }
        } else {
            //printf("%s: this is not optimal - fix me\n", __func__);

            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    id += rs * ir0;
                    for (int64_t i01 = ir0; i01 < ir1; i01++) {
                        for (int64_t i00 = 0; i00 < ne00; i00++) {
                            const char * src0_ptr = (char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03;
                            memcpy(dst_ptr + id, src0_ptr, type_size);

                            id += type_size;
                        }
                    }
                    id += rs * (ne01 - ir1);
                }
            }
        }

        return;
    }

    // dst counters
    int64_t k10 = 0;
    int64_t i11 = 0;
    int64_t i12 = 0;
    int64_t i13 = 0;

    // number of blocks in a row
    const int64_t nk00 = ne00 / ggml_blck_size(src0->type);
    const int64_t nk0  = ne0  / ggml_blck_size(dst->type);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            k10 += nk00 * ir0;
            while (k10 >= nk0) {
                k10 -= nk0;
                if (++i11 == ne1) {
                    i11 = 0;
                    if (++i12 == ne2) {
                        i12 = 0;
                        if (++i13 == ne3) {
                            i13 = 0;
                        }
                    }
                }
            }
            for (int64_t i01 = ir0; i01 < ir1; i01++) {
                for (int64_t k00 = 0; k00 < nk00; k00++) {
                    const char * src0_ptr = ((char *) src0->data + k00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                          char * dst_ptr  = ((char *)  dst->data + k10*nb0  + i11*nb1  + i12*nb2  + i13*nb3);

                    memcpy(dst_ptr, src0_ptr, type_size);

                    if (++k10 == nk0) {
                        k10 = 0;
                        if (++i11 == ne1) {
                            i11 = 0;
                            if (++i12 == ne2) {
                                i12 = 0;
                                if (++i13 == ne3) {
                                    i13 = 0;
                                }
                            }
                        }
                    }
                }
            }
            k10 += nk00 * (ne01 - ir1);
            while (k10 >= nk0) {
                k10 -= nk0;
                if (++i11 == ne1) {
                    i11 = 0;
                    if (++i12 == ne2) {
                        i12 = 0;
                        if (++i13 == ne3) {
                            i13 = 0;
                        }
                    }
                }
            }
        }
    }
}

static void ggml_compute_forward_dup_from_q(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    size_t qk = ggml_blck_size(type);
    const int64_t nr = ggml_nelements(src1) / qk;

    // destination must be contiguous in the first dimension
    GGML_ASSERT(nb10 == ggml_type_size(dst->type));
    // must either have first dimension large enough to hold a row, or fully contiguous
    GGML_ASSERT((ne10 % qk) == 0 || ggml_is_contiguous(dst));

    const int ith = params->ith;
    const int nth = params->nth;

    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {

        uint32_t i = ir * qk;

        const int64_t i03 = i/(ne00 * ne01 * ne02);
        const int64_t i02 = (i - i03*ne00*ne01*ne02 )/ (ne00*ne01);
        const int64_t i01 = (i - i03*ne00*ne01*ne02  -  i02*ne01*ne00) / ne00;
        const int64_t i00 = i - i03*ne00*ne01*ne02 - i02*ne01*ne00 - i01*ne00;
        const int64_t x_offset = (i00/qk)*nb00 + i01*nb01 + i02*nb02 + i03 * nb03;

        const int64_t i13 = i/(ne10 * ne11 * ne12);
        const int64_t i12 = (i - i13*ne10*ne11*ne12) / (ne10*ne11);
        const int64_t i11 = (i - i13*ne10*ne11*ne12 - i12*ne10*ne11) / ne10;
        const int64_t i10 = i - i13*ne10*ne11*ne12 - i12*ne10*ne11 - i11*ne10;
        const int64_t dst_offset = i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13;

        dequantize_row_q(
                (const void *) ((char *) src0->data + x_offset),
                     (float *) ((char *)  dst->data + dst_offset), qk);
    }
}

void ggml_compute_forward_dup(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (src0->type == dst->type) {
        ggml_compute_forward_dup_bytes(params, dst);
        return;
    }

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<ggml_fp16_t, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<ggml_fp16_t, ggml_fp8_e4m3_t>(params, dst);
                else ggml_compute_forward_dup_to_q<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<ggml_bf16_t, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<ggml_bf16_t, ggml_fp8_e4m3_t>(params, dst);
                else ggml_compute_forward_dup_to_q<ggml_bf16_t>(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                /**/ if (dst->type == GGML_TYPE_F16)     ggml_compute_forward_dup_flt<float, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16)    ggml_compute_forward_dup_flt<float, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)     ggml_compute_forward_dup_flt<float, float      >(params, dst);
                else if (dst->type == GGML_TYPE_F8_E4M3) ggml_compute_forward_dup_flt<float, ggml_fp8_e4m3_t>(params, dst);
                else if (dst->type == GGML_TYPE_I32)     ggml_compute_forward_dup_flt<float, int32_t    >(params, dst);
                else ggml_compute_forward_dup_to_q<float>(params, dst);
            } break;
        case GGML_TYPE_F8_E4M3:
            {
                /**/ if (dst->type == GGML_TYPE_F16)  ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, ggml_fp16_t>(params, dst);
                else if (dst->type == GGML_TYPE_BF16) ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, ggml_bf16_t>(params, dst);
                else if (dst->type == GGML_TYPE_F32)  ggml_compute_forward_dup_flt<ggml_fp8_e4m3_t, float      >(params, dst);
                else GGML_ABORT("not implemented");
            } break;
        case GGML_TYPE_I32:
            {
                if (dst->type == GGML_TYPE_F32) ggml_compute_forward_dup_flt<int32_t, float>(params, dst);
                else GGML_ABORT("not implemented");
            } break;
        default:
            {
                if (ggml_is_quantized(src0->type) && dst->type == GGML_TYPE_F32) {
                    ggml_compute_forward_dup_from_q(params, dst);
                    break;
                }
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add

static void ggml_compute_forward_add_q_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, src1) && ggml_are_same_shape(src0, dst));

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_type type = src0->type;
    const ggml_type dtype = dst->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;
    ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(dtype)->from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(ne00 % ggml_blck_size(type) == 0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 indices
        const int i03 = ir/(ne02*ne01);
        const int i02 = (ir - i03*ne02*ne01)/ne01;
        const int i01 = (ir - i03*ne02*ne01 - i02*ne01);

        // src1 and dst are same shape as src0 => same indices
        const int i13 = i03;
        const int i12 = i02;
        const int i11 = i01;

        const int i3 = i03;
        const int i2 = i02;
        const int i1 = i01;

        void  * src0_row = (void *) ((char *) src0->data + (i01*nb01 + i02*nb02 + i03*nb03));
        float * src1_row = (float *)((char *) src1->data + (i11*nb11 + i12*nb12 + i13*nb13));
        void  * dst_row  = (void *) ((char *)  dst->data + ( i1*nb1  +  i2*nb2  +  i3*nb3));

        // unquantize row from src0 to temp buffer
        dequantize_row_q(src0_row, wdata, ne00);
        // add src1
        ggml_vec_acc_f32(ne00, wdata, src1_row);
        // quantize row to dst
        if (quantize_row_q != NULL) {
            quantize_row_q(wdata, dst_row, ne00);
        } else {
            memcpy(dst_row, wdata, ne0*nb0);
        }
    }
}

void ggml_compute_forward_add(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_add_non_quantized(params, dst);
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_FRACTAL_64:
        case GGML_TYPE_VQ3_64:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_add_q_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_id

static void ggml_compute_forward_add_id_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src2->type == GGML_TYPE_I32);

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_TERNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        // src1 indices
        const int i11 = *(int32_t *) ((char *) src2->data + i1*nb20 + i2*nb21);

        GGML_ASSERT(i11 == -1 || (i11 >= 0 && i11 < ne11));

        float       * dst_row  = (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        const float * src0_row = (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);

        if (i11 == -1) {
            memcpy(dst_row, src0_row, ne0*sizeof(float));
            continue;
        }

        ggml_vec_add_f32(ne0, dst_row, src0_row, (float *) ((char *) src1->data + i11*nb11));
    }
}

void ggml_compute_forward_add_id(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add_id_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("unsupported type for ggml_compute_forward_add_id: %s", ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_add1

static void ggml_compute_forward_add1_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

#ifdef GGML_USE_ACCELERATE
        GGML_UNUSED(ggml_vec_add1_f32);

        vDSP_vadd(
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01), 1,
                (float *) ((char *) src1->data), 0,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 ), 1,
                ne0);
#else
        ggml_vec_add1_f32(ne0,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 ),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01),
               *(float *) src1->data);
#endif
    }
}

static void ggml_compute_forward_add1_f16_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F16);

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(GGML_CPU_FP16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_f16_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = GGML_CPU_FP16_TO_FP32(*(ggml_fp16_t *) src1->data);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F16);

    GGML_ASSERT( nb0 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_fp16_t * src0_ptr = (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_CPU_FP32_TO_FP16(GGML_CPU_FP16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_q_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;
    ggml_from_float_t const quantize_row_q = ggml_get_type_traits_cpu(type)->from_float;

    // we don't support permuted src0
    GGML_ASSERT(nb00 == ggml_type_size(type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type));
    GGML_ASSERT(dst->type == src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        void  * src0_row = (void *) ((char *) src0->data + (i1*nb01 + i2*nb02 + i3*nb03));
        void  * dst_row  = (void *) ((char *)  dst->data + (i1*nb1  + i2*nb2  + i3*nb0 ));

        assert(ne0 % 32 == 0);

        // unquantize row from src0 to temp buffer
        dequantize_row_q(src0_row, wdata, ne0);
        // add src1
        ggml_vec_acc1_f32(ne0, wdata, v);
        // quantize row to dst
        quantize_row_q(wdata, dst_row, ne0);
    }
}

static void ggml_compute_forward_add1_bf16_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = *(float *) src1->data;

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_BF16);

    GGML_ASSERT( nb0 == sizeof(ggml_bf16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_bf16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_bf16_t * src0_ptr = (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

static void ggml_compute_forward_add1_bf16_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_scalar(src1));

    // scalar to add
    const float v = GGML_BF16_TO_FP32(*(ggml_bf16_t *) src1->data);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_BF16);

    GGML_ASSERT( nb0 == sizeof(ggml_bf16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_bf16_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are same shape => same indices
        const int i3 = ir/(ne2*ne1);
        const int i2 = (ir - i3*ne2*ne1)/ne1;
        const int i1 = (ir - i3*ne2*ne1 - i2*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1 );
        ggml_bf16_t * src0_ptr = (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
        for (int i = 0; i < ne0; i++) {
            dst_ptr[i] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(src0_ptr[i]) + v);
        }
    }
}

void ggml_compute_forward_add1(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add1_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                if (src1->type == GGML_TYPE_F16) {
                    ggml_compute_forward_add1_f16_f16(params, dst);
                }
                else if (src1->type == GGML_TYPE_F32) {
                    ggml_compute_forward_add1_f16_f32(params, dst);
                }
                else {
                    GGML_ABORT("fatal error");
                }
            } break;
        case GGML_TYPE_BF16:
            {
                if (src1->type == GGML_TYPE_BF16) {
                    ggml_compute_forward_add1_bf16_bf16(params, dst);
                }
                else if (src1->type == GGML_TYPE_F32) {
                    ggml_compute_forward_add1_bf16_f32(params, dst);
                }
                else {
                    GGML_ABORT("fatal error");
                }
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_FRACTAL_64:
        case GGML_TYPE_VQ3_64:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_add1_q_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_acc

static void ggml_compute_forward_acc_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during acc
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during acc
    const size_t nb0 = ggml_element_size(src0);

    const size_t nb00 = nb0;
    const size_t nb01 = nb1;
    const size_t nb02 = nb2;
    const size_t nb03 = nb3;

    GGML_ASSERT(offset + (ne10 == 0 ? 0 : ne10-1)*nb0  + (ne11 == 0 ? 0 : ne11-1)*nb1  + (ne12 == 0 ? 0 : ne12-1)*nb2  + (ne13 == 0 ? 0 : ne13-1)*nb3  < ggml_nbytes(dst));
    GGML_ASSERT(offset + (ne10 == 0 ? 0 : ne10-1)*nb00 + (ne11 == 0 ? 0 : ne11-1)*nb01 + (ne12 == 0 ? 0 : ne12-1)*nb02 + (ne13 == 0 ? 0 : ne13-1)*nb03 < ggml_nbytes(src0));

    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

#ifdef GGML_USE_ACCELERATE
        vDSP_vadd(
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + offset), 1,
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11), 1,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1  + offset), 1, nc);
#else
        ggml_vec_add_f32(nc,
                (float *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + offset),
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
#endif
    }
}

void ggml_compute_forward_acc(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_acc_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_FRACTAL_64:
        case GGML_TYPE_VQ3_64:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sum

static void ggml_compute_forward_sum_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    ggml_float sum = 0;

    if (nb00 == sizeof(float)) {
        ggml_float row_sum = 0;
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    ggml_vec_sum_f32_ggf(ne00,
                            &row_sum,
                            (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03));
                    sum += row_sum;
                }
            }
        }
    } else {
        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const char * row = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sum += (ggml_float) *(const float *) (row + i00*nb00);
                    }
                }
            }
        }
    }

    ((float *) dst->data)[0] = sum;
}

static void ggml_compute_forward_sum_f16(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    assert(src0->nb[0] == sizeof(ggml_fp16_t));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    float sum = 0;
    float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_f16_ggf(ne00,
                    &row_sum,
                    (ggml_fp16_t *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03));
                sum += row_sum;
            }
        }
    }
    ((ggml_fp16_t *) dst->data)[0] = GGML_CPU_FP32_TO_FP16(sum);
}

static void ggml_compute_forward_sum_bf16(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_scalar(dst));

    assert(src0->nb[0] == sizeof(ggml_bf16_t));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)

    float sum = 0;
    float row_sum = 0;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_bf16_ggf(ne00,
                    &row_sum,
                    (ggml_bf16_t *) ((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03));
                sum += row_sum;
            }
        }
    }
    ((ggml_bf16_t *) dst->data)[0] = GGML_FP32_TO_BF16(sum);
}

void ggml_compute_forward_sum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sum_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_sum_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_sum_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cumsum

static void ggml_compute_forward_cumsum_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    const auto [ir0, ir1] = get_thread_range(params, src0);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        float * src_row = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
        float * dst_row = (float *) ((char *) dst->data  + i01*nb1  + i02*nb2  + i03*nb3);

        ggml_vec_cumsum_f32(ne00, dst_row, src_row);
    }
}

void ggml_compute_forward_cumsum(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cumsum_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_sum_rows

static void ggml_compute_forward_sum_rows_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne0 == 1);
    GGML_ASSERT(ne1 == ne01);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    for (int64_t i3 = 0; i3 < ne03; i3++) {
        for (int64_t i2 = 0; i2 < ne02; i2++) {
            for (int64_t i1 = 0; i1 < ne01; i1++) {
                float * src_row = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);
                float * dst_row = (float *) ((char *) dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
                float row_sum = 0;
                ggml_vec_sum_f32(ne00, &row_sum, src_row);
                dst_row[0] = row_sum;
            }
        }
    }
}

void ggml_compute_forward_sum_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sum_rows_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_mean

static void ggml_compute_forward_mean_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(src0->nb[0] == sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS

    assert(ne0 == 1);
    assert(ne1 == ne01);
    assert(ne2 == ne02);
    assert(ne3 == ne03);

    GGML_UNUSED(ne0);
    GGML_UNUSED(ne1);
    GGML_UNUSED(ne2);
    GGML_UNUSED(ne3);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = 0; i01 < ne01; i01++) {
                ggml_vec_sum_f32(ne00,
                        (float *) ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3),
                        (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03));

                *(float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3) /= (float) ne00;
            }
        }
    }
}

void ggml_compute_forward_mean(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_mean_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_argmax

static void ggml_compute_forward_argmax_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(src0->nb[0] == sizeof(float));
    assert(dst->nb[0] == sizeof(float));

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];

    const size_t nb01 = src0->nb[1];
    const size_t nb0 = dst->nb[0];

    for (int64_t i1 = 0; i1 < ne01; i1++) {
        float * src = (float *) ((char *) src0->data + i1*nb01);
        int32_t * dst_ = (int32_t *) ((char *)  dst->data + i1*nb0);
        int v = 0;
        ggml_vec_argmax_f32(ne00, &v, src);
        dst_[0] = v;
    }
}

void ggml_compute_forward_argmax(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_argmax_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_count_equal

static void ggml_compute_forward_count_equal_i32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_I32);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_I64);

    const int64_t nr = ggml_nrows(src0);

    const int ith = params->ith;
    const int nth = params->nth;

    int64_t * sums = (int64_t *) params->wdata;
    int64_t sum_thread = 0;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 =  ir                        / (ne02*ne01);
        const int64_t i02 = (ir - i03*ne03)            /       ne01;
        const int64_t i01 =  ir - i03*ne03 - i02*ne02;

        const char * data0 = (const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01;
        const char * data1 = (const char *) src1->data + i03*nb13 + i02*nb12 + i01*nb11;

        for (int64_t i00 = 0; i00 < ne00; ++i00) {
            const int32_t val0 = *((const int32_t *) (data0 + i00*nb00));
            const int32_t val1 = *((const int32_t *) (data1 + i00*nb10));

            sum_thread += val0 == val1;
        }
    }
    if (ith != 0) {
        sums[ith] = sum_thread;
    }
    ggml_barrier(params->threadpool);

    if (ith != 0) {
        return;
    }

    for (int ith_other = 1; ith_other < nth; ++ith_other) {
        sum_thread += sums[ith_other];
    }
    *((int64_t *) dst->data) = sum_thread;
}

void ggml_compute_forward_count_equal(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_count_equal_i32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_repeat

static void ggml_compute_forward_repeat_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne0/ne00);
    const int nr1 = (int)(ne1/ne01);
    const int nr2 = (int)(ne2/ne02);
    const int nr3 = (int)(ne3/ne03);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3;  i3++) {
        for                     (int k3 = 0; k3 < ne03; k3++) {
            for                 (int i2 = 0; i2 < nr2;  i2++) {
                for             (int k2 = 0; k2 < ne02; k2++) {
                    for         (int i1 = 0; i1 < nr1;  i1++) {
                        for     (int k1 = 0; k1 < ne01; k1++) {
                            for (int i0 = 0; i0 < nr0;  i0++) {
                                ggml_vec_cpy_f32(ne00,
                                        (float *) ((char *)  dst->data + (i3*ne03 + k3)*nb3  + (i2*ne02 + k2)*nb2  + (i1*ne01 + k1)*nb1  + (i0*ne00)*nb0),
                                        (float *) ((char *) src0->data + (          k3)*nb03 + (          k2)*nb02 + (          k1)*nb01));
                            }
                        }
                    }
                }
            }
        }
    }
}

static void ggml_compute_forward_repeat_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne0/ne00);
    const int nr1 = (int)(ne1/ne01);
    const int nr2 = (int)(ne2/ne02);
    const int nr3 = (int)(ne3/ne03);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3;  i3++) {
        for                     (int k3 = 0; k3 < ne03; k3++) {
            for                 (int i2 = 0; i2 < nr2;  i2++) {
                for             (int k2 = 0; k2 < ne02; k2++) {
                    for         (int i1 = 0; i1 < nr1;  i1++) {
                        for     (int k1 = 0; k1 < ne01; k1++) {
                            for (int i0 = 0; i0 < nr0;  i0++) {
                                ggml_fp16_t * y = (ggml_fp16_t *) ((char *)  dst->data + (i3*ne03 + k3)*nb3  + (i2*ne02 + k2)*nb2  + (i1*ne01 + k1)*nb1  + (i0*ne00)*nb0);
                                ggml_fp16_t * x = (ggml_fp16_t *) ((char *) src0->data + (          k3)*nb03 + (          k2)*nb02 + (          k1)*nb01);
                                // ggml_vec_cpy_f16(ne00, y, x)
                                for (int i = 0; i < ne00; ++i) {
                                    y[i]  = x[i];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_repeat(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I16:
            {
                ggml_compute_forward_repeat_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_repeat_f32(params, dst);
            } break;
        // TODO: templateify the implementation and support for I64
        //       ref https://github.com/ggml-org/llama.cpp/pull/14274#discussion_r2169492225
        //case GGML_TYPE_I64:
        //    {
        //        ggml_compute_forward_repeat_i64(params, dst);
        //    } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_repeat_back

static void ggml_compute_forward_repeat_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_can_repeat(dst, src0));

    GGML_TENSOR_UNARY_OP_LOCALS

    // guaranteed to be an integer due to the check in ggml_can_repeat
    const int nr0 = (int)(ne00/ne0);
    const int nr1 = (int)(ne01/ne1);
    const int nr2 = (int)(ne02/ne2);
    const int nr3 = (int)(ne03/ne3);

    // TODO: support for transposed / permuted tensors
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    if (ggml_is_contiguous(dst)) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    } else {
        for         (int k3 = 0; k3 < ne3; k3++) {
            for     (int k2 = 0; k2 < ne2; k2++) {
                for (int k1 = 0; k1 < ne1; k1++) {
                    ggml_vec_set_f32(ne0,
                        (float *) ((char *) dst->data + k1*nb1 + k2*nb2 + k3*nb3),
                        0);
                }
            }
        }
    }

    // TODO: maybe this is not optimal?
    for                         (int i3 = 0; i3 < nr3; i3++) {
        for                     (int k3 = 0; k3 < ne3; k3++) {
            for                 (int i2 = 0; i2 < nr2; i2++) {
                for             (int k2 = 0; k2 < ne2; k2++) {
                    for         (int i1 = 0; i1 < nr1; i1++) {
                        for     (int k1 = 0; k1 < ne1; k1++) {
                            for (int i0 = 0; i0 < nr0; i0++) {
                                ggml_vec_acc_f32(ne0,
                                        (float *) ((char *)  dst->data + (         k3)*nb3  + (         k2)*nb2  + (         k1)*nb1),
                                        (float *) ((char *) src0->data + (i3*ne3 + k3)*nb03 + (i2*ne2 + k2)*nb02 + (i1*ne1 + k1)*nb01 + (i0*ne0)*nb00));
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_repeat_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_repeat_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// modchip: a copy-like op over fewer rows than threads (the 248k-entry logits row of a one-token draft graph) keeps all
// but one or two threads idle; the threads instead take contiguous 64-byte aligned column ranges of every row. The bytes
// written are the same. MODCHIP_WIDE_ROW_SPLIT=0 keeps the split over rows; on by default in AVX2 (no AVX-512) builds,
// =2 enables it in the others.
static bool ggml_wide_row_split_is_active() {
    static const bool active = [] {
        const char * e = getenv("MODCHIP_WIDE_ROW_SPLIT");
        const int mode = e ? atoi(e) : 1;
        return GGML_HC_USE_AVX2 ? mode > 0 : mode >= 2;
    }();
    return active;
}

// column range [c0, c1) of thread ith, or false when the rows are enough to keep the threads busy or too short
static bool ggml_wide_row_split(const ggml_compute_params * params, int64_t nrows, int64_t ne0, size_t es, int64_t & c0, int64_t & c1) {
    const int nth = params->nth;
    if (nth < 2 || nrows >= nth || es == 0 || es > 64 || ne0*(int64_t) es < 65536 || !ggml_wide_row_split_is_active()) {
        return false;
    }
    const int64_t al = (int64_t) (64/es);
    int64_t per = (ne0 + nth - 1)/nth;
    per = (per + al - 1)/al*al;
    c0 = MIN(ne0, per*params->ith);
    c1 = MIN(ne0, c0 + per);
    return true;
}

// ggml_compute_forward_concat

// rows of dst copied together, so that a strided source is read along neighboring rows
static constexpr int64_t GGML_CONCAT_TILE = 32;

// copy n_rows rows of n elements of es bytes from a source with element stride nb0, element by element
template <size_t es>
static void ggml_concat_copy_strided(char * y, size_t nby, const char * x, size_t nbx, size_t nb0, int64_t n, int64_t n_rows) {
    for (int64_t i0 = 0; i0 < n; i0++) {
        for (int64_t r = 0; r < n_rows; r++) {
            memcpy(y + r*nby + i0*es, x + r*nbx + i0*nb0, es);
        }
    }
}

// copy n_rows rows of n elements of src into dst, rows are nbx bytes apart in src and nby bytes apart in dst
static void ggml_concat_copy_rows(char * y, size_t nby, const ggml_tensor * src, const char * x, size_t nbx, int64_t n, int64_t n_rows) {
    const size_t es = ggml_type_size(src->type);

    if (src->nb[0] == es) {
        const size_t row_size = ggml_row_size(src->type, n);
        for (int64_t r = 0; r < n_rows; r++) {
            memcpy(y + r*nby, x + r*nbx, row_size);
        }
        return;
    }

    switch (es) {
        case 1: ggml_concat_copy_strided<1>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 2: ggml_concat_copy_strided<2>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 4: ggml_concat_copy_strided<4>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        case 8: ggml_concat_copy_strided<8>(y, nby, x, nbx, src->nb[0], n, n_rows); break;
        default: GGML_ABORT("unsupported element size");
    }
}

// each dst row comes from src0 or src1, or for dim 0 from the row of src0 followed by the row of src1
void ggml_compute_forward_concat(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t dim = ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(dim >= 0 && dim < 4);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(!ggml_is_quantized(dst->type) || (nb00 == nb0 && nb10 == nb0));
    GGML_ASSERT(dim != 0 || (ne00 % ggml_blck_size(dst->type) == 0 && ne10 % ggml_blck_size(dst->type) == 0));

    const size_t y1 = dim == 0 ? ggml_row_size(dst->type, ne00) : 0;

    const int64_t nr = ne1*ne2*ne3;

    // modchip: few wide rows along dim 0, see ggml_wide_row_split
    if (dim == 0 && !ggml_is_quantized(dst->type) && nb00 == nb0 && nb10 == nb0) {
        int64_t c0 = 0;
        int64_t c1 = 0;
        if (ggml_wide_row_split(params, nr, ne0, nb0, c0, c1)) {
            for (int64_t ir = 0; ir < nr && c0 < c1; ++ir) {
                const int64_t i1 = ir % ne1;
                const int64_t i2 = (ir/ne1) % ne2;
                const int64_t i3 = ir/(ne1*ne2);
                char * y = (char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3;
                const int64_t a0 = c0;
                const int64_t b0 = MIN(c1, ne00);
                if (a0 < b0) {
                    memcpy(y + a0*nb0, (const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03 + a0*nb00, (b0 - a0)*nb0);
                }
                const int64_t a1 = MAX(c0, ne00);
                if (a1 < c1) {
                    memcpy(y + a1*nb0, (const char *) src1->data + i1*nb11 + i2*nb12 + i3*nb13 + (a1 - ne00)*nb10, (c1 - a1)*nb0);
                }
            }
            return;
        }
    }

    const int64_t dr = (nr + params->nth - 1)/params->nth;

    const int64_t ir0 = dr*params->ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ) {
        int64_t i[4] = { 0, ir % ne1, (ir/ne1) % ne2, ir/(ne1*ne2) };

        // a tile of consecutive rows sharing i2, i3 and their source
        int64_t nt = MIN(MIN(ir1 - ir, ne1 - i[1]), GGML_CONCAT_TILE);
        if (dim == 1 && i[1] < ne01) {
            nt = MIN(nt, ne01 - i[1]);
        }

        char * y = (char *) dst->data + i[1]*nb1 + i[2]*nb2 + i[3]*nb3;

        if (dim == 0 || i[dim] < src0->ne[dim]) {
            ggml_concat_copy_rows(y, nb1, src0, (const char *) src0->data + i[1]*nb01 + i[2]*nb02 + i[3]*nb03, nb01, ne00, nt);
        }

        if (dim == 0 || i[dim] >= src0->ne[dim]) {
            i[dim] -= src0->ne[dim]; // i[0] does not address rows
            ggml_concat_copy_rows(y + y1, nb1, src1, (const char *) src1->data + i[1]*nb11 + i[2]*nb12 + i[3]*nb13, nb11, ne10, nt);
        }

        ir += nt;
    }
}

// row loop shared by the BF16 unary ops
template <void (*vec_op)(const int, ggml_bf16_t *, const ggml_bf16_t *)>
static void ggml_compute_forward_unary_bf16_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        vec_op(nc,
                (ggml_bf16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_bf16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));
    }
}

// ggml_compute_forward_gelu

static void ggml_compute_forward_gelu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_bf16>(params, dst);
}

static void ggml_compute_forward_gelu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_fill

static void ggml_compute_forward_fill_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const float c = ggml_get_op_params_f32(dst, 0);

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    // modchip: few wide rows, see ggml_wide_row_split
    if (nb0 == sizeof(float)) {
        const int64_t nr = ne1*ne2*ne3;
        int64_t c0 = 0;
        int64_t c1 = 0;
        if (ggml_wide_row_split(params, nr, ne0, sizeof(float), c0, c1)) {
            for (int64_t ir = 0; ir < nr && c0 < c1; ++ir) {
                const int64_t i03 = ir/(ne2*ne1);
                const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
                const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);
                ggml_vec_set_f32((int) (c1 - c0), (float *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1) + c0, c);
            }
            return;
        }
    }

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        float * dst_ptr  = (float *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_f32(ne0, dst_ptr, c);
    }
}

static void ggml_compute_forward_fill_f16(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_fp16_t c = GGML_CPU_FP32_TO_FP16(ggml_get_op_params_f32(dst, 0));

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        ggml_fp16_t * dst_ptr  = (ggml_fp16_t *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_f16(ne0, dst_ptr, c);
    }
}

static void ggml_compute_forward_fill_bf16(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_bf16_t c = GGML_FP32_TO_BF16(ggml_get_op_params_f32(dst, 0));

    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    const auto [ir0, ir1] = get_thread_range(params, dst);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne2*ne1);
        const int64_t i02 = (ir - i03*ne2*ne1)/ne1;
        const int64_t i01 = (ir - i03*ne2*ne1 - i02*ne1);

        ggml_bf16_t * dst_ptr  = (ggml_bf16_t *) ((char *) dst->data + i03*nb3 + i02*nb2 + i01*nb1);

        ggml_vec_set_bf16(ne0, dst_ptr, c);
    }
}

void ggml_compute_forward_fill(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_fill_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_fill_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_fill_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("unsupported type for ggml_compute_forward_fill: %s", ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_sleep

void ggml_compute_forward_sleep(const ggml_compute_params * params, ggml_tensor * dst) {
    if (params->ith != 0) {
        return;
    }

    // same clock as ggml_time_us() callers; on macOS steady_clock is CLOCK_MONOTONIC_RAW, which can run faster
    const int64_t t_end = ggml_time_us() + ggml_get_op_params_i32(dst, 0);

    while (ggml_time_us() < t_end) {}
}

// ggml_compute_tri

template <typename T>
static void ggml_compute_forward_tri_t(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    const ggml_tri_type ttype = (ggml_tri_type) ggml_get_op_params_i32(dst, 0);

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_TENSOR_UNARY_OP_LOCALS

    const auto [ir0, ir1] = get_thread_range(params, src0);

    bool (*bipred)(int, int);

    switch (ttype) {
        case GGML_TRI_TYPE_LOWER:      bipred = [](int i, int r) { return i <  r; }; break;
        case GGML_TRI_TYPE_LOWER_DIAG: bipred = [](int i, int r) { return i <= r; }; break;
        case GGML_TRI_TYPE_UPPER:      bipred = [](int i, int r) { return i >  r; }; break;
        case GGML_TRI_TYPE_UPPER_DIAG: bipred = [](int i, int r) { return i >= r; }; break;
        default: GGML_ABORT("invalid tri type");
    }

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const T * src_ptr = (const T *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);
              T * dst_ptr = (      T *) ((      char *) dst->data  + i03*nb3  + i02*nb2  + i01*nb1);

        for (int i0 = 0; i0 < ne0; ++i0) {
            dst_ptr[i0] = bipred(i0, i01) ? src_ptr[i0] : T(0);
        }
    }
}

void ggml_compute_forward_tri(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_tri_t<uint32_t>(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_tri_t<uint16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_erf

static void ggml_compute_forward_gelu_erf_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_erf_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_erf_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_erf_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_erf_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_erf_bf16>(params, dst);
}

static void ggml_compute_forward_gelu_erf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_erf_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_erf_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_erf_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gelu_quick

static void ggml_compute_forward_gelu_quick_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_quick_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_quick_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_gelu_quick_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_gelu_quick_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_gelu_quick_bf16>(params, dst);
}

static void ggml_compute_forward_gelu_quick(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gelu_quick_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_gelu_quick_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gelu_quick_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_silu

static void ggml_compute_forward_silu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_silu_f32(nc,
                (float *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*(dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(ggml_is_contiguous_rows(src0));
    assert(ggml_are_same_shape(src0, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        const int i3 = ir/(ne02*ne01);
        const int i2 = (ir - i3*ne02*ne01)/ne01;
        const int i1 = (ir - i3*ne02*ne01 - i2*ne01);

        ggml_vec_silu_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i3*nb3  + i2*nb2  + i1*nb1),
                (ggml_fp16_t *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_unary_bf16_rows<ggml_vec_silu_bf16>(params, dst);
}

static void ggml_compute_forward_silu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_silu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_silu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_silu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}
// ggml_compute_forward_leaky_relu

static void ggml_compute_forward_leaky_relu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_contiguous_1(src0));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src0, dst));

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    assert(dst->nb[0]  == sizeof(float));
    assert(src0->nb[0] == sizeof(float));

    for (int i = 0; i < n; i++) {
        ggml_vec_leaky_relu_f32(nc,
                (float *) ((char *) dst->data  + i*( dst->nb[1])),
                (float *) ((char *) src0->data + i*(src0->nb[1])), negative_slope);
    }
}

template <typename T>
static void ggml_compute_forward_leaky_relu_half(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    assert(ggml_is_contiguous_1(src0));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src0, dst));

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    assert(dst->nb[0]  == sizeof(T));
    assert(src0->nb[0] == sizeof(T));

    for (int i = 0; i < n; i++) {
        T       * y = (T *)       ((char *)       dst->data  + i*( dst->nb[1]));
        const T * x = (const T *) ((const char *) src0->data + i*(src0->nb[1]));
        for (int k = 0; k < nc; k++) {
            const float v = type_conversion_table<T>::to_f32(x[k]);
            y[k] = type_conversion_table<T>::from_f32(((v > 0.f) ? v : 0.f) + negative_slope * ((v < 0.0f) ? v : 0.f));
        }
    }
}

void ggml_compute_forward_leaky_relu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_leaky_relu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_leaky_relu_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_leaky_relu_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_silu_back

static void ggml_compute_forward_silu_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_silu_backward_f32(nc,
                (float *) ((char *) dst->data  + i1*( dst->nb[1])),
                (float *) ((char *) src1->data + i1*(src1->nb[1])),
                (float *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_silu_back_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    assert(ggml_is_contiguous_1(grad));
    assert(ggml_is_contiguous_1(src1));
    assert(ggml_is_contiguous_1(dst));
    assert(ggml_are_same_shape(src1, dst));
    assert(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_silu_backward_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i1*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src1->data + i1*(src1->nb[1])),
                (ggml_fp16_t *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_silu_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_silu_back_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_silu_back_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_sigmoid_back

static void ggml_compute_forward_sigmoid_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous_1(grad));
    GGML_ASSERT(ggml_is_contiguous_1(src1));
    GGML_ASSERT(ggml_is_contiguous_1(dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_sigmoid_backward_f32(nc,
                (float *) ((char *) dst->data  + i1*( dst->nb[1])),
                (float *) ((char *) src1->data + i1*(src1->nb[1])),
                (float *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_sigmoid_back_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * grad = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous_1(grad));
    GGML_ASSERT(ggml_is_contiguous_1(src1));
    GGML_ASSERT(ggml_is_contiguous_1(dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, grad));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1->ne[0];
    const int nr = ggml_nrows(src1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_vec_sigmoid_backward_f16(nc,
                (ggml_fp16_t *) ((char *) dst->data  + i1*( dst->nb[1])),
                (ggml_fp16_t *) ((char *) src1->data + i1*(src1->nb[1])),
                (ggml_fp16_t *) ((char *) grad->data + i1*(grad->nb[1])));

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_CPU_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_sigmoid_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_sigmoid_back_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_sigmoid_back_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_reglu

// row loop shared by the BF16 GLU ops
template <void (*vec_op)(const int, ggml_bf16_t *, const ggml_bf16_t *, const ggml_bf16_t *)>
static void ggml_compute_forward_glu_bf16_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        const ggml_bf16_t * src0_p = (const ggml_bf16_t *) (src0_d + i1*src0_o);
        const ggml_bf16_t * src1_p = (const ggml_bf16_t *) (src1_d + i1*src1_o);
        ggml_bf16_t       * dst_p  = (ggml_bf16_t *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        vec_op(nc, dst_p, src0_p, src1_p);
    }
}

static void ggml_compute_forward_reglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_reglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_reglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_reglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_reglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_reglu_bf16>(params, dst);
}

static void ggml_compute_forward_reglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_reglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_reglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_reglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu

static void ggml_compute_forward_geglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_bf16>(params, dst);
}

static void ggml_compute_forward_geglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu

static void ggml_compute_forward_swiglu_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_swiglu_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_swiglu_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_swiglu_bf16>(params, dst);
}

static void ggml_compute_forward_swiglu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_swiglu_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_swiglu_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_swiglu_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu_oai

static void ggml_compute_forward_swiglu_oai_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);
        float * dst_p  = (float *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float x = std::min(src0_p[k], limit);
            const float y = std::clamp(src1_p[k], -limit, limit);
            const float out_glu = x / (1.f + expf(alpha * (-x)));
            dst_p[k] = out_glu * (y + 1.f);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = dst_p[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

template <typename T>
static void ggml_compute_forward_swiglu_oai_half(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        T * src0_p = (T *) (src0_d + i1*src0_o);
        T * src1_p = (T *) (src1_d + i1*src1_o);
        T * dst_p  = (T *) ((char *) dst->data + i1*(dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float x = std::min(type_conversion_table<T>::to_f32(src0_p[k]), limit);
            const float y = std::clamp(type_conversion_table<T>::to_f32(src1_p[k]), -limit, limit);
            const float out_glu = x / (1.f + expf(alpha * (-x)));
            dst_p[k] = type_conversion_table<T>::from_f32(out_glu * (y + 1.f));
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = type_conversion_table<T>::to_f32(dst_p[k]);
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_oai(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_swiglu_oai_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_swiglu_oai_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_swiglu_oai_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_swiglu_clamp

static void ggml_compute_forward_swiglu_clamp_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const ggml_tensor * src1   = dst->src[1];
    char *              src0_d = (char *) src0->data;
    char *              src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t        src0_o = src0->nb[1];
    const size_t        src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float   limit   = ggml_get_op_params_f32(dst, 3);

    const int dr  = (nr + nth - 1) / nth;
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1 * src0_o);
        float * src1_p = (float *) (src1_d + i1 * src1_o);
        float * dst_p  = (float *) ((char *) dst->data + i1 * (dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float gate = std::min(src0_p[k], limit);
            const float up   = std::clamp(src1_p[k], -limit, limit);
            dst_p[k]         = gate / (1.f + expf(-gate)) * up;
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = dst_p[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif  // NDEBUG
    }
}

template <typename T>
static void ggml_compute_forward_swiglu_clamp_half(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const ggml_tensor * src1   = dst->src[1];
    char *              src0_d = (char *) src0->data;
    char *              src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t        src0_o = src0->nb[1];
    const size_t        src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float   limit   = ggml_get_op_params_f32(dst, 3);

    const int dr  = (nr + nth - 1) / nth;
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        T * src0_p = (T *) (src0_d + i1 * src0_o);
        T * src1_p = (T *) (src1_d + i1 * src1_o);
        T * dst_p  = (T *) ((char *) dst->data + i1 * (dst->nb[1]));

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        for (int k = 0; k < nc; k++) {
            const float gate = std::min(type_conversion_table<T>::to_f32(src0_p[k]), limit);
            const float up   = std::clamp(type_conversion_table<T>::to_f32(src1_p[k]), -limit, limit);
            dst_p[k]         = type_conversion_table<T>::from_f32(gate / (1.f + expf(-gate)) * up);
        }

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = type_conversion_table<T>::to_f32(dst_p[k]);
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif  // NDEBUG
    }
}

static void ggml_compute_forward_swiglu_clamp(const ggml_compute_params * params, ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_compute_forward_swiglu_clamp_f32(params, dst);
            break;
        case GGML_TYPE_F16:
            ggml_compute_forward_swiglu_clamp_half<ggml_fp16_t>(params, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_compute_forward_swiglu_clamp_half<ggml_bf16_t>(params, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// ggml_compute_forward_geglu_erf

static void ggml_compute_forward_geglu_erf_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_erf_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_erf_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_erf_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_erf_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_erf_bf16>(params, dst);
}

static void ggml_compute_forward_geglu_erf(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_erf_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_erf_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_erf_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_geglu_quick

static void ggml_compute_forward_geglu_quick_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * src0_p = (float *) (src0_d + i1*src0_o);
        float * src1_p = (float *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_quick_f32(nc, (float *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const float x = ((float *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            GGML_UNUSED(x);
            assert(!isnan(x));
            assert(!isinf(x));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_quick_f16(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    char * src0_d = (char *) src0->data;
    char * src1_d = (char *) (src1 ? src1->data : src0->data);
    const size_t src0_o = src0->nb[1];
    const size_t src1_o = src1 ? src1->nb[1] : src0->nb[1];

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(ggml_is_contiguous_1(dst));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src0->type == src1->type);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int nr = ggml_nrows(src0);

    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == nr);

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        ggml_fp16_t * src0_p = (ggml_fp16_t *) (src0_d + i1*src0_o);
        ggml_fp16_t * src1_p = (ggml_fp16_t *) (src1_d + i1*src1_o);

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        ggml_vec_geglu_quick_f16(nc, (ggml_fp16_t *) ((char *) dst->data + i1*(dst->nb[1])), src0_p, src1_p);

#ifndef NDEBUG
        for (int k = 0; k < nc; k++) {
            const ggml_fp16_t x = ((ggml_fp16_t *) ((char *) dst->data + i1*( dst->nb[1])))[k];
            const float v = GGML_FP16_TO_FP32(x);
            GGML_UNUSED(v);
            assert(!isnan(v));
            assert(!isinf(v));
        }
#endif // NDEBUG
    }
}

static void ggml_compute_forward_geglu_quick_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_glu_bf16_rows<ggml_vec_geglu_quick_bf16>(params, dst);
}

static void ggml_compute_forward_geglu_quick(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_geglu_quick_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_geglu_quick_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_geglu_quick_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_norm

static void ggml_compute_forward_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;
                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    const float * xf = (const float *) x;

                    float sum = 0.0;
                    ggml_vec_sum_f32(ne00, &sum, xf);
                    float mean = sum/ne00;

                    float * yf = (float *) y;
                    float variance = 0;

#ifdef GGML_USE_ACCELERATE
                    mean = -mean;
                    vDSP_vsadd(xf, 1, &mean, yf, 1, ne00);
                    vDSP_measqv(yf, 1, &variance, ne00);
#else
                    variance = ggml_vec_cvar_f32(ne00, yf, xf, mean);
#endif //GGML_USE_ACCELERATE

                    const float scale = 1.0f/sqrtf(variance + eps);
                    ggml_vec_scale_f32(ne00, yf, scale);
                } else {
                    float sum = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sum += *(const float *) (x + i00*nb00);
                    }
                    const float mean = sum/ne00;

                    float variance = 0.0f;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float v = *(const float *) (x + i00*nb00) - mean;
                        *(float *) (y + i00*nb0) = v;
                        variance += v * v;
                    }
                    variance /= ne00;

                    const float scale = 1.0f/sqrtf(variance + eps);
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        *(float *) (y + i00*nb0) *= scale;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_group_rms_norm

// fusion kinds that can be combined with the rms_norm computation in a single pass.
// extend this enum when adding new fused variants (e.g. FUSE_ADD, FUSE_MUL_ADD, ...).
enum ggml_rms_norm_fuse_op {
    GGML_RMS_NORM_FUSE_OP_NONE,
    GGML_RMS_NORM_FUSE_OP_MUL,
};

template <ggml_rms_norm_fuse_op FUSE_OP>
static void ggml_compute_forward_rms_norm_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_fused = nullptr) {

    const ggml_tensor * src0 = dst_rms_norm->src[0];
    const ggml_tensor * src1 = nullptr;
    ggml_tensor       * dst  = dst_rms_norm;

    if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
        src1 = (dst_fused->src[0] == dst_rms_norm) ? dst_fused->src[1] : dst_fused->src[0];
        dst  = dst_fused;
    }

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst_rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const int64_t n_rows = ne01 * ne02 * ne03;
#if defined(__AVX2__)
    static const int mc_rms_fused_scale = []() {
        const char * e = getenv("MODCHIP_RMS_FUSED_SCALE");
        return (e && atoi(e) != 0) ? 1 : 0;
    }();
    static const int mc_rms_dyn = []() {
        const char * e = getenv("MODCHIP_RMS_DYN");
        return (e && atoi(e) != 0) ? 1 : 0;
    }();
    const bool use_rms_dyn = mc_rms_dyn && nth > 1 && n_rows >= 32;
    if (use_rms_dyn) {
        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }
        ggml_barrier(params->threadpool);
    }
    for (int64_t ir = ith; ir < n_rows; ir = use_rms_dyn ? ggml_threadpool_chunk_add(params->threadpool, 1) : (ir + nth)) {
#else
    for (int64_t ir = ith; ir < n_rows; ir += nth) {
#endif
        const int64_t i01 = ir % ne01;
        const int64_t i02 = (ir / ne01) % ne02;
        const int64_t i03 = ir / (ne01 * ne02);
        const float * x = (const float *) ((const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);

        ggml_float sum = 0.0;
        int64_t i00 = 0;
#if defined(__AVX512F__)
        __m512d vsum0 = _mm512_setzero_pd();
        __m512d vsum1 = _mm512_setzero_pd();
        for (; i00 + 16 <= ne00; i00 += 16) {
            const __m512 vx = _mm512_loadu_ps(x + i00);
            const __m512 vx2 = _mm512_mul_ps(vx, vx);
            vsum0 = _mm512_add_pd(vsum0, _mm512_cvtps_pd(_mm512_castps512_ps256(vx2)));
            vsum1 = _mm512_add_pd(vsum1, _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(vx2), 1))));
        }
        sum = _mm512_reduce_add_pd(_mm512_add_pd(vsum0, vsum1));
#elif defined(__AVX2__)
        __m256d vsum0 = _mm256_setzero_pd();
        __m256d vsum1 = _mm256_setzero_pd();
        for (; i00 + 8 <= ne00; i00 += 8) {
            const __m256 vx  = _mm256_loadu_ps(x + i00);
            const __m256 vx2 = _mm256_mul_ps(vx, vx);
            vsum0 = _mm256_add_pd(vsum0, _mm256_cvtps_pd(_mm256_castps256_ps128(vx2)));
            vsum1 = _mm256_add_pd(vsum1, _mm256_cvtps_pd(_mm256_extractf128_ps(vx2, 1)));
        }
        const __m256d vd = _mm256_add_pd(vsum0, vsum1);
        const __m128d vd_lo = _mm256_castpd256_pd128(vd);
        const __m128d vd_hi = _mm256_extractf128_pd(vd, 1);
        const __m128d vd_sum = _mm_add_pd(vd_lo, vd_hi);
        sum = _mm_cvtsd_f64(_mm_add_sd(vd_sum, _mm_unpackhi_pd(vd_sum, vd_sum)));
#endif
        for (; i00 < ne00; i00++) {
            sum += (ggml_float)(x[i00] * x[i00]);
        }

        const float mean  = sum/ne00;
        const float scale = 1.0f/sqrtf(mean + eps);

        assert(scale > 0.0f);

        float * y = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

        if constexpr (FUSE_OP == GGML_RMS_NORM_FUSE_OP_MUL) {
            const int64_t i11 = i01 % ne11;
            const int64_t i12 = i02 % ne12;
            const int64_t i13 = i03 % ne13;
            const float * w = (const float *) ((const char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

            int64_t j00 = 0;
#if defined(__AVX512F__)
            const __m512 vscale = _mm512_set1_ps(scale);
            for (; j00 + 16 <= ne00; j00 += 16) {
                const __m512 vx = _mm512_loadu_ps(x + j00);
                const __m512 vw = _mm512_loadu_ps(w + j00);
                _mm512_storeu_ps(y + j00, _mm512_mul_ps(_mm512_mul_ps(vx, vscale), vw));
            }
#elif defined(__AVX2__)
            const __m256 vscale = _mm256_set1_ps(scale);
            for (; j00 + 8 <= ne00; j00 += 8) {
                const __m256 vx = _mm256_loadu_ps(x + j00);
                const __m256 vw = _mm256_loadu_ps(w + j00);
                _mm256_storeu_ps(y + j00, _mm256_mul_ps(_mm256_mul_ps(vx, vscale), vw));
            }
#endif
            for (; j00 < ne00; j00++) {
                y[j00] = x[j00] * scale * w[j00];
            }
        } else {
#if defined(__AVX2__)
            if (mc_rms_fused_scale) {
                const __m256 vscale = _mm256_set1_ps(scale);
                int64_t j00 = 0;
                for (; j00 + 31 < ne00; j00 += 32) {
                    const __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(x + j00 +  0), vscale);
                    const __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(x + j00 +  8), vscale);
                    const __m256 r2 = _mm256_mul_ps(_mm256_loadu_ps(x + j00 + 16), vscale);
                    const __m256 r3 = _mm256_mul_ps(_mm256_loadu_ps(x + j00 + 24), vscale);
                    _mm256_storeu_ps(y + j00 +  0, r0);
                    _mm256_storeu_ps(y + j00 +  8, r1);
                    _mm256_storeu_ps(y + j00 + 16, r2);
                    _mm256_storeu_ps(y + j00 + 24, r3);
                }
                for (; j00 + 7 < ne00; j00 += 8) {
                    _mm256_storeu_ps(y + j00, _mm256_mul_ps(_mm256_loadu_ps(x + j00), vscale));
                }
                for (; j00 < ne00; j00++) {
                    y[j00] = x[j00] * scale;
                }
            } else
#endif
            {
                memcpy(y, x, ne00 * sizeof(float));
                ggml_vec_scale_f32(ne00, y, scale);
            }
        }
    }
}

static void ggml_compute_forward_rms_norm_bf16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(src0->nb[0] == sizeof(ggml_bf16_t));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const ggml_bf16_t * x = (ggml_bf16_t *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                ggml_bf16_t       * y = (ggml_bf16_t *) ((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3);

                ggml_float sum = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const float v = GGML_BF16_TO_FP32(x[i00]);
                    sum += (ggml_float)(v*v);
                }

                const float mean  = sum/ne00;
                const float scale = 1.0f/sqrtf(mean + eps);

                // if you hit this, likely you got an inf somewhere earlier
                assert(scale > 0.0f);

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    y[i00] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(x[i00])*scale);
                }
            }
        }
    }
}

void ggml_compute_forward_rms_norm(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_NONE>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rms_norm_bf16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// modchip: MoE weighted reduction, the MUL of the expert outputs by their router weights followed by the chain of
// ADDs over the experts (matched in ggml_cpu_try_fuse_ops), in one pass: the expert outputs are read once and the
// weighted copy and the partial sums are never written. Every product is rounded before it is added and the adds keep
// the order of the chain (((e0*w0 + e1*w1) + e2*w2) + ...), so the result is bit-identical to the separate ops; the
// empty asm statements on every product (the first one included) keep the compiler from contracting it into an FMA.
#if defined(GGML_CPU_MOE_SUM_FUSION)
void ggml_compute_forward_moe_weighted_sum(
        const ggml_compute_params * params,
        const ggml_tensor * experts,
        const ggml_tensor * weights,
        ggml_tensor * dst,
        float * scratch) {
    const int64_t ne0      = experts->ne[0];
    const int     n_used   = (int) experts->ne[1];
    const int64_t n_tokens = experts->ne[2];

    GGML_ASSERT(n_used >= 1 && n_used <= 16);
    GGML_ASSERT(experts->nb[0] == sizeof(float) && weights->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(dst->ne[0] == ne0 && dst->ne[1] == n_tokens);

    // work items: (token, chunk of columns), so that a decode step with few tokens still spreads over the threads
    constexpr int64_t CH = 512;
    const int64_t n_ch    = (ne0 + CH - 1)/CH;
    const int64_t n_items = n_tokens*n_ch;
    const int64_t i0 = (n_items*params->ith)/params->nth;
    const int64_t i1 = (n_items*(params->ith + 1))/params->nth;

    for (int64_t it = i0; it < i1; ++it) {
        const int64_t t  = it / n_ch;
        const int64_t c0 = (it % n_ch)*CH;
        const int64_t c1 = MIN(ne0, c0 + CH);

        const char * e_t = (const char *) experts->data + t*experts->nb[2];
        const char * w_t = (const char *) weights->data + t*weights->nb[2];
        float * y = scratch ? scratch + t*ne0 : (float *) ((char *) dst->data + t*dst->nb[1]);

        const float * e[16];
        float w[16];
        for (int j = 0; j < n_used; ++j) {
            e[j] = (const float *) (e_t + j*experts->nb[1]);
            w[j] = *(const float *) (w_t + j*weights->nb[1]);
        }

        int64_t i = c0;
        for (; i + 8 <= c1; i += 8) {
            __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(e[0] + i), _mm256_set1_ps(w[0]));
            __asm__("" : "+x"(acc));
            for (int j = 1; j < n_used; ++j) {
                __m256 p = _mm256_mul_ps(_mm256_loadu_ps(e[j] + i), _mm256_set1_ps(w[j]));
                __asm__("" : "+x"(p));
                acc = _mm256_add_ps(acc, p);
            }
            _mm256_storeu_ps(y + i, acc);
        }
        for (; i < c1; ++i) {
            float acc = e[0][i]*w[0];
            __asm__("" : "+x"(acc));
            for (int j = 1; j < n_used; ++j) {
                float p = e[j][i]*w[j];
                __asm__("" : "+x"(p));
                acc = acc + p;
            }
            y[i] = acc;
        }
    }

    if (scratch) {
        // every thread has read its inputs: dst, on the same memory, can be written now
        ggml_barrier(params->threadpool);
        for (int64_t it = i0; it < i1; ++it) {
            const int64_t t  = it / n_ch;
            const int64_t c0 = (it % n_ch)*CH;
            const int64_t c1 = MIN(ne0, c0 + CH);
            memcpy((char *) dst->data + t*dst->nb[1] + c0*sizeof(float), scratch + t*ne0 + c0, (c1 - c0)*sizeof(float));
        }
    }
}

// modchip: depthwise causal 1D conv with 4 taps, dilation d0, stride 1, no padding, built as IM2COL ([4, T, C]) +
// MUL_MAT with w [4, 1, C] + PERMUTE + CONT (the qwen4exp PLE conv): dst[t, c] = sum_k x[c, t + k*d0] * w[c, k]. The
// matched graph writes and re-reads 4 copies of the input and runs C one-row matmuls, then transposes; here 16 channels
// at a time are transposed into a time-major buffer and each output step is one cache line. With F32 weights the
// MUL_MAT rounds each product and adds them in order ((p0 + p1) + p2) + p3 in float without FMA; with F16 weights (the
// GGUF of qwen4exp) it rounds each product to float and adds them in double from 0.0. This kernel does the same (the
// empty asm statements keep the compiler from contracting), so the result is bit-identical.
void ggml_compute_forward_dwconv1d_fused(
        const ggml_compute_params * params,
        const ggml_tensor * x,
        const ggml_tensor * w,
        int d0,
        ggml_tensor * dst) {
    constexpr int KW = 4;
    constexpr int CB = 16;  // channels per block, one cache line of output per step
    constexpr int TB = 256; // output steps per buffer fill

    const int64_t IW = x->ne[0];
    const int64_t C  = dst->ne[0];
    const int64_t T  = dst->ne[1];
    const int64_t H  = (int64_t) (KW - 1)*d0;

    // F16 weights: the MUL_MAT goes through the f16 x f32 dot, which rounds each product to float and adds them in
    // double from 0.0, then rounds the sum to float; this kernel does the same
    const bool wf16 = w->type == GGML_TYPE_F16;

    GGML_ASSERT(w->ne[0] == KW && x->nb[0] == sizeof(float) && w->nb[0] == ggml_type_size(w->type) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16);
    GGML_ASSERT(IW == H + T && x->ne[2]*x->ne[1] == C && w->ne[2] == C);
    GGML_ASSERT(H <= 96);

    alignas(32) float buf[(TB + 96)*CB];
    alignas(32) float wb[KW][CB];
    alignas(32) float tmp[CB];

    // whole blocks of 16 channels per thread
    const int64_t nbk = (C + CB - 1)/CB;
    const int64_t b0  = (nbk*params->ith)/params->nth;
    const int64_t b1  = (nbk*(params->ith + 1))/params->nth;

    for (int64_t bk = b0; bk < b1; ++bk) {
        const int64_t c0  = bk*CB;
        const int     ncb = (int) MIN((int64_t) CB, C - c0);

        // lane j = channel c0 + j; a partial block repeats its last channel
        const char * xr[CB];
        for (int j = 0; j < CB; ++j) {
            const int64_t c = c0 + MIN(j, ncb - 1);
            xr[j] = (const char *) x->data + (c % x->ne[1])*x->nb[1] + (c / x->ne[1])*x->nb[2];
            const char * wr = (const char *) w->data + c*w->nb[2];
            for (int k = 0; k < KW; ++k) {
                wb[k][j] = wf16 ? GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) wr)[k]) : ((const float *) wr)[k];
            }
        }
        __m256 wv[KW][2];
        for (int k = 0; k < KW; ++k) {
            wv[k][0] = _mm256_loadu_ps(wb[k]);
            wv[k][1] = _mm256_loadu_ps(wb[k] + 8);
        }

        for (int64_t t0 = 0; t0 < T; t0 += TB) {
            const int64_t nt = MIN((int64_t) TB, T - t0);

            for (int j = 0; j < CB; ++j) {
                const float * src = (const float *) xr[j] + t0;
                for (int64_t i = 0; i < nt + H; ++i) {
                    buf[i*CB + j] = src[i];
                }
            }

            for (int64_t t = 0; t < nt; ++t) {
                float * yt  = (float *) ((char *) dst->data + (t0 + t)*dst->nb[1]) + c0;
                float * out = ncb == CB ? yt : tmp;
                if (wf16) {
                    for (int h = 0; h < 2; ++h) {
                        __m256d acc_lo = _mm256_setzero_pd();
                        __m256d acc_hi = _mm256_setzero_pd();
                        for (int k = 0; k < KW; ++k) {
                            const __m256 p = _mm256_mul_ps(_mm256_loadu_ps(buf + (t + k*d0)*CB + 8*h), wv[k][h]);
                            acc_lo = _mm256_add_pd(acc_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(p)));
                            acc_hi = _mm256_add_pd(acc_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(p, 1)));
                        }
                        _mm_storeu_ps(out + 8*h + 0, _mm256_cvtpd_ps(acc_lo));
                        _mm_storeu_ps(out + 8*h + 4, _mm256_cvtpd_ps(acc_hi));
                    }
                } else {
                    for (int h = 0; h < 2; ++h) {
                        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(buf + t*CB + 8*h), wv[0][h]);
                        __asm__("" : "+x"(acc));
                        for (int k = 1; k < KW; ++k) {
                            __m256 p = _mm256_mul_ps(_mm256_loadu_ps(buf + (t + k*d0)*CB + 8*h), wv[k][h]);
                            __asm__("" : "+x"(p));
                            acc = _mm256_add_ps(acc, p);
                        }
                        _mm256_storeu_ps(out + 8*h, acc);
                    }
                }
                if (ncb != CB) {
                    memcpy(yt, tmp, ncb*sizeof(float));
                }
            }
        }
    }
}
#endif

// Fused RMS_NORM + MUL: computes dst = rms_norm(src0) * src1 in a single pass.
// This avoids materializing the intermediate rms_norm result in memory.
void ggml_compute_forward_rms_norm_mul_fused(
        const ggml_compute_params * params,
        ggml_tensor * dst_rms_norm,
        ggml_tensor * dst_mul) {

    GGML_ASSERT(dst_mul != nullptr);
    GGML_ASSERT(dst_mul->src[0] == dst_rms_norm || dst_mul->src[1] == dst_rms_norm);

    const ggml_tensor * src0 = dst_rms_norm->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_MUL>(params, dst_rms_norm, dst_mul);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_rms_norm_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients from forward pass output
    const ggml_tensor * src1 = dst->src[1]; // src1 from forward pass

    GGML_ASSERT(ggml_are_same_shape(src0, dst) && ggml_are_same_shape(src0, src1));

    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_BINARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                // src1 is same shape as src0 => same indices
                const int64_t i11 = i01;
                const int64_t i12 = i02;
                const int64_t i13 = i03;

                const float * dz = (float *) ((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                const float * x  = (float *) ((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13);

                ggml_float sum_xx  = 0.0;
                ggml_float sum_xdz = 0.0;

                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    sum_xx  += (ggml_float)(x[i00] * x[i00]);
                    sum_xdz += (ggml_float)(x[i00] * dz[i00]);
                }

                //const float mean     = (float)(sum_xx)/ne00;
                const float mean_eps = (float)(sum_xx)/ne00 + eps;
                const float sum_eps  = (float)(sum_xx) + eps*ne00;
                //const float mean_xdz = (float)(sum_xdz)/ne00;
                // we could cache rms from forward pass to improve performance.
                // to do this implement ggml_rms and compose ggml_rms_norm using ggml_rms.
                //const float rms      = sqrtf(mean_eps);
                const float rrms     = 1.0f / sqrtf(mean_eps);
                //const float scale    = -rrms/(ne00 * mean_eps); // -1/(n*rms**3)

                {
                    // z = rms_norm(x)
                    //
                    // rms_norm(src1) =
                    //     scale(
                    //         src1,
                    //         div(
                    //             1,
                    //             sqrt(
                    //                 add(
                    //                     scale(
                    //                         sum(
                    //                             sqr(
                    //                                 src1)),
                    //                         (1.0/N)),
                    //                     eps))));

                    // postorder:
                    // ## op    args         grad
                    // 00 param src1         grad[#00]
                    // 01 const 1
                    // 02 sqr   (#00)        grad[#02]
                    // 03 sum   (#02)        grad[#03]
                    // 04 const 1/N
                    // 05 scale (#03, #04)   grad[#05]
                    // 06 const eps
                    // 07 add   (#05, #06)   grad[#07]
                    // 08 sqrt  (#07)        grad[#08]
                    // 09 div   (#01,#08)    grad[#09]
                    // 10 scale (#00,#09)    grad[#10]
                    //
                    // backward pass, given grad[#10]
                    // #10: scale
                    // grad[#00] += scale(grad[#10],#09)
                    // grad[#09] += sum(mul(grad[#10],#00))
                    // #09: div
                    // grad[#08] += neg(mul(grad[#09], div(#09,#08)))
                    // #08: sqrt
                    // grad[#07] += mul(grad[#08], div(0.5, #08))
                    // #07: add
                    // grad[#05] += grad[#07]
                    // #05: scale
                    // grad[#03] += scale(grad[#05],#04)
                    // #03: sum
                    // grad[#02] += repeat(grad[#03], #02)
                    // #02:
                    // grad[#00] += scale(mul(#00, grad[#02]), 2.0)
                    //
                    // substitute and simplify:
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, grad[#02]), 2.0)
                    // grad[#02] = repeat(grad[#03], #02)
                    // grad[#02] = repeat(scale(grad[#05],#04), #02)
                    // grad[#02] = repeat(scale(grad[#07],#04), #02)
                    // grad[#02] = repeat(scale(mul(grad[#08], div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(scale(mul(neg(mul(grad[#09], div(#09,#08))), div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(scale(mul(neg(mul(sum(mul(grad[#10],#00)), div(#09,#08))), div(0.5, #08)),#04), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(#09,#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(div(#01,#08),#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(1,#08*#08) * div(0.5, #08) * (1/N)), #02)
                    // grad[#02] = repeat(-(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N)), #02)
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, grad[#02]), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(mul(#00, repeat(-(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N)), #02)), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(scale(#00, -(sum(mul(grad[#10],#00)) * div(1,#07) * div(0.5, #08) * (1/N))), 2.0)
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, -(sum(mul(grad[#10],#00)) * div(1,#07) * div(1,#08) * (1/N)))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,#07*#08) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,#07*#08) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(1,mean_eps*rms) * (-1/N))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*mean_eps))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*(sum_xx/N+eps)))
                    // grad[#00] = scale(grad(#10), #09) + scale(#00, sum(mul(grad[#10],#00)) * div(-1,rms*N*sum_xx+rms*N*eps))
                    // grad[#00] = scale(dz, rrms) + scale(x, sum(mul(dz,x)) * div(-1,rms*N*mean_eps))
                    // grad[#00] = scale(dz, rrms) + scale(x, sum_xdz * div(-1,rms*N*mean_eps))
                    // a = b*c + d*e
                    // a = b*c*f/f + d*e*f/f
                    // a = (b*c*f + d*e*f)*(1/f)
                    // a = (b*c*(1/c) + d*e*(1/c))*(1/(1/c))
                    // a = (b + d*e/c)*c
                    // b = dz, c = rrms, d = x, e = sum_xdz * div(-1,rms*N*mean_eps)
                    // a = (dz + x*sum_xdz * div(-1,rms*N*mean_eps)/rrms)*rrms
                    // a = (dz + x*sum_xdz * div(-1,rms*N*mean_eps)*rms)*rrms
                    // a = (dz + x*sum_xdz * div(-rms,rms*N*mean_eps))*rrms
                    // a = (dz + x*sum_xdz * div(-1,N*mean_eps))*rrms
                    // a = (dz + x*div(-sum_xdz,N*mean_eps))*rrms
                    // a = (dz + x*div(-mean_xdz,mean_eps))*rrms
                    // grad[#00] = scale(dz + scale(x, div(-mean_xdz,mean_eps)),rrms)
                    // grad[#00] = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                    // dx = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                }
                // dx = scale(dz + scale(x, -mean_xdz/mean_eps),rrms)
                // post-order:
                // dx := x
                // dx := scale(dx,-mean_xdz/mean_eps)
                // dx := add(dx, dz)
                // dx := scale(dx, rrms)
                float * dx = (float *) ((char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3);

                // dx[i00] = (dz + x*(-sum_xdz/sum_eps)) * rrms
                // note: https://github.com/ggml-org/ggml/issues/1491
                const float scale_x = (float) (-sum_xdz) / sum_eps;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    dx[i00] = (dz[i00] + x[i00] * scale_x) * rrms;
                }
            }
        }
    }
}

void ggml_compute_forward_rms_norm_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rms_norm_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_group_norm

static void ggml_compute_forward_group_norm_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    // TODO: optimize

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));

    int n_channels = src0->ne[2];
    int n_groups = dst->op_params[0];
    int n_channels_per_group = (n_channels + n_groups - 1) / n_groups;
    for (int i = ith; i < n_groups; i += nth) {
        int start = i * n_channels_per_group;
        int end = start + n_channels_per_group;
        if (end > n_channels) {
            end = n_channels;
        }
        int step = end - start;

        for (int64_t i03 = 0; i03 < ne03; i03++) {
            ggml_float sum = 0.0;
            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * x = (float *)((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);

                    ggml_float sumr = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        sumr += (ggml_float)x[i00];
                    }
                    sum += sumr;
                }
            }
            const float mean = sum / (ne00 * ne01 * step);

            ggml_float sum2 = 0.0;
            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * x = (float *)((char *) src0->data + i01 * nb01 + i02 * nb02 + i03 * nb03);

                    float * y = (float *)((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);

                    ggml_float sumr = 0.0;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        float v = x[i00] - mean;
                        y[i00] = v;
                        sumr += (ggml_float)(v * v);
                    }
                    sum2 += sumr;
                }
            }
            const float variance = sum2 / (ne00 * ne01 * step);
            const float scale = 1.0f / sqrtf(variance + eps);

            for (int64_t i02 = start; i02 < end; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    float * y = (float *)((char *) dst->data + i01 * nb1 + i02 * nb2 + i03 * nb3);
                    ggml_vec_scale_f32(ne00, y, scale);
                }
            }
        }
    }
}

void ggml_compute_forward_group_norm(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_group_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_l2_norm

static void ggml_compute_forward_l2_norm_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_ASSERT(eps >= 0.0f);

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const char * x = (const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03;

                ggml_float sum = 0.0;
                for (int64_t i00 = 0; i00 < ne00; i00++) {
                    const float xi = *(const float *) (x + i00*nb00);
                    sum += (ggml_float)(xi * xi);
                }

                const float scale = 1.0f/fmaxf(sqrtf(sum), eps);

                char * y = (char *) dst->data + i01*nb1 + i02*nb2 + i03*nb3;

                if (nb00 == sizeof(float) && nb0 == sizeof(float)) {
                    memcpy(y, x, ne00 * sizeof(float));
                    ggml_vec_scale_f32(ne00, (float *) y, scale);
                } else {
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        const float xi = *(const float *) (x + i00*nb00);
                        *(float *) (y + i00*nb0) = xi * scale;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_l2_norm(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_l2_norm_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_out_prod

static void ggml_compute_forward_out_prod_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    GGML_ASSERT(ne2 % ne02 == 0);
    GGML_ASSERT(ne3 % ne03 == 0);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    // dst[:,:,:,:] = 0
    // for i2,i3:
    //   for i1:
    //     for i01:
    //       for i0:
    //         dst[i0,i1,i2,i3] += src0[i0,i01,i2,i3] * src1[i1,i01,i2,i3]

    // parallelize by last three dimensions

    // total rows in dst
    const int64_t nr = ne1*ne2*ne3;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // block-tiling attempt
    const int64_t blck_0 = MAX(GGML_VEC_MAD_UNROLL, 32);
    const int64_t blck_1 = 16;

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    for (int64_t bir = ir0; bir < ir1; bir += blck_1) {
        const int64_t bir1 = MIN(bir + blck_1, ir1);
        for (int64_t bi01 = 0; bi01 < ne01; bi01 += blck_0) {
            const int64_t bne01 = MIN(bi01 + blck_0, ne01);
            for (int64_t ir = bir; ir < bir1; ++ir) {
                // dst indices
                const int64_t i3 = ir/(ne2*ne1);
                const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
                const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

                const int64_t i02 = i2 / dps2;
                const int64_t i03 = i3 / dps3;

                //const int64_t i10 = i1;
                const int64_t i12 = i2;
                const int64_t i13 = i3;

#if GGML_VEC_MAD_UNROLL > 2
                const int64_t bne01_unroll = bne01 - (bne01 % GGML_VEC_MAD_UNROLL);
                for (int64_t i01 = bi01; i01 < bne01_unroll; i01 += GGML_VEC_MAD_UNROLL) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1   + i2*nb2   + i3*nb3));

                    ggml_vec_mad_f32_unroll(ne0, nb01, nb11, d, s0, s1);
                }
                for (int64_t i01 = bne01_unroll; i01 < bne01; ++i01) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1   + i2*nb2   + i3*nb3));

                    ggml_vec_mad_f32(ne0, d, s0, *s1);
                }
#else
                for (int64_t i01 = bi01; i01 < bne01; ++i01) {
                    const int64_t i11 = i01;

                    float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
                    float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
                    float * d  = (float *) ((char *)  dst->data + (          i1*nb1 + i2*nb2 + i3*nb3));

                    ggml_vec_mad_f32(ne0, d, s0, *s1);
                }
#endif
            }
        }
    }
}

static void ggml_compute_forward_out_prod_q_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int ith = params->ith;
    const int nth = params->nth;

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    GGML_ASSERT(ne02 == ne12);
    GGML_ASSERT(ne03 == ne13);
    GGML_ASSERT(ne2  == ne12);
    GGML_ASSERT(ne3  == ne13);

    // we don't support permuted src0 dim0
    GGML_ASSERT(nb00 == ggml_type_size(type));

    // dst dim0 cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    // parallelize by last three dimensions

    // total rows in dst
    const int64_t nr = ne1*ne2*ne3;

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    // dst[:,:,:,:] = 0
    // for i2,i3:
    //   for i1:
    //     for i01:
    //       for i0:
    //         dst[i0,i1,i2,i3] += src0[i0,i01,i2,i3] * src1[i1,i01,i2,i3]

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        // dst indices
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        const int64_t i02 = i2;
        const int64_t i03 = i3;

        //const int64_t i10 = i1;
        const int64_t i12 = i2;
        const int64_t i13 = i3;

        for (int64_t i01 = 0; i01 < ne01; ++i01) {
            const int64_t i11 = i01;

            float * s0 = (float *) ((char *) src0->data + (          i01*nb01 + i02*nb02 + i03*nb03));
            float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
            float * d  = (float *) ((char *)  dst->data + (          i1*nb1 + i2*nb2 + i3*nb3));

            dequantize_row_q(s0, wdata, ne0);
            ggml_vec_mad_f32(ne0, d, wdata, *s1);
        }
    }
}

static void ggml_compute_forward_out_prod_f16_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ne02 == ne12);
    GGML_ASSERT(ne03 == ne13);
    GGML_ASSERT(ne2  == ne12);
    GGML_ASSERT(ne3  == ne13);

    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb0  == sizeof(float));

    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);
    GGML_ASSERT(ne2 == ne02);
    GGML_ASSERT(ne3 == ne03);

    if (ith == 0) {
        ggml_vec_set_f32(ne0*ne1*ne2*ne3, (float *)dst->data, 0);
    }
    ggml_barrier(params->threadpool);

    const int64_t nr = ne1*ne2*ne3;
    const int64_t dr = (nr + nth - 1)/nth;
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    float * wdata = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32) * ith;

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i3 = ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 = (ir - i3*ne2*ne1 - i2*ne1);

        const int64_t i02 = i2;
        const int64_t i03 = i3;

        const int64_t i12 = i2;
        const int64_t i13 = i3;

        float * d = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2 + i3*nb3));

        for (int64_t i01 = 0; i01 < ne01; ++i01) {
            const int64_t i11 = i01;
            ggml_fp16_t * s0 = (ggml_fp16_t *) ((char *) src0->data + (i01*nb01 + i02*nb02 + i03*nb03));
            float * s1 = (float *) ((char *) src1->data + (i1*nb10 + i11*nb11 + i12*nb12 + i13*nb13));
            ggml_fp16_to_fp32_row(s0, wdata, ne0);
            ggml_vec_mad_f32(ne0, d, wdata, *s1);
        }
    }
}

void ggml_compute_forward_out_prod(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_FRACTAL_64:
        case GGML_TYPE_VQ3_64:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_out_prod_q_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_out_prod_f16_f32(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_out_prod_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_scale

static void ggml_compute_forward_scale_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0));
    GGML_ASSERT(ggml_is_contiguous_rows(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    float s; // scale factor
    float b; // bias

    memcpy(&s, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&b, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i = ir0; i < ir1; i++) {
        const int64_t i1 = i % ne01;
        const int64_t i2 = (i / ne01) % ne02;
        const int64_t i3 = i / (ne01*ne02);

        float *       y = (float *)       ((char *) dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
        const float * x = (const float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        if (b == 0.0f) {
#if defined(__AVX2__)
            static const int mc_sc_fused = []() {
                const char * e = getenv("MODCHIP_RMS_FUSED_SCALE");
                return (e && atoi(e) != 0) ? 1 : 0;
            }();
            if (mc_sc_fused) {
                const __m256 vs = _mm256_set1_ps(s);
                int j = 0;
                for (; j + 31 < nc; j += 32) {
                    const __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(x + j +  0), vs);
                    const __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(x + j +  8), vs);
                    const __m256 r2 = _mm256_mul_ps(_mm256_loadu_ps(x + j + 16), vs);
                    const __m256 r3 = _mm256_mul_ps(_mm256_loadu_ps(x + j + 24), vs);
                    _mm256_storeu_ps(y + j +  0, r0);
                    _mm256_storeu_ps(y + j +  8, r1);
                    _mm256_storeu_ps(y + j + 16, r2);
                    _mm256_storeu_ps(y + j + 24, r3);
                }
                for (; j + 7 < nc; j += 8) {
                    _mm256_storeu_ps(y + j, _mm256_mul_ps(_mm256_loadu_ps(x + j), vs));
                }
                for (; j < nc; j++) {
                    y[j] = x[j] * s;
                }
            } else
#endif
            {
                if (dst->data != src0->data) {
                    // src0 is same shape as dst => same indices
                    // TODO: add x parameter to ggml_vec_scale_f32 and remove this memcpy
                    memcpy(y, x, nc * sizeof(float));
                }
                ggml_vec_scale_f32(nc, y, s);
            }
        } else {
            ggml_vec_mad1_f32(nc, y, x, s, b);
        }
    }
}

template <typename T>
static void ggml_compute_forward_scale_half(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0));
    GGML_ASSERT(ggml_is_contiguous_rows(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    float s; // scale factor
    float b; // bias

    memcpy(&s, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&b, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i = ir0; i < ir1; i++) {
        const int64_t i1 = i % ne01;
        const int64_t i2 = (i / ne01) % ne02;
        const int64_t i3 = i / (ne01*ne02);

        const T * x = (const T *) ((const char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);
        T       * y = (T *)       ((char *)       dst->data  + i1*nb1  + i2*nb2  + i3*nb3);
        for (int k = 0; k < nc; k++) {
            y[k] = type_conversion_table<T>::from_f32(s*type_conversion_table<T>::to_f32(x[k]) + b);
        }
    }
}

void ggml_compute_forward_scale(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_scale_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_scale_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_scale_half<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_set

static void ggml_compute_forward_set_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during set
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during set
    const size_t nb0 = ggml_element_size(src0);

    const int im0 = (ne10 == 0 ? 0 : ne10-1);
    const int im1 = (ne11 == 0 ? 0 : ne11-1);
    const int im2 = (ne12 == 0 ? 0 : ne12-1);
    const int im3 = (ne13 == 0 ? 0 : ne13-1);

    GGML_ASSERT(offset + im0*nb0  + im1*nb1  + im2*nb2  + im3*nb3  <= ggml_nbytes(dst));

    GGML_ASSERT(nb10 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

        ggml_vec_cpy_f32(nc,
                (float *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (float *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
    }
}

static void ggml_compute_forward_set_i32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(src0));

    // view src0 and dst with these strides and data offset inbytes during set
    // nb0 is implicitly element_size because src0 and dst are contiguous
    size_t nb1     = ((int32_t *) dst->op_params)[0];
    size_t nb2     = ((int32_t *) dst->op_params)[1];
    size_t nb3     = ((int32_t *) dst->op_params)[2];
    size_t offset  = ((int32_t *) dst->op_params)[3];
    bool   inplace = (bool) ((int32_t *) dst->op_params)[4];

    if (!inplace) {
        if (params->ith == 0) {
            // memcpy needs to be synchronized across threads to avoid race conditions.
            // => do it in INIT phase
            memcpy(
                ((char *)  dst->data),
                ((char *) src0->data),
                ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src1);
    const int nc = src1->ne[0];

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne)
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

    // src0 and dst as viewed during set
    const size_t nb0 = ggml_element_size(src0);

    const int im0 = (ne10 == 0 ? 0 : ne10-1);
    const int im1 = (ne11 == 0 ? 0 : ne11-1);
    const int im2 = (ne12 == 0 ? 0 : ne12-1);
    const int im3 = (ne13 == 0 ? 0 : ne13-1);

    GGML_ASSERT(offset + im0*nb0  + im1*nb1  + im2*nb2  + im3*nb3  <= ggml_nbytes(dst));

    GGML_ASSERT(nb10 == sizeof(int32_t));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int ir = ir0; ir < ir1; ++ir) {
        // src0 and dst are viewed with shape of src1 and offset
        // => same indices
        const int i3 = ir/(ne12*ne11);
        const int i2 = (ir - i3*ne12*ne11)/ne11;
        const int i1 = (ir - i3*ne12*ne11 - i2*ne11);

        ggml_vec_cpy_i32(nc,
                (int32_t *) ((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + offset),
                (int32_t *) ((char *) src1->data + i3*nb13 + i2*nb12 + i1*nb11));
    }
}

void ggml_compute_forward_set(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_set_f32(params, dst);
            } break;
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_set_i32(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_FRACTAL_64:
        case GGML_TYPE_VQ3_64:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cpy

void ggml_compute_forward_cpy(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_dup(params, dst);
}

// ggml_compute_forward_cont

void ggml_compute_forward_cont(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    ggml_compute_forward_dup(params, dst);
}

// ggml_compute_forward_get_rows

// modchip: the qwen4exp QSA indexer gathered the pooled keys of all n_pool pools with GET_ROWS from the KV storage
// (q8_0) into an F32 tensor that only the lightning indexer reads: at 98K tokens of context 24.6K rows, 12.6 MB written
// and read again per layer and decoded token. The graph marks that GET_ROWS (op_params[15] = MC_LI_LAZY_MAGIC) when it
// and the indexer run on the CPU; it is then not computed, and the indexer converts the rows it reads straight from the
// source with the same to_float as GET_ROWS, so the scores are bit-identical. MODCHIP_LI_LAZY=0: off; unset or 1: on
// for hosts without AVX-512; 2: on everywhere.
#define MC_LI_LAZY_MAGIC 0x4D434C47
static bool mc_li_lazy_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_LI_LAZY");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
#if defined(__AVX512F__)
        return v == 2;
#else
        return v >= 1;
#endif
    }();
    return en;
}

static bool mc_li_lazy_marked(const ggml_tensor * g) {
    return g != nullptr && g->op == GGML_OP_GET_ROWS && ((const int32_t *) g->op_params)[15] == MC_LI_LAZY_MAGIC &&
           mc_li_lazy_enabled();
}

// the marked GET_ROWS behind the K of a lightning indexer (K itself or the GET_ROWS it views), or null
static const ggml_tensor * mc_li_lazy_rows(const ggml_tensor * k) {
    const ggml_tensor * g = k->op == GGML_OP_GET_ROWS ? k : k->view_src;
    if (!mc_li_lazy_marked(g)) {
        return nullptr;
    }
    const ggml_tensor * src = g->src[0];
    const ggml_tensor * idx = g->src[1];
    GGML_ASSERT(idx->type == GGML_TYPE_I32 && idx->nb[0] == sizeof(int32_t) && ggml_nelements(idx) == idx->ne[0]);
    GGML_ASSERT(idx->ne[0] == k->ne[2] && k->ne[1] == 1 && k->ne[3] == 1 && k->type == GGML_TYPE_F32);
    GGML_ASSERT(src->ne[0] == k->ne[0] && src->ne[2] == 1 && src->ne[3] == 1);
    GGML_ASSERT(src->type == GGML_TYPE_F32 || ggml_get_type_traits(src->type)->to_float != nullptr);
    return g;
}

// the source row of key ik of a lazy gather
static inline const char * mc_li_lazy_row(const ggml_tensor * g, int64_t ik) {
    const int32_t i01 = ((const int32_t *) g->src[1]->data)[ik];
    GGML_ASSERT(i01 >= 0 && i01 < g->src[0]->ne[1]);
    return (const char *) g->src[0]->data + i01*g->src[0]->nb[1];
}

static void ggml_compute_forward_get_rows_q(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    const ggml_type type = src0->type;
    ggml_to_float_t const dequantize_row_q = ggml_get_type_traits(type)->to_float;

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == ggml_type_size(type));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        dequantize_row_q(
                (const void *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                     (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);
    }
}

static void ggml_compute_forward_get_rows_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(ggml_fp16_t));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_cpu_fp16_to_fp32(
            (const ggml_fp16_t*) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                       (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);
    }
}

static void ggml_compute_forward_get_rows_bf16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(ggml_bf16_t));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_cpu_bf16_to_fp32(
            (const ggml_bf16_t *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                        (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);
    }
}

static void ggml_compute_forward_get_rows_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ggml_nelements(src1);

    assert(ne0  == nc);
    assert(ne02 == ne11);
    assert(nb00 == sizeof(float));
    assert(ggml_nrows(dst) == nr);

    const int ith = params->ith;
    const int nth = params->nth;

    if (nr < nth && nr * nc >= 16384 && nb0 == sizeof(float)) {
        const int64_t dc  = (nc + nth - 1) / nth;
        const int64_t ic0 = dc * ith;
        const int64_t ic1 = MIN(ic0 + dc, nc);
        const int64_t n_col = ic1 - ic0;
        if (n_col > 0) {
            for (int64_t i = 0; i < nr; ++i) {
                const int64_t i12 = i / (ne11 * ne10);
                const int64_t i11 = (i - i12 * ne11 * ne10) / ne10;
                const int64_t i10 = (i - i12 * ne11 * ne10 - i11 * ne10);
                const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

                GGML_ASSERT(i01 >= 0 && i01 < ne01);

                ggml_vec_cpy_f32(n_col,
                        (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3)  + ic0,
                        (float *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03) + ic0);
            }
        }
        return;
    }

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int64_t i = ir0; i < ir1; ++i) {
        const int64_t i12 = i/(ne11*ne10);
        const int64_t i11 = (i - i12*ne11*ne10)/ne10;
        const int64_t i10 = (i - i12*ne11*ne10 - i11*ne10);
        const int64_t i01 = *(int32_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

        GGML_ASSERT(i01 >= 0 && i01 < ne01);

        ggml_vec_cpy_f32(nc,
                (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3),
                (float *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03));
    }
}

void ggml_compute_forward_get_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    // modchip: a pooled-key gather that the lightning indexer reads from its source (see mc_li_lazy_rows)
    if (mc_li_lazy_marked(dst)) {
        return;
    }

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_FRACTAL_64:
        case GGML_TYPE_VQ3_64:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
            {
                ggml_compute_forward_get_rows_q(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rows_f16(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_get_rows_bf16(params, dst);
            } break;
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
            {
                ggml_compute_forward_get_rows_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    //static bool first = true;
    //printf("ne0 = %d, ne1 = %d, ne2 = %d\n", dst->ne[0], dst->ne[1], dst->ne[2]);
    //if (first) {
    //    first = false;
    //} else {
    //    for (int k = 0; k < dst->ne[1]; ++k) {
    //        for (int j = 0; j < dst->ne[0]/16; ++j) {
    //            for (int i = 0; i < 16; ++i) {
    //                printf("%8.4f ", ((float *) dst->data)[k*dst->ne[0] + j*16 + i]);
    //            }
    //            printf("\n");
    //        }
    //        printf("\n");
    //    }
    //    printf("\n");
    //    exit(0);
    //}
}

// modchip: MODCHIP_SET_ROWS_SPLIT=0 keeps the split over src rows only (see ggml_compute_forward_set_rows_impl);
// on by default in AVX2 (no AVX-512) builds, =2 enables it in the others
static bool ggml_set_rows_split_is_active() {
    static const bool active = [] {
        const char * e = getenv("MODCHIP_SET_ROWS_SPLIT");
        const int mode = e ? atoi(e) : 1;
        return GGML_HC_USE_AVX2 ? mode > 0 : mode >= 2;
    }();
    return active;
}

template<typename src_t, typename idx_t>
static void ggml_compute_forward_set_rows_impl(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t nc = ne00;
    const int64_t nr = ne01;

    assert(ne0  == nc);
    assert(ne2  == ne02);
    assert(ne3  == ne03);
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    assert(ne02 % ne11 == 0);
    assert(ne03 % ne12 == 0);

    const int ith = params->ith;
    const int nth = params->nth;

    const size_t rs = ggml_row_size(src0->type, nc);

    ggml_from_float_t const from_float = ggml_get_type_traits_cpu(dst->type)->from_float;

    // modchip: with fewer src rows than threads (e.g. the K rollback slots of the conv state, 3 rows of
    // 3 floats per channel) only nr threads worked through every (i02, i03). Split the flattened
    // (i, i02, i03) range instead; each item still writes one dst row, in the same per-row way.
    const bool split_all = nr < nth && ne02*ne03 > 1 && ggml_set_rows_split_is_active();

    // rows per thread
    const int64_t nr_all = split_all ? nr*ne02*ne03 : nr;
    const int64_t dr = (nr_all + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = std::min(ir0 + dr, nr_all);

    // modchip: the flattened split visits tens of thousands of tiny rows (3 floats per channel and slot of the conv
    // state): walk the indices instead of dividing for every row, and copy F32 into F32 directly (from_float is a
    // memcpy there). Same rows, same bytes.
    if constexpr (std::is_same_v<src_t, float>) {
        if (split_all) {
            const bool f32_dst = dst->type == GGML_TYPE_F32;
            int64_t i   = ir0 % nr;
            int64_t i02 = (ir0 / nr) % ne02;
            int64_t i03 = ir0 / (nr*ne02);
            for (int64_t ii = ir0; ii < ir1; ++ii) {
                const int64_t i12 = ne12 == 1 ? 0 : i03 % ne12;
                const int64_t i11 = ne11 == 1 ? 0 : i02 % ne11;

                const int64_t i1 = *(idx_t *) ((char *) src1->data + i*nb10 + i11*nb11 + i12*nb12);

                GGML_ASSERT(i1 >= 0 && i1 < ne1);

                const float * s = (const float *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03);
                char        * d = (char *) dst->data + i1*nb1 + i02*nb2 + i03*nb3;
                if (f32_dst) {
                    for (int64_t k = 0; k < nc; ++k) {
                        ((float *) d)[k] = s[k];
                    }
                } else {
                    from_float(s, d, nc);
                }

                if (++i == nr) {
                    i = 0;
                    if (++i02 == ne02) {
                        i02 = 0;
                        ++i03;
                    }
                }
            }
            return;
        }
    }

    for (int64_t j03 = 0; j03 < (split_all ? 1 : ne03); ++j03) {
        for (int64_t j02 = 0; j02 < (split_all ? 1 : ne02); ++j02) {
            for (int64_t ii = ir0; ii < ir1; ++ii) {
                const int64_t i   = split_all ? ii % nr : ii;
                const int64_t i02 = split_all ? (ii / nr) % ne02 : j02;
                const int64_t i03 = split_all ? ii / (nr*ne02) : j03;

                const int64_t i12 = i03%ne12;
                const int64_t i11 = i02%ne11;
                const int64_t i10 = i;

                const int64_t i1 = *(idx_t *) ((char *) src1->data + i10*nb10 + i11*nb11 + i12*nb12);

                GGML_ASSERT(i1 >= 0 && i1 < ne1);

                if constexpr (std::is_same_v<src_t, float>) {
                    from_float(
                            (const float *) ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3), nc);
                } else if constexpr (std::is_same_v<src_t, ggml_fp16_t>) {
                    if (dst->type == GGML_TYPE_F16) {
                        memcpy(
                                            ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3),
                                            ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            rs);
                    } else {
                        float * wdata = (float *) params->wdata + (nc + CACHE_LINE_SIZE_F32) * ith;
                        ggml_fp16_to_fp32_row(
                                (const ggml_fp16_t *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03),
                                wdata, nc);
                        from_float(wdata,
                                ((char *) dst->data + i1*nb1 + i02*nb2 + i03*nb3), nc);
                    }
                } else if constexpr (std::is_same_v<src_t, ggml_bf16_t>) {
                    if (dst->type == GGML_TYPE_BF16) {
                        memcpy(
                                            ((char *)  dst->data + i1*nb1  + i02*nb2  + i03*nb3),
                                            ((char *) src0->data +  i*nb01 + i02*nb02 + i03*nb03),
                                            rs);
                    } else {
                        float * wdata = (float *) params->wdata + (nc + CACHE_LINE_SIZE_F32) * ith;
                        ggml_bf16_to_fp32_row(
                                (const ggml_bf16_t *) ((char *) src0->data + i*nb01 + i02*nb02 + i03*nb03),
                                wdata, nc);
                        from_float(wdata,
                                ((char *) dst->data + i1*nb1 + i02*nb2 + i03*nb3), nc);
                    }
                } else {
                    GGML_ABORT("src0->type = %d (%s) not supported", src0->type, ggml_type_name(src0->type));
                }
            }
        }
    }
}

void ggml_compute_forward_set_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<float, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<float, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        case GGML_TYPE_F16:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<ggml_fp16_t, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<ggml_fp16_t, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                if (src1->type == GGML_TYPE_I64) {
                    ggml_compute_forward_set_rows_impl<ggml_bf16_t, int64_t>(params, dst);
                } else if (src1->type == GGML_TYPE_I32) {
                    ggml_compute_forward_set_rows_impl<ggml_bf16_t, int32_t>(params, dst);
                } else {
                    GGML_ABORT("src1->type = %d (%s) not supported", src1->type, ggml_type_name(src1->type));
                }
            } break;
        default:
            {
                GGML_ABORT("src0->type = %d (%s) not supported", src0->type, ggml_type_name(src0->type));
            }
    }
}

// ggml_compute_forward_get_rows_back

static void ggml_compute_forward_get_rows_back_f32_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(dst));

    // ggml_compute_forward_dup_same_cont(params, opt0, dst);

    memset(dst->data, 0, ggml_nbytes(dst));

    const int nc = src0->ne[0];
    const int nr = ggml_nelements(src1);

    GGML_ASSERT( dst->ne[0] == nc);
    GGML_ASSERT(src0->nb[0] == sizeof(ggml_fp16_t));

    for (int i = 0; i < nr; ++i) {
        const int r = ((int32_t *) src1->data)[i];

        GGML_ASSERT(r >= 0 && r < dst->ne[1]);

        for (int j = 0; j < nc; ++j) {
            ggml_fp16_t v = ((ggml_fp16_t *) ((char *) src0->data + i*src0->nb[1]))[j];
            ((float *) ((char *) dst->data + r*dst->nb[1]))[j] += GGML_CPU_FP16_TO_FP32(v);
        }
    }
}

static void ggml_compute_forward_get_rows_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (params->ith != 0) {
        return;
    }

    GGML_ASSERT(ggml_is_contiguous(dst));

    // ggml_compute_forward_dup_same_cont(params, opt0, dst);

    memset(dst->data, 0, ggml_nbytes(dst));

    const int nc = src0->ne[0];
    const int nr = ggml_nelements(src1);

    GGML_ASSERT( dst->ne[0] == nc);
    GGML_ASSERT(src0->nb[0] == sizeof(float));

    for (int i = 0; i < nr; ++i) {
        const int r = ((int32_t *) src1->data)[i];

        GGML_ASSERT(r >= 0 && r < dst->ne[1]);

        ggml_vec_add_f32(nc,
                (float *) ((char *)  dst->data + r*dst->nb[1]),
                (float *) ((char *)  dst->data + r*dst->nb[1]),
                (float *) ((char *) src0->data + i*src0->nb[1]));
    }
}

void ggml_compute_forward_get_rows_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rows_back_f32_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_get_rows_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    //static bool first = true;
    //printf("ne0 = %d, ne1 = %d, ne2 = %d\n", dst->ne[0], dst->ne[1], dst->ne[2]);
    //if (first) {
    //    first = false;
    //} else {
    //    for (int k = 0; k < dst->ne[1]; ++k) {
    //        for (int j = 0; j < dst->ne[0]/16; ++j) {
    //            for (int i = 0; i < 16; ++i) {
    //                printf("%8.4f ", ((float *) dst->data)[k*dst->ne[0] + j*16 + i]);
    //            }
    //            printf("\n");
    //        }
    //        printf("\n");
    //    }
    //    printf("\n");
    //    exit(0);
    //}
}

// ggml_compute_forward_diag

template <typename T>
static void ggml_compute_forward_diag_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    if (params->ith != 0) {
        return;
    }

    // TODO: handle transposed/permuted matrices

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(ne00 == ne0);
    GGML_ASSERT(ne00 == ne1);
    GGML_ASSERT(ne01 == 1);
    GGML_ASSERT(ne02 == ne2);
    GGML_ASSERT(ne03 == ne3);

    GGML_ASSERT(nb00 == sizeof(T));
    GGML_ASSERT(nb0  == sizeof(T));

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            for (int i1 = 0; i1 < ne1; i1++) {
                T * d = (T *)((char *)  dst->data + i3*nb3  + i2*nb2 + i1*nb1);
                T * s = (T *)((char *) src0->data + i3*nb03 + i2*nb02);
                for (int i0 = 0; i0 < i1; i0++) {
                    d[i0] = 0;
                }
                d[i1] = s[i1];
                for (int i0 = i1+1; i0 < ne0; i0++) {
                    d[i0] = 0;
                }
            }
        }
    }
}

void ggml_compute_forward_diag(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_diag_t<uint32_t>(params, dst);
            } break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_diag_t<uint16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_soft_max

static void ggml_compute_forward_soft_max_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    assert(ggml_is_contiguous(dst));
    assert(ggml_are_same_shape(src0, dst));

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t nb11 = src1 ? src1->nb[1] : 1;
    const int64_t nb12 = src1 ? src1->nb[2] : 1;
    const int64_t nb13 = src1 ? src1->nb[3] : 1;

    const int64_t ne12 = src1 ? src1->ne[2] : 1;
    const int64_t ne13 = src1 ? src1->ne[3] : 1;

    // TODO: is this supposed to be ceil instead of floor?
    //       https://huggingface.co/mosaicml/mpt-7b/blob/main/attention.py#L370
    const uint32_t n_head      = ne02;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    float * wp = (float *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

    const bool use_f16 = (src1 && src1->type == GGML_TYPE_F16);

    // sinks
    const float * sk = src2 ? (float *)((char *) src2->data) : nullptr;

    for (int64_t i03 = 0; i03 < ne03; i03++) {
        for (int64_t i02 = 0; i02 < ne02; i02++) {
            for (int64_t i01 = ith; i01 < ne01; i01 += nth) {
                const int64_t i11 = i01;
                const int64_t i12 = i02%ne12;
                const int64_t i13 = i03%ne13;

                // ALiBi
                const uint32_t h = i02; // head
                const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

                float * sp = (float *)((char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
                float * dp = (float *)((char *)  dst->data + i01*nb1  + i02*nb2  + i03*nb3);

                // broadcast the mask across rows
                ggml_fp16_t * mp_f16 = src1 ? (ggml_fp16_t *)((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13) : NULL;
                float       * mp_f32 = src1 ? (float       *)((char *) src1->data + i11*nb11 + i12*nb12 + i13*nb13) : NULL;

                ggml_vec_cpy_f32  (ne00, wp, sp);
                ggml_vec_scale_f32(ne00, wp, scale);
                if (mp_f32) {
                    if (use_f16) {
                        for (int i = 0; i < ne00; ++i) {
                            wp[i] += slope*GGML_CPU_FP16_TO_FP32(mp_f16[i]);
                        }
                    } else {
                        for (int i = 0; i < ne00; ++i) {
                            wp[i] += slope*mp_f32[i];
                        }
                    }
                }

#ifndef NDEBUG
                for (int i = 0; i < ne00; ++i) {
                    //printf("p[%d] = %f\n", i, p[i]);
                    assert(!isnan(wp[i]));
                }
#endif // NDEBUG

                float max = -INFINITY;
                ggml_vec_max_f32(ne00, &max, wp);

                // if we have sinks, make a correction as if they were included in the softmax
                if (sk) {
                    max = MAX(max, sk[i02]);
                }

                ggml_float sum = ggml_vec_soft_max_f32(ne00, dp, wp, max);
                assert(sum > 0.0);

                if (sk) {
                    sum += (ggml_float) expf(sk[i02] - max);
                }

                sum = 1.0/sum;
                ggml_vec_scale_f32(ne00, dp, sum);

#ifndef NDEBUG
                for (int i = 0; i < ne00; ++i) {
                    assert(!isnan(dp[i]));
                    assert(!isinf(dp[i]));
                }
#endif // NDEBUG
            }
        }
    }
}

void ggml_compute_forward_soft_max(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_soft_max_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_soft_max_ext_back

static void ggml_compute_forward_soft_max_ext_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_are_same_shape(src1, dst));

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    GGML_ASSERT(max_bias == 0.0f);

    // TODO: handle transposed/permuted matrices

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc = src0->ne[0];
    const int nr = ggml_nrows(src0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    for (int i1 = ir0; i1 < ir1; i1++) {
        float *dy = (float *)((char *) src0->data + i1*src0->nb[1]);
        float *y  = (float *)((char *) src1->data + i1*src1->nb[1]);
        float *dx = (float *)((char *) dst->data  + i1*dst->nb[1]);

#ifndef NDEBUG
        for (int i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(dy[i]));
            assert(!isnan(y[i]));
        }
#endif // NDEBUG
        // Jii = yi - yi*yi
        // Jij = -yi*yj
        // J = diag(y)-y.T*y
        // dx = J * dy
        // dxk = sum_i(Jki * dyi)
        // dxk = sum_i(-yk*yi * dyi) - (-yk*yk)*dyk + (yk - yk*yk)*dyk
        // dxk = sum_i(-yk*yi * dyi) + yk*yk*dyk + yk*dyk - yk*yk*dyk
        // dxk = sum_i(-yk*yi * dyi) + yk*dyk
        // dxk = -yk * sum_i(yi * dyi) + yk*dyk
        // dxk = -yk * dot(y, dy) + yk*dyk
        // dxk = yk * (- dot(y, dy) + dyk)
        // dxk = yk * (dyk - dot(y, dy))
        //
        // post-order:
        // dot_y_dy := dot(y, dy)
        // dx := dy
        // dx := dx - dot_y_dy
        // dx := dx * y

        // linear runtime, no additional memory
        float dot_y_dy = 0;
        ggml_vec_dot_f32(nc, &dot_y_dy, 0, y, 0, dy, 0, 1);
        for (int i = 0; i < nc; i++) {
            dx[i] = scale * (dy[i] - dot_y_dy) * y[i];
        }

#ifndef NDEBUG
        for (int i = 0; i < nc; ++i) {
            assert(!isnan(dx[i]));
            assert(!isinf(dx[i]));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_soft_max_ext_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_soft_max_ext_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_clamp

static void ggml_compute_forward_clamp_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    float min;
    float max;
    memcpy(&min, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(float));
    GGML_ASSERT(nb00 == sizeof(float));

    for (int j = ith; j < n; j += nth) {
        const int64_t i1 = j % ne01;
        const int64_t i2 = (j / ne01) % ne02;
        const int64_t i3 = j / (ne01*ne02);

        float * dst_ptr  = (float *) ((char *)  dst->data + i1*nb1  + i2*nb2  + i3*nb3);
        float * src0_ptr = (float *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        for (int i = 0; i < nc; i++) {
            dst_ptr[i] = MAX(MIN(src0_ptr[i], max), min);
        }
    }
}

template <typename T>
static void ggml_compute_forward_clamp_half(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    float min;
    float max;
    memcpy(&min, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max, (float *) dst->op_params + 1, sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int n  = ggml_nrows(src0);
    const int nc = src0->ne[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(T));
    GGML_ASSERT(nb00 == sizeof(T));

    for (int j = ith; j < n; j += nth) {
        const int64_t i1 = j % ne01;
        const int64_t i2 = (j / ne01) % ne02;
        const int64_t i3 = j / (ne01*ne02);

        T * dst_ptr  = (T *) ((char *)  dst->data + i1*nb1  + i2*nb2  + i3*nb3);
        T * src0_ptr = (T *) ((char *) src0->data + i1*nb01 + i2*nb02 + i3*nb03);

        for (int i = 0; i < nc; i++) {
            float v = type_conversion_table<T>::to_f32(src0_ptr[i]);
            dst_ptr[i] = type_conversion_table<T>::from_f32(MAX(MIN(v, max), min));
        }
    }
}

void ggml_compute_forward_clamp(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_clamp_f32(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_clamp_half<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_clamp_half<ggml_bf16_t>(params, dst);
            } break;
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_FRACTAL_64:
        case GGML_TYPE_VQ3_64:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_KS:
        case GGML_TYPE_IQ2_KL:
        case GGML_TYPE_IQ2_K:
        case GGML_TYPE_IQ2_KS:
        case GGML_TYPE_IQ6_K:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_I8:
        case GGML_TYPE_I16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
        case GGML_TYPE_F64:
        case GGML_TYPE_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rope

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / MAX(0.001f, high - low);
    return 1 - MIN(1, MAX(0, y));
}

// YaRN algorithm based on LlamaYaRNScaledRotaryEmbedding.py from https://github.com/jquesnelle/yarn
// MIT licensed. Copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
static void rope_yarn(
    float theta_extrap, float freq_scale, float corr_dims[2], int64_t i0, float ext_factor, float mscale,
    float * cos_theta, float * sin_theta) {
    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    *cos_theta = cosf(theta) * mscale;
    *sin_theta = sinf(theta) * mscale;
}

static void ggml_rope_cache_init(
     float theta_base, float freq_scale, const float * freq_factors, float corr_dims[2], int64_t ne0, float ext_factor, float mscale,
     float * cache, float sin_sign, float theta_scale) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    float theta = theta_base;
    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;
        rope_yarn(
            theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]
        );
        cache[i0 + 1] *= sin_sign;

        theta *= theta_scale;
    }
}

static void ggml_mrope_cache_init(
     float theta_base_t, float theta_base_h, float theta_base_w, float theta_base_e, int sections[4], bool is_imrope, bool indep_sects,
     float freq_scale, const float * freq_factors, float corr_dims[2], int64_t ne0, float ext_factor, float mscale,
     float * cache, float sin_sign, float theta_scale, int64_t n_cache) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    float theta_t = theta_base_t;
    float theta_h = theta_base_h;
    float theta_w = theta_base_w;
    float theta_e = theta_base_e;  // extra position id for vision encoder
    int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    int sec_w = sections[1] + sections[0];
    int sec_e = sections[2] + sec_w;
    GGML_ASSERT(sect_dims <= ne0);

    // modchip: only the first n_cache entries are built (see ggml_compute_forward_rope_flt)
    for (int64_t i0 = 0; i0 < n_cache; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;

        int sector = (i0 / 2) % sect_dims;
        if (indep_sects) {
            // compute theta independently for each dim sections
            // (i.e. reset corresponding theta when `i0` go from one section to another)
            if (sector == 0) {
                theta_t = theta_base_t;
            }
            else if (sector == sections[0]) {
                theta_h = theta_base_h;;
            }
            else if (sector == sec_w) {
                theta_w = theta_base_w;
            }
            else if (sector == sec_e) {
                theta_e = theta_base_e;
            }
        }

        float theta = theta_t;
        if (is_imrope) { // qwen3vl apply interleaved mrope
            if (sector % 3 == 1 && sector < 3 * sections[1]) {
                theta = theta_h;
            } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
                theta = theta_w;
            } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
                theta = theta_t;
            } else {
                theta = theta_e;
            }
        } else {
            if (sector >= sections[0] && sector < sec_w) {
                theta = theta_h;
            }
            else if (sector >= sec_w && sector < sec_w + sections[2]) {
                theta = theta_w;
            }
            else if (sector >= sec_w + sections[2]) {
                theta = theta_e;
            }
        }

        rope_yarn(
            theta/ff, freq_scale, corr_dims, i0, ext_factor, mscale, &cache[i0 + 0], &cache[i0 + 1]
        );
        cache[i0 + 1] *= sin_sign;

        theta_t *= theta_scale;
        theta_w *= theta_scale;
        theta_h *= theta_scale;
        theta_e *= theta_scale;
    }
}


template<typename T>
static void rotate_pairs(const int64_t n, const int64_t n_offset, const float * cache, const T * src_data, T * dst_data, const int scale = 2) {
  for (int64_t i0 = 0; i0 < n; i0 += 2) {
    const int64_t ic = i0/scale; // hack for GGML_ROPE_TYPE_NORMAL, where we need ic = i0; for all other cases, ic = i0/2

    const float cos_theta = cache[i0 + 0];
    const float sin_theta = cache[i0 + 1];

    const T * const src = src_data + ic;
    T * dst             = dst_data + ic;

    const float x0 = type_conversion_table<T>::to_f32(src[0]);
    const float x1 = type_conversion_table<T>::to_f32(src[n_offset]);

    dst[0]        = type_conversion_table<T>::from_f32(x0*cos_theta - x1*sin_theta);
    dst[n_offset] = type_conversion_table<T>::from_f32(x0*sin_theta + x1*cos_theta);
  }
}

template<typename T> //float, ggml_fp16_t or ggml_bf16_t
static void ggml_compute_forward_rope_flt(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const bool forward) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    int sections[4];

    //const int n_past     = ((int32_t *) dst->op_params)[0];
    const int n_dims     = ((int32_t *) dst->op_params)[1];
    const int mode       = ((int32_t *) dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *) dst->op_params)[4];
    const bool truncate = ggml_rope_get_truncate(dst);

    memcpy(&freq_base,   (int32_t *) dst->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (int32_t *) dst->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (int32_t *) dst->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (int32_t *) dst->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (int32_t *) dst->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (int32_t *) dst->op_params + 10, sizeof(float));
    memcpy(&sections,    (int32_t *) dst->op_params + 11, sizeof(int)*4);

    const int n_offs = ((int32_t *) dst->op_params)[15];

    GGML_TENSOR_UNARY_OP_LOCALS

    //printf("ne0: %d, ne1: %d, ne2: %d, ne3: %d\n", ne0, ne1, ne2, ne3);
    //printf("n_past = %d, ne2 = %d\n", n_past, ne2);

    GGML_ASSERT(nb0 == nb00);
    GGML_ASSERT(nb0 == sizeof(T));

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(dst);

    GGML_ASSERT(n_dims <= ne0);
    GGML_ASSERT(n_dims % 2 == 0);

    GGML_ASSERT(n_offs >= 0);
    GGML_ASSERT(n_offs % 2 == 0);
    GGML_ASSERT(n_offs + n_dims <= ne0);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // row index used to determine which thread to use
    int ir = 0;

    const float theta_scale = powf(freq_base, -2.0f/n_dims);

    float corr_dims[2];
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims);

    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE; // qwen3vl apply interleaved mrope
    const bool mrope_used = mode & GGML_ROPE_TYPE_MROPE;  // ggml_rope_multi, note: also true for vision (24 & 8 == true) and for imrope
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (mrope_used) {
        GGML_ASSERT(sections[0] > 0 || sections[1] > 0 || sections[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne0/2);
        GGML_ASSERT(n_offs == 0);
    }

    const float * freq_factors = NULL;
    if (src2 != NULL) {
        GGML_ASSERT(src2->type == GGML_TYPE_F32);
        GGML_ASSERT(src2->ne[0] >= n_dims / 2);
        freq_factors = (const float *) src2->data;
    }

    // backward process uses inverse rotation by cos and sin.
    // cos and sin build a rotation matrix, where the inverse is the transpose.
    // this essentially just switches the sign of sin.
    const float sin_sign = forward ? 1.0f : -1.0f;

    const int32_t * pos = (const int32_t *) src1->data;

    // modchip: rotate_pairs reads only cache[0, n_dims) (cache[0, ne0) for vision), so the cache is built up to there and
    // not over the whole row: with partial rotary (e.g. 64 of 256 dims) that is a quarter of the sinf/cosf per position.
    // The entries that are built are computed exactly as before. MODCHIP_ROPE_CACHE_NDIMS=0 builds the whole row again.
    static const bool rope_cache_ndims = [] {
        const char * e = getenv("MODCHIP_ROPE_CACHE_NDIMS");
        return !(e && atoi(e) == 0);
    }();
    const int64_t n_cache = (is_vision || !rope_cache_ndims) ? ne0 : n_dims;

    int64_t last_i2 = -1;

    for (int64_t i3 = 0; i3 < ne3; i3++) { // batch
        for (int64_t i2 = 0; i2 < ne2; i2++) { // seq-len
            for (int64_t i1 = 0; i1 < ne1; i1++) { // attn-heads
                if (ir++ < ir0) continue; // skip rows mapped to other threads
                if (ir   > ir1) break;

                float * cache = (float *) params->wdata + (ne0 + CACHE_LINE_SIZE_F32)*ith;
                if (last_i2 != i2) {
                    if (!mrope_used) {
                        const int64_t p = pos[i2];
                        ggml_rope_cache_init(p, freq_scale, freq_factors, corr_dims, n_cache, ext_factor, attn_factor, cache, sin_sign, theta_scale);
                    }
                    else {
                        const int64_t p_t = pos[i2];
                        const int64_t p_h = pos[i2 + ne2];
                        const int64_t p_w = pos[i2 + ne2 * 2];
                        const int64_t p_e = pos[i2 + ne2 * 3];
                        ggml_mrope_cache_init(
                            p_t, p_h, p_w, p_e, sections, is_imrope, is_vision,
                            freq_scale, freq_factors, corr_dims, ne0, ext_factor, attn_factor, cache, sin_sign, theta_scale, n_cache);
                    }

                    last_i2 = i2;
                }

                T * src = (T *)((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01);
                T * dst_data  = (T *)((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1);

                switch (mode) {
                    case GGML_ROPE_TYPE_NORMAL:
                        rotate_pairs<T>(n_dims, 1, cache, src + n_offs, dst_data + n_offs, 1);
                        break;
                    case GGML_ROPE_TYPE_NEOX:
                    case GGML_ROPE_TYPE_MROPE:
                    case GGML_ROPE_TYPE_IMROPE:
                        rotate_pairs<T>(n_dims, n_dims/2, cache, src + n_offs, dst_data + n_offs);
                        break;
                    case GGML_ROPE_TYPE_VISION:
                        rotate_pairs<T>(ne0, n_dims, cache, src, dst_data);
                        break;
                    default:
                        GGML_ABORT("rope type not supported");
                }

                if (!is_vision) {
                    // fill the remain channels with data from src tensor
                    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
                        if (i0 == n_offs) {
                            i0 += n_dims - 2; // skip the rotated channels
                            continue;
                        }
                        const T * const src = (T *)((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
                        T * dst_data  = (T *)((char *)  dst->data + i3*nb3  + i2*nb2  + i1*nb1  + i0*nb0);

                        dst_data[0] = src[0];
                        dst_data[1] = src[1];
                    }
                }
            } //attn-heads
        }
    }
}

void ggml_compute_forward_rope(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_rope_flt<ggml_fp16_t>(params, dst, true);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rope_flt<ggml_bf16_t>(params, dst, true);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rope_flt<float>(params, dst, true);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rope_back

void ggml_compute_forward_rope_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_rope_flt<ggml_fp16_t>(params, dst, false);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_rope_flt<ggml_bf16_t>(params, dst, false);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rope_flt<float>(params, dst, false);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_conv_transpose_1d

static void ggml_compute_forward_conv_transpose_1d_f16_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(nb00 == sizeof(ggml_fp16_t));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // permute source data (src1) from (L x Cin) to (Cin x L)
        {
            float * const wdata = (float *) params->wdata + 0;
            float * dst_data = wdata;

            for (int64_t i11 = 0; i11 < ne11; i11++) {
                const float * const src = (float *)((char *) src1->data + i11*nb11);
                for (int64_t i10 = 0; i10 < ne10; i10++) {
                    dst_data[i10*ne11 + i11] = src[i10];
                }
            }
        }

        // permute kernel data (src0) from (K x Cout x Cin) to (Cin x K x Cout)
        {
            ggml_fp16_t * const wdata = (ggml_fp16_t *)((char *) params->wdata + ne10*ne11*sizeof(float));

            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const ggml_fp16_t * const src = (ggml_fp16_t *)((char *) src0->data + i02*nb02 + i01*nb01);
                    ggml_fp16_t * dst_data = wdata + i01*ne00*ne02;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        dst_data[i00*ne02 + i02] = src[i00];
                    }
                }
            }
        }

        // need to zero dst since we are accumulating into it
        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];

    // total rows in dst
    const int nr = ne1;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * const wdata_src = (float *) params->wdata + 0;
    ggml_fp16_t * const wdata_kernel = (ggml_fp16_t *)((char *) params->wdata + ne10*ne11*sizeof(float));

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * dst_data = (float *)((char *) dst->data + i1*nb1);
        ggml_fp16_t * wdata_kernel_row = wdata_kernel + i1*ne02*ne00;
        for (int i10 = 0; i10 < ne10; i10++) {
            const int i1n = i10*ne11;
            for (int i00 = 0; i00 < ne00; i00++) {
                float v = 0;
                ggml_vec_dot_f16_f32(ne02, &v, 0,
                        wdata_kernel_row + i00*ne02, 0,
                        wdata_src + i1n, 0, 1);
                dst_data[i10*s0 + i00] += v;
            }
        }
    }
}

static void ggml_compute_forward_conv_transpose_1d_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nk = ne00*ne01*ne02;

    GGML_ASSERT(nb00 == sizeof(float));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // prepare kernel data (src0) from (K x Cout x Cin) to (Cin x K x Cout)
        {
            float * const wdata = (float *) params->wdata + 0;

            for (int64_t i02 = 0; i02 < ne02; i02++) {
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    const float * const src = (float *)((char *) src0->data + i02*nb02 + i01*nb01);
                    float * dst_data = wdata + i01*ne00*ne02;
                    for (int64_t i00 = 0; i00 < ne00; i00++) {
                        dst_data[i00*ne02 + i02] = src[i00];
                    }
                }
            }
        }

        // prepare source data (src1)
        {
            float * const wdata = (float *) params->wdata + nk;
            float * dst_data = wdata;

            for (int64_t i11 = 0; i11 < ne11; i11++) {
                const float * const src = (float *)((char *) src1->data + i11*nb11);
                for (int64_t i10 = 0; i10 < ne10; i10++) {
                    dst_data[i10*ne11 + i11] = src[i10];
                }
            }
        }

        // need to zero dst since we are accumulating into it
        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t s0 = ((const int32_t*)(dst->op_params))[0];

    // total rows in dst
    const int nr = ne1;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    float * const wdata     = (float *) params->wdata + 0;
    float * const wdata_src = wdata + nk;

    for (int i1 = ir0; i1 < ir1; i1++) {
        float * dst_data = (float *)((char *) dst->data + i1*nb1);
        float * wdata_kernel = wdata + i1*ne02*ne00;
        for (int i10 = 0; i10 < ne10; i10++) {
            const int i1n = i10*ne11;
            for (int i00 = 0; i00 < ne00; i00++) {
                float v = 0;
                ggml_vec_dot_f32(ne02, &v, 0,
                        wdata_src + i1n, 0,
                        wdata_kernel + i00*ne02, 0, 1);
                dst_data[i10*s0 + i00] += v;
            }
        }
    }
}

void ggml_compute_forward_conv_transpose_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_conv_transpose_1d_f16_f32(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_conv_transpose_1d_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_im2col_impl
// src0: kernel [OC, IC, KH, KW]
// src1: image [N, IC, IH, IW], elements read as TSRC
// dst:  result [N, OH, OW, IC*KH*KW], elements written as TDST
template <typename TSRC, typename TDST>
static void ggml_compute_forward_im2col_impl(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne13 : ne12;
    const int64_t IC = is_2D ? ne12 : ne11;
    const int64_t IH = is_2D ? ne11 : 1;
    const int64_t IW = ne10;

    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    const int64_t OH = is_2D ? ne2 : 1;
    const int64_t OW = ne1;

    int ofs0 = is_2D ? nb13 : nb12;
    int ofs1 = is_2D ? nb12 : nb11;

    GGML_ASSERT(nb10 == sizeof(TSRC));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]

    // modchip: with fewer input channels than threads (a depthwise 1D conv laid out as one channel per batch row, like
    // the qwen4exp PLE conv: IC 1, N 8192) the channel split below leaves all but IC threads idle; split the output
    // rows instead. Same copies, so the result is identical. MODCHIP_IM2COL_ROWS=0 restores the channel split.
    static const bool split_rows_en = [] {
        const char * e = getenv("MODCHIP_IM2COL_ROWS");
        return !(e && atoi(e) == 0);
    }();
    if (IC < nth && split_rows_en) {
        // the elements are read as TSRC and written as TDST, converted like the channel split below
        TDST * const wdata = (TDST *) dst->data;
        const int64_t n_rows = N*OH*OW;
        const int64_t r0 = (n_rows*ith)/nth;
        const int64_t r1 = (n_rows*(ith + 1))/nth;

        for (int64_t r = r0; r < r1; r++) {
            const int64_t in  = r/(OH*OW);
            const int64_t ioh = (r/OW) % OH;
            const int64_t iow = r % OW;

            TDST * dst_data = wdata + r*(IC*KH*KW); // [IC, KH, KW]
            for (int64_t iic = 0; iic < IC; iic++) {
                const TSRC * const src_data = (const TSRC *)((char *) src1->data + in*ofs0 + iic*ofs1); // [IH, IW]

                for (int64_t ikh = 0; ikh < KH; ikh++) {
                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                        const int64_t iih = ioh*s1 + ikh*d1 - p1;

                        if (iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                            dst_data[iic*(KH*KW) + ikh*KW + ikw] = TDST();
                        } else if constexpr (std::is_same_v<TSRC, TDST>) {
                            dst_data[iic*(KH*KW) + ikh*KW + ikw] = src_data[iih*IW + iiw];
                        } else if constexpr (std::is_same_v<TSRC, float> && std::is_same_v<TDST, ggml_fp16_t>) {
                            dst_data[iic*(KH*KW) + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(src_data[iih*IW + iiw]);
                        } else if constexpr (std::is_same_v<TSRC, float> && std::is_same_v<TDST, ggml_bf16_t>) {
                            dst_data[iic*(KH*KW) + ikh*KW + ikw] = GGML_FP32_TO_BF16(src_data[iih*IW + iiw]);
                        } else {
                            dst_data[iic*(KH*KW) + ikh*KW + ikw] = type_conversion_table<TDST>::from_f32(
                                type_conversion_table<TSRC>::to_f32(src_data[iih*IW + iiw]));
                        }
                    }
                }
            }
        }
        return;
    }

    {
        TDST * const wdata = (TDST *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t ioh = 0; ioh < OH; ioh++) { // 1
                for (int64_t iow = 0; iow < OW; iow++) {
                    for (int64_t iic = ith; iic < IC; iic += nth) {

                        // micro kernel
                        TDST * dst_data = wdata + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                        const TSRC * const src_data = (const TSRC *)((char *) src1->data + in*ofs0 + iic*ofs1); // [IH, IW]

                        for (int64_t ikh = 0; ikh < KH; ikh++) {  // 1
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                const int64_t iih = ioh*s1 + ikh*d1 - p1;

                                if (iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                    dst_data[iic*(KH*KW) + ikh*KW + ikw] = TDST();
                                } else {
                                    if constexpr (std::is_same_v<TSRC, TDST>) {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = src_data[iih*IW + iiw];
                                    } else if constexpr (std::is_same_v<TSRC, float> && std::is_same_v<TDST, ggml_fp16_t>) {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(src_data[iih*IW + iiw]);
                                    } else if constexpr (std::is_same_v<TSRC, float> && std::is_same_v<TDST, ggml_bf16_t>) {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = GGML_FP32_TO_BF16(src_data[iih*IW + iiw]);
                                    } else {
                                        dst_data[iic*(KH*KW) + ikh*KW + ikw] = type_conversion_table<TDST>::from_f32(
                                            type_conversion_table<TSRC>::to_f32(src_data[iih*IW + iiw]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_im2col(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    const enum ggml_type src1_type = dst->src[1]->type;

    switch (dst->type) {
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(src1_type == GGML_TYPE_F32);
                ggml_compute_forward_im2col_impl<float, float>(params, dst);
            } break;
        case GGML_TYPE_F16:
            {
                if (src1_type == GGML_TYPE_F16) {
                    ggml_compute_forward_im2col_impl<ggml_fp16_t, ggml_fp16_t>(params, dst);
                } else {
                    GGML_ASSERT(src1_type == GGML_TYPE_F32);
                    ggml_compute_forward_im2col_impl<float, ggml_fp16_t>(params, dst);
                }
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(src1_type == GGML_TYPE_F32);
                ggml_compute_forward_im2col_impl<float, ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_im2col_back_f32

void ggml_compute_forward_im2col_back_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0]; // gradients of forward pass output
    const ggml_tensor * src1 = dst->src[1]; // convolution kernel

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[3];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[4];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[5];
    const bool is_2D = ((const int32_t *)(dst->op_params))[6] == 1;

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = is_2D ? ne3 : ne2;
    const int64_t IC = is_2D ? ne2 : ne1;
    const int64_t IH = is_2D ? ne1 : 1;
    const int64_t IW = ne0;

    const int64_t KH = is_2D ? ne11 : 1;
    const int64_t KW = ne10;

    const int64_t OH = is_2D ? ne02 : 1;
    const int64_t OW = ne01;

    int ofs0 = is_2D ? nb3 : nb2;
    int ofs1 = is_2D ? nb2 : nb1;

    GGML_ASSERT(nb0  == sizeof(float));

    // im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iic = ith; iic < IC; iic += nth) {
                for (int64_t iih = 0; iih < IH; iih++) {
                    for (int64_t iiw = 0; iiw < IW; iiw++) {

                        // micro kernel
                        float grad = 0.0f;
                        for (int64_t ikh = 0; ikh < KH; ikh++) {
                            for (int64_t ikw = 0; ikw < KW; ikw++) {
                                // For s0 > 1 some values were skipped over in the forward pass.
                                // These values have tmpw % s0 != 0 and need to be skipped in the backwards pass as well.
                                const int64_t tmpw = (iiw + p0 - ikw*d0);
                                if (tmpw % s0 != 0) {
                                    continue;
                                }
                                const int64_t iow = tmpw / s0;

                                // Equivalent logic as above except for s1.
                                int64_t ioh;
                                if (is_2D) {
                                    const int64_t tmph = iih + p1 - ikh*d1;

                                    if (tmph % s1 != 0) {
                                        continue;
                                    }

                                    ioh = tmph / s1;
                                } else {
                                    ioh = 0;
                                }

                                if (iow < 0 || iow >= OW || ioh < 0 || ioh >= OH) {
                                    continue;
                                }

                                const float * const grad_in = (const float *) src0->data
                                    + (in*OH*OW + ioh*OW + iow)*(IC*KH*KW); // [IC, KH, KW]
                                grad += grad_in[iic*(KH*KW) + ikh*KW + ikw];
                            }
                        }
                        float * dst_data = (float *)((char *) wdata + (in*ofs0 + iic*ofs1)); // [IH, IW]
                        dst_data[iih*IW + iiw] = grad;
                    }
                }
            }
        }
    }
}


// ggml_compute_forward_im2col_3d_f16
// src0: kernel [OC*IC, KD, KH, KW]
// src1: image [N*IC, ID, IH, IW]
// dst:  result [N*OD, OH, OW, IC * KD * KH * KW]
static void ggml_compute_forward_im2col_3d_f16(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F16);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];


    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t OC = ne03 / IC;
    GGML_UNUSED(OC);
    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;
    const int64_t OH_OW = OH*OW;
    const int64_t KD_KH_KW = KD*KH*KW;
    const int64_t KH_KW = KH*KW;
    const int64_t IC_KD_KH_KW = IC*KD*KH*KW;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
    {
        ggml_fp16_t * const wdata = (ggml_fp16_t *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iod = 0; iod < OD; iod++) {
                for (int64_t ioh = 0; ioh < OH; ioh++) {
                    for (int64_t iow = 0; iow < OW; iow++) {
                        for (int64_t iic = ith; iic < IC; iic += nth) {

                            // micro kernel
                            ggml_fp16_t * dst_data = wdata + (in*OD*OH_OW + iod*OH_OW + ioh*OW + iow)*IC_KD_KH_KW; // [IC, KD, KH, KW]
                            const float * const src_data = (const float *) ((const char *)src1->data + (in*IC + iic)*nb13); // [ID, IH, IW]

                            for (int64_t ikd = 0; ikd < KD; ikd++) {
                                for (int64_t ikh = 0; ikh < KH; ikh++) {
                                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                        const int64_t iih = ioh*s1 + ikh*d1 - p1;
                                        const int64_t iid = iod*s2 + ikd*d2 - p2;

                                        if (iid < 0 || iid >= ID || iih < 0 || iih >= IH || iiw < 0 || iiw >= IW) {
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = 0;
                                        } else {
                                            const float * const s = (const float *) ((const char *)src_data + iid*nb12 + iih*nb11 + iiw*nb10); // [ID, IH, IW]
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = GGML_CPU_FP32_TO_FP16(*s);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ggml_compute_forward_im2col_3d_f32
// src0: kernel [OC*IC, KD, KH, KW]
// src1: image [N*IC, ID, IH, IW]
// dst:  result [N*OD, OH, OW, IC * KD * KH * KW]
static void ggml_compute_forward_im2col_3d_f32(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS;

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t s1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t s2 = ((const int32_t *)(dst->op_params))[2];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[3];
    const int32_t p1 = ((const int32_t *)(dst->op_params))[4];
    const int32_t p2 = ((const int32_t *)(dst->op_params))[5];
    const int32_t d0 = ((const int32_t *)(dst->op_params))[6];
    const int32_t d1 = ((const int32_t *)(dst->op_params))[7];
    const int32_t d2 = ((const int32_t *)(dst->op_params))[8];
    const int32_t IC = ((const int32_t *)(dst->op_params))[9];


    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t N  = ne13 / IC;
    const int64_t ID = ne12;
    const int64_t IH = ne11;
    const int64_t IW = ne10;

    const int64_t OC = ne03 / IC;
    GGML_UNUSED(OC);
    const int64_t KD = ne02;
    const int64_t KH = ne01;
    const int64_t KW = ne00;

    const int64_t OD = ne3 / N;
    const int64_t OH = ne2;
    const int64_t OW = ne1;

    const int64_t OH_OW = OH*OW;
    const int64_t KD_KH_KW = KD*KH*KW;
    const int64_t KH_KW = KH*KW;
    const int64_t IC_KD_KH_KW = IC*KD*KH*KW;

    GGML_ASSERT(nb10 == sizeof(float));

    // im2col: [N*IC, ID, IH, IW] => [N*OD, OH, OW, IC * KD * KH * KW]
    {
        float * const wdata = (float *) dst->data;

        for (int64_t in = 0; in < N; in++) {
            for (int64_t iod = 0; iod < OD; iod++) {
                for (int64_t ioh = 0; ioh < OH; ioh++) {
                    for (int64_t iow = 0; iow < OW; iow++) {
                        for (int64_t iic = ith; iic < IC; iic += nth) {

                            // micro kernel
                            float * dst_data = wdata + (in*OD*OH_OW + iod*OH_OW + ioh*OW + iow)*IC_KD_KH_KW; // [IC, KD, KH, KW]
                            const float * const src_data = (const float *) ((const char *)src1->data + (in*IC + iic)*nb13); // [ID, IH, IW]

                            for (int64_t ikd = 0; ikd < KD; ikd++) {
                                for (int64_t ikh = 0; ikh < KH; ikh++) {
                                    for (int64_t ikw = 0; ikw < KW; ikw++) {
                                        const int64_t iiw = iow*s0 + ikw*d0 - p0;
                                        const int64_t iih = ioh*s1 + ikh*d1 - p1;
                                        const int64_t iid = iod*s2 + ikd*d2 - p2;

                                        if (iid < 0 || iid >= ID || iih < 0 || iih >= IH || iiw < 0 || iiw >= IW || iid < 0 || iid >= ID) {
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = 0;
                                        } else {
                                            const float * const s = (const float *) ((const char *)src_data + iid*nb12 + iih*nb11 + iiw*nb10); // [ID, IH, IW]
                                            dst_data[iic*KD_KH_KW + ikd * KH_KW + ikh*KW + ikw] = *s;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}


void ggml_compute_forward_im2col_3d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_im2col_3d_f16(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_im2col_3d_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_call_mul_mat(ggml_type src0_type, ggml_type src1_type, const ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                              void * a, void * b, float * c) {
    const ggml_type_traits * traits0 = ggml_get_type_traits(src0_type);
    const ggml_type_traits * traits1 = ggml_get_type_traits(src1_type);
    struct ggml_tensor src1 = {};
    src1.type  = src1_type;
    src1.ne[0] = k;
    src1.ne[1] = m;
    src1.ne[2] = 1;
    src1.ne[3] = 1;
    src1.nb[0] = traits1->type_size;
    src1.nb[1] = k * traits1->type_size;
    src1.nb[2] = src1.nb[1];
    src1.nb[3] = src1.nb[2];
    src1.data  = a;

    struct ggml_tensor src0 = {};
    src0.type  = src0_type;
    src0.ne[0] = k;
    src0.ne[1] = n;
    src0.ne[2] = 1;
    src0.ne[3] = 1;
    src0.nb[0] = traits0->type_size;
    src0.nb[1] = k * traits0->type_size;
    src0.nb[2] = src0.nb[1];
    src0.nb[3] = src0.nb[2];
    src0.data  = b;

    struct ggml_tensor dst = {};
    dst.ne[0] = n;
    dst.ne[1] = m;
    dst.ne[2] = 1;
    dst.ne[3] = 1;
    dst.nb[0] = sizeof(float);
    dst.nb[1] = n * sizeof(float);
    dst.nb[2] = dst.nb[1];
    dst.nb[3] = dst.nb[2];
    dst.data  = c;
    dst.src[0] = &src0;
    dst.src[1] = &src1;

    ggml_compute_forward_mul_mat(params, &dst);
}

static inline int64_t ggml_wrap_around(int64_t coord, int64_t size) {
    return ((coord % size) + size) % size;
}

// ggml_compute_forward_col2im_1d
//
// Scatter-add columns [K*OC, T_in] -> signal [T_out, OC]
// where T_out = (T_in - 1)*s + K - 2*p.  Gather approach: each output reads ceil(K/s) inputs.
// Parallelized over the time axis so the split stays balanced whatever OC is.
// Supports F32, F16, BF16 input/output (same type), F32 accumulator.

template <typename elem_t>
static void ggml_compute_forward_col2im_1d_impl(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];  // [K*OC, T_in]

    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t s0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t OC = ((const int32_t *)(dst->op_params))[1];
    const int32_t p0 = ((const int32_t *)(dst->op_params))[2];

    const int64_t K_OC = src->ne[0];
    const int64_t T_in = src->ne[1];
    const int64_t K    = K_OC / OC;
    const int64_t T_out = dst->ne[0];

    const elem_t * col_data = (const elem_t *) src->data;
    elem_t       * dst_data = (elem_t *) dst->data;

    const int ith = params->ith;
    const int nth = params->nth;

    // Parallelize over the time axis: the split stays balanced whatever OC is,
    // down to OC = 1 for mono audio, and threads read disjoint column bands
    const int64_t dr = (T_out + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = it0 + dr < T_out ? it0 + dr : T_out;

    for (int64_t oc = 0; oc < OC; oc++) {
        for (int64_t t_out = it0; t_out < it1; t_out++) {
            const int64_t t_abs = t_out + p0;  // absolute position in uncropped signal
            // Gather: find all (t_in, k) where t_in * s + k == t_abs, 0 <= k < K
            int64_t t_in_min = (t_abs - K + 1 + s0 - 1) / s0;  // ceil((t_abs-K+1)/s)
            if (t_in_min < 0) t_in_min = 0;
            int64_t t_in_max = t_abs / s0;
            if (t_in_max >= T_in) t_in_max = T_in - 1;

            float sum = 0.0f;
            for (int64_t t_in = t_in_min; t_in <= t_in_max; t_in++) {
                int64_t k = t_abs - t_in * s0;
                if (k >= 0 && k < K) {
                    // col layout: [K*OC, T_in], element (oc*K+k, t_in)
                    sum += type_conversion_table<elem_t>::to_f32(col_data[(oc * K + k) + t_in * K_OC]);
                }
            }
            // dst layout: [T_out, OC], element (t_out, oc)
            dst_data[t_out + oc * T_out] = type_conversion_table<elem_t>::from_f32(sum);
        }
    }
}

void ggml_compute_forward_col2im_1d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:  ggml_compute_forward_col2im_1d_impl<float>      (params, dst); break;
        case GGML_TYPE_F16:  ggml_compute_forward_col2im_1d_impl<ggml_fp16_t>(params, dst); break;
        case GGML_TYPE_BF16: ggml_compute_forward_col2im_1d_impl<ggml_bf16_t>(params, dst); break;
        default: GGML_ABORT("col2im_1d: unsupported type %d", dst->src[0]->type);
    }
}

// ggml_compute_forward_conv_2d


static void ggml_compute_forward_conv_2d_impl(const ggml_compute_params * params,
                                              const ggml_tensor *         kernel,  // [KW, KH, IC, OC]
                                              const ggml_tensor *         src,     // [W, H, C, N]
                                              ggml_tensor *               dst,     // [OW, OH, OC, N]
                                              ggml_type                   kernel_type) {

    GGML_ASSERT(ggml_is_contiguous(kernel));
    GGML_ASSERT(kernel_type == GGML_TYPE_F16 || kernel_type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == kernel_type);

    const int32_t stride_x   = dst->op_params[0];
    const int32_t stride_y   = dst->op_params[1];
    const int32_t pad_x      = dst->op_params[2];
    const int32_t pad_y      = dst->op_params[3];
    const int32_t dilation_x = dst->op_params[4];
    const int32_t dilation_y = dst->op_params[5];

    const int64_t c_in  = src->ne[2];
    const int64_t c_out = kernel->ne[3];
    GGML_ASSERT(c_in == kernel->ne[2]);

    const int64_t src_w = src->ne[0];
    const int64_t src_h = src->ne[1];
    const int64_t knl_w = kernel->ne[0];
    const int64_t knl_h = kernel->ne[1];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];

    const float * src_data = (float *) src->data;
    void  * knl_data       = kernel->data;
    float * dst_data       = (float *) dst->data;

    const int64_t knl_n           = knl_w * knl_h * c_in;
    const int64_t patch_total     = dst->ne[3] * dst_w * dst_h;

    const int64_t space_per_patch   = knl_n * sizeof(float) + c_out * sizeof(float);
    const int64_t batch_size        = params->wsize / space_per_patch;
    const int64_t patches_per_batch = batch_size > 8 ? (batch_size / 8) * 8 : batch_size;
    const int64_t batch_n           = (patch_total + patches_per_batch - 1) / patches_per_batch;

    GGML_ASSERT(patches_per_batch > 0 && batch_size >= 1);

    void * tmp = params->wdata;

    for (int64_t batch_i = 0; batch_i < batch_n; ++batch_i) {

        const int64_t patch_start_batch = batch_i * patches_per_batch;
        const int64_t patch_end_batch   = std::min(patch_start_batch + patches_per_batch,
                                              patch_total);
        const int64_t patch_n           = patch_end_batch - patch_start_batch;

        const int64_t patch_per_thread  = (patch_n + params->nth - 1) / params->nth;
        const int64_t patch_start       = patch_start_batch + params->ith * patch_per_thread;
        const int64_t patch_end         = std::min(patch_start + patch_per_thread, patch_end_batch);

        //im2col for a patch
        for (int64_t p = patch_start; p < patch_end; ++p) {
            const int64_t  batch_n     =  p / (dst_w * dst_h);
            const int64_t  src_x       = (p / dst_w) % dst_h;
            const int64_t  src_y       =  p % dst_w;

            const float * src_base = (const float *)((const char *)src_data + batch_n * src->nb[3]);
            float *       dst_row  = (float *) tmp + (p % patches_per_batch) * knl_n;

            for (int64_t ic = 0; ic < c_in; ++ic) {
                for (int64_t ky = 0; ky < knl_h; ++ky) {
                    for (int64_t kx = 0; kx < knl_w; ++kx) {
                        const int64_t sy = src_x * stride_y + ky * dilation_y - pad_y;
                        const int64_t sx = src_y * stride_x + kx * dilation_x - pad_x;

                        int64_t dst_idx = ic * (knl_h * knl_w) + ky * knl_w + kx;

                        float src_val;
                        if (sy < 0 || sy >= src_h || sx < 0 || sx >= src_w) {
                            src_val = 0.0f;
                        } else {
                            const float * src_ptr = (const float *)((const char *)src_base + sx * src->nb[0] + sy * src->nb[1] + ic * src->nb[2]);
                            src_val               = *src_ptr;
                        }

                        dst_row[dst_idx] = src_val;
                    }
                }
            }
        }   // patches handled by this thread

        ggml_barrier(params->threadpool);

        float * gemm_output = (float *) ((char *) tmp + patches_per_batch * knl_n * sizeof(float));

        GGML_ASSERT(gemm_output + patch_n * c_out <= (float*)tmp + params->wsize);

        // GEMM: patches[patch_n, knl_n] × kernel[knl_n, c_out] = output[patch_n, c_out]
        ggml_call_mul_mat(kernel_type, GGML_TYPE_F32, params, patch_n, c_out, knl_n, tmp, knl_data, gemm_output);

        ggml_barrier(params->threadpool);


        //permute back [OC, N, OH, OW] to [N, OC, OH, OW]
        const int64_t permute_per_thread = (patch_n + params->nth - 1) / params->nth;
        const int64_t permute_start = params->ith * permute_per_thread;
        const int64_t permute_end = std::min(permute_start + permute_per_thread, patch_n);

        for (int64_t i = permute_start; i < permute_end; ++i) {
            const int64_t p       = patch_start_batch + i;
            const int64_t batch_n = p / (dst_w * dst_h);
            const int64_t dst_y   = (p / dst_w) % dst_h;
            const int64_t dst_x   = p % dst_w;

            for (int64_t oc = 0; oc < c_out; ++oc) {
                const float value = gemm_output[i * c_out + oc];
                float * dst_ptr = (float *)((char *)dst_data + dst_x * dst->nb[0] + dst_y * dst->nb[1] + oc * dst->nb[2] + batch_n * dst->nb[3]);
                *dst_ptr = value;
            }
        }
    }
}

void ggml_compute_forward_conv_2d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    ggml_compute_forward_conv_2d_impl(params, src0, src1, dst, src0->type);
}

// ggml_compute_forward_conv_3d

static void ggml_compute_forward_conv_3d_impl(const ggml_compute_params * params,
                                              const ggml_tensor *         kernel,
                                              const ggml_tensor *         src,
                                              ggml_tensor *               dst,
                                              ggml_type                   kernel_type) {

    GGML_ASSERT(ggml_is_contiguous(kernel));
    GGML_ASSERT(kernel_type == GGML_TYPE_F16 || kernel_type == GGML_TYPE_F32);
    GGML_ASSERT(kernel->type == kernel_type);

    const int32_t s0 = dst->op_params[0];
    const int32_t s1 = dst->op_params[1];
    const int32_t s2 = dst->op_params[2];
    const int32_t p0 = dst->op_params[3];
    const int32_t p1 = dst->op_params[4];
    const int32_t p2 = dst->op_params[5];
    const int32_t d0 = dst->op_params[6];
    const int32_t d1 = dst->op_params[7];
    const int32_t d2 = dst->op_params[8];
    const int32_t c  = dst->op_params[9];
    const int32_t n  = dst->op_params[10];
    const int32_t oc = dst->op_params[11];

    const int64_t src_w = src->ne[0];
    const int64_t src_h = src->ne[1];
    const int64_t src_d = src->ne[2];
    const int64_t knl_w = kernel->ne[0];
    const int64_t knl_h = kernel->ne[1];
    const int64_t knl_d = kernel->ne[2];
    const int64_t dst_w = dst->ne[0];
    const int64_t dst_h = dst->ne[1];
    const int64_t dst_d = dst->ne[2];

    const float * src_data = (float *) src->data;
    void  * knl_data       = kernel->data;
    float * dst_data       = (float *) dst->data;

    const int64_t knl_n_per_channel = knl_w * knl_h * knl_d;
    const int64_t knl_n_total       = knl_n_per_channel * c;
    const int64_t patch_total       = n * dst_w * dst_h * dst_d;

    const int64_t space_per_patch   = knl_n_total * sizeof(float) + oc * sizeof(float);
    const int64_t batch_size        = params->wsize / space_per_patch;
    const int64_t patches_per_batch = batch_size > 8 ? (batch_size / 8) * 8 : batch_size;
    const int64_t batch_n           = (patch_total + patches_per_batch - 1) / patches_per_batch;

    GGML_ASSERT(patches_per_batch > 0 && batch_size >= 1);

    void * tmp = params->wdata;

    for (int64_t batch_i = 0; batch_i < batch_n; ++batch_i) {
        const int64_t patch_start_batch = batch_i * patches_per_batch;
        const int64_t patch_end_batch   = std::min(patch_start_batch + patches_per_batch, patch_total);
        const int64_t patch_n_in_batch  = patch_end_batch - patch_start_batch;

        const int64_t patch_per_thread  = (patch_n_in_batch + params->nth - 1) / params->nth;
        const int64_t patch_start       = patch_start_batch + params->ith * patch_per_thread;
        const int64_t patch_end         = std::min(patch_start + patch_per_thread, patch_end_batch);

        for (int64_t p = patch_start; p < patch_end; ++p) {
            const int64_t p_in_batch = p % (dst_w * dst_h * dst_d);
            const int64_t p_in_depth = p_in_batch % (dst_w * dst_h);
            const int64_t batch_idx  = p / (dst_w * dst_h * dst_d);
            const int64_t dst_z      = p_in_batch / (dst_w * dst_h);
            const int64_t dst_y      = p_in_depth / dst_w;
            const int64_t dst_x      = p_in_depth % dst_w;

            float * dst_row = (float *) tmp + (p % patches_per_batch) * knl_n_total;

            for (int64_t ic = 0; ic < c; ++ic) {
                for (int64_t kz = 0; kz < knl_d; ++kz) {
                    for (int64_t ky = 0; ky < knl_h; ++ky) {
                        for (int64_t kx = 0; kx < knl_w; ++kx) {
                            const int64_t sz = dst_z * s2 + kz * d2 - p2;
                            const int64_t sy = dst_y * s1 + ky * d1 - p1;
                            const int64_t sx = dst_x * s0 + kx * d0 - p0;

                            int64_t dst_idx = ic * knl_n_per_channel + kz * (knl_h * knl_w) + ky * knl_w + kx;

                            float src_val;
                            if (sz < 0 || sz >= src_d || sy < 0 || sy >= src_h || sx < 0 || sx >= src_w) {
                                src_val = 0.0f;
                            } else {
                                const int64_t cn_idx = batch_idx * c + ic;
                                const float * src_ptr = (const float *)((const char *)src_data + sx*src->nb[0] + sy*src->nb[1] + sz*src->nb[2] + cn_idx*src->nb[3]);
                                src_val = *src_ptr;
                            }

                            dst_row[dst_idx] = src_val;
                        }
                    }
                }
            }
        }

        ggml_barrier(params->threadpool);

        float * gemm_output = (float *) ((char *) tmp + patches_per_batch * knl_n_total * sizeof(float));
        ggml_call_mul_mat(kernel_type, GGML_TYPE_F32, params, patch_n_in_batch, oc, knl_n_total, tmp, knl_data, gemm_output);

        ggml_barrier(params->threadpool);

        const int64_t permute_per_thread = (patch_n_in_batch + params->nth - 1) / params->nth;
        const int64_t permute_start = params->ith * permute_per_thread;
        const int64_t permute_end = std::min(permute_start + permute_per_thread, patch_n_in_batch);

        for (int64_t i = permute_start; i < permute_end; ++i) {
            const int64_t p = patch_start_batch + i;
            const int64_t p_in_batch = p % (dst_w * dst_h * dst_d);
            const int64_t p_in_depth = p_in_batch % (dst_w * dst_h);
            const int64_t batch_idx  = p / (dst_w * dst_h * dst_d);
            const int64_t dst_z      = p_in_batch / (dst_w * dst_h);
            const int64_t dst_y      = p_in_depth / dst_w;
            const int64_t dst_x      = p_in_depth % dst_w;

            for (int64_t ioc = 0; ioc < oc; ++ioc) {
                const float value = gemm_output[i * oc + ioc];
                const int64_t ocn_idx = batch_idx * oc + ioc;
                float * dst_ptr = (float *)((char *)dst_data + dst_x*dst->nb[0] + dst_y*dst->nb[1] + dst_z*dst->nb[2] + ocn_idx*dst->nb[3]);
                *dst_ptr = value;
            }
        }
    }
}

void ggml_compute_forward_conv_3d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    ggml_compute_forward_conv_3d_impl(params, src0, src1, dst, src0->type);
}

template <typename kernel_t>
static void ggml_compute_forward_conv_transpose_2d_impl(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int nsrc = ne10*ne11*ne12*ne13;

    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == sizeof(float));

    if (ith == 0) {
        memset(params->wdata, 0, params->wsize);

        // permute source data (src1) from (Sw x Sh x Cin) to (Cin x Sw x Sh), for all batches
        {
            float * const wdata = (float *) params->wdata + 0;
            for (int i13 = 0; i13 < ne13; i13++) {
                float * const wdata_b = wdata + i13*ne10*ne11*ne12;
                for (int i12 = 0; i12 < ne12; i12++) {
                    for (int i11 = 0; i11 < ne11; i11++) {
                        const float * const src = (float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11);
                        float * dst_data = wdata_b + i11*ne10*ne12;
                        for (int i10 = 0; i10 < ne10; i10++) {
                            dst_data[i10*ne12 + i12] = src[i10];
                        }
                    }
                }
            }
        }

        // permute kernel data (src0) from (Kw x Kh x Cout x Cin) to (Cin x Kw x Kh x Cout)
        {
            kernel_t * const wdata = (kernel_t *)((char *) params->wdata + nsrc*sizeof(float));

            for (int64_t i03 = 0; i03 < ne03; i03++) {
                for (int64_t i02 = 0; i02 < ne02; i02++) {
                    const kernel_t * const src = (kernel_t *)((char *) src0->data + i03*nb03 + i02*nb02);
                    kernel_t * dst_data = wdata + i02*ne01*ne00*ne03;
                    for (int64_t i01 = 0; i01 < ne01; i01++) {
                        for (int64_t i00 = 0; i00 < ne00; i00++) {
                            dst_data[i01*ne00*ne03 + i00*ne03 + i03] = src[i01 * ne00 + i00];
                        }
                    }
                }
            }
        }

        memset(dst->data, 0, ggml_nbytes(dst));
    }
    ggml_barrier(params->threadpool);

    const int32_t stride = ggml_get_op_params_i32(dst, 0);

    // total patches in dst
    const int np = ne2;

    // patches per thread
    const int dp = (np + nth - 1)/nth;

    // patch range for this thread
    const int ip0 = dp*ith;
    const int ip1 = MIN(ip0 + dp, np);

    float * const wdata_src = (float *) params->wdata + 0;
    kernel_t * const wdata_kernel = (kernel_t *)((char *) params->wdata + nsrc*sizeof(float));

    for (int i2 = ip0; i2 < ip1; i2++) { // Cout
        kernel_t * wdata_kernel_c = wdata_kernel + i2*ne01*ne00*ne03;
        for (int i3 = 0; i3 < ne3; i3++) { // batch
            float * dst_data = (float *)((char *) dst->data + i3*nb3 + i2*nb2);
            float * wdata_src_b = wdata_src + i3*ne10*ne11*ne12;
            for (int i11 = 0; i11 < ne11; i11++) {
                for (int i10 = 0; i10 < ne10; i10++) {
                    const int i1n = i11*ne10*ne12 + i10*ne12;
                    for (int i01 = 0; i01 < ne01; i01++) {
                        for (int i00 = 0; i00 < ne00; i00++) {
                            float v = 0;
                            if constexpr (std::is_same_v<kernel_t, ggml_fp16_t>) {
                                ggml_vec_dot_f16_f32(ne03, &v, 0,
                                        wdata_kernel_c + i01*ne00*ne03 + i00*ne03, 0,
                                        wdata_src_b + i1n, 0, 1);
                            } else {
                                ggml_vec_dot_f32(ne03, &v, 0,
                                        wdata_kernel_c + i01*ne00*ne03 + i00*ne03, 0,
                                        wdata_src_b + i1n, 0, 1);
                            }
                            dst_data[(i11*stride + i01)*ne0 + i10*stride + i00] += v;
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_conv_transpose_2d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_conv_transpose_2d_impl<ggml_fp16_t>(params, dst);
            } break;
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_conv_transpose_2d_impl<float>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_conv_2d_dw

struct ggml_conv_2d_dw_params {
    int64_t channels;
    int64_t batch;
    int64_t src_w;
    int64_t src_h;
    int64_t dst_w;
    int64_t dst_h;
    int64_t knl_w;
    int64_t knl_h;
    int stride_x;
    int stride_y;
    int pad_x;
    int pad_y;
    int dilation_x;
    int dilation_y;
};

static inline float ggml_conv_2d_dw_knl_f32(const char * data, int64_t i, ggml_type type) {
    if (type == GGML_TYPE_F16) {
        return GGML_FP16_TO_FP32(((const ggml_fp16_t *)data)[i]);
    }
    if (type == GGML_TYPE_BF16) {
        return GGML_BF16_TO_FP32(((const ggml_bf16_t *)data)[i]);
    }
    return ((const float *)data)[i];
}

static void ggml_compute_forward_conv_2d_dw_cwhn(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        const ggml_tensor * kernel,
        ggml_tensor * dst,
        const ggml_conv_2d_dw_params & p) {

    const int64_t c = p.channels;
    const char * knl_data = (const char *)kernel->data;
    const ggml_type knl_type = kernel->type;

    const int64_t rows_total = p.dst_h * p.batch;
    const int64_t rows_per_thread = (rows_total + params->nth - 1) / params->nth;
    const int64_t row_start = params->ith * rows_per_thread;
    const int64_t row_end = MIN(row_start + rows_per_thread, rows_total);

#ifdef GGML_SIMD
    int64_t c_pkg_end = 0;
    int64_t pkg_size = GGML_F32_EPR;
    if (knl_type == GGML_TYPE_F32) {
    #if defined(__ARM_FEATURE_SVE)
        pkg_size = svcntw();
    #else
        pkg_size = GGML_F32_EPR;
    #endif
        c_pkg_end = (c / pkg_size) * pkg_size;
    }
#else
    const int64_t c_pkg_end = 0;
#endif

    for (int64_t row = row_start; row < row_end; ++row) {
        const int64_t dst_y = row % p.dst_h;
        const float * src_data = (const float *)src->data + (row / p.dst_h) * p.src_w * p.src_h * c;
        for (int64_t dst_x = 0; dst_x < p.dst_w; ++dst_x) {
            float * dst_data = (float *)dst->data + (row * p.dst_w + dst_x) * c;
            const int64_t src_y_base = dst_y * p.stride_y - p.pad_y;
            const int64_t src_x_base = dst_x * p.stride_x - p.pad_x;

#ifdef GGML_SIMD
            for (int64_t c_i = 0; c_i < c_pkg_end; c_i += pkg_size) {
                GGML_F32_VEC sum = GGML_F32_VEC_ZERO;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = src_y_base + knl_y * p.dilation_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = src_x_base + knl_x * p.dilation_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        const float * kp = (const float *)knl_data + (knl_y * p.knl_w + knl_x) * c + c_i;
                        GGML_F32_VEC k = GGML_F32_VEC_LOAD(kp);
                        GGML_F32_VEC s = GGML_F32_VEC_LOAD(src_data + (src_y * p.src_w + src_x) * c + c_i);
                        sum = GGML_F32_VEC_FMA(sum, k, s);
                    }
                }
                GGML_F32_VEC_STORE(dst_data + c_i, sum);
            }
#endif
            for (int64_t c_i = c_pkg_end; c_i < c; ++c_i) {
                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = src_y_base + knl_y * p.dilation_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = src_x_base + knl_x * p.dilation_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        sum += ggml_conv_2d_dw_knl_f32(knl_data, (knl_y * p.knl_w + knl_x) * c + c_i, knl_type)
                             * src_data[(src_y * p.src_w + src_x) * c + c_i];
                    }
                }
                dst_data[c_i] = sum;
            }
        }
    }
}

static void ggml_compute_forward_conv_2d_dw_whcn(
        const ggml_compute_params * params,
        const ggml_tensor * src,
        const ggml_tensor * kernel,
        ggml_tensor * dst,
        const ggml_conv_2d_dw_params & p) {

    const int64_t n = p.channels * p.batch;
    const int64_t per_thread = (n + params->nth - 1) / params->nth;
    const int64_t start = params->ith * per_thread;
    const int64_t end = MIN(start + per_thread, n);
    const char * knl_base = (const char *)kernel->data;
    const ggml_type knl_type = kernel->type;

    for (int64_t i = start; i < end; ++i) {
        const int64_t knl_offset = (i % p.channels) * p.knl_w * p.knl_h;
        const float * src_data = (const float *)src->data + i * p.src_w * p.src_h;
        float * dst_data = (float *)dst->data + i * p.dst_w * p.dst_h;

        for (int64_t dst_y = 0; dst_y < p.dst_h; ++dst_y) {
            for (int64_t dst_x = 0; dst_x < p.dst_w; ++dst_x) {

                float sum = 0.0f;
                for (int64_t knl_y = 0; knl_y < p.knl_h; ++knl_y) {
                    const int64_t src_y = dst_y * p.stride_y + knl_y * p.dilation_y - p.pad_y;
                    if (src_y < 0 || src_y >= p.src_h) {
                        continue;
                    }
                    for (int64_t knl_x = 0; knl_x < p.knl_w; ++knl_x) {
                        const int64_t src_x = dst_x * p.stride_x + knl_x * p.dilation_x - p.pad_x;
                        if (src_x < 0 || src_x >= p.src_w) {
                            continue;
                        }
                        sum += ggml_conv_2d_dw_knl_f32(knl_base, knl_offset + knl_y * p.knl_w + knl_x, knl_type)
                             * src_data[src_y * p.src_w + src_x];
                    }
                }
                dst_data[dst_y * p.dst_w + dst_x] = sum;
            }
        }
    }
}

void ggml_compute_forward_conv_2d_dw(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * kernel = dst->src[0];
    const ggml_tensor * src = dst->src[1];
    ggml_conv_2d_dw_params p;
    p.channels = src->ne[2];
    p.batch = src->ne[3];
    p.src_w = src->ne[0];
    p.src_h = src->ne[1];
    p.dst_w = dst->ne[0];
    p.dst_h = dst->ne[1];
    p.knl_w = kernel->ne[0];
    p.knl_h = kernel->ne[1];
    p.stride_x = dst->op_params[0];
    p.stride_y = dst->op_params[1];
    p.pad_x = dst->op_params[2];
    p.pad_y = dst->op_params[3];
    p.dilation_x = dst->op_params[4];
    p.dilation_y = dst->op_params[5];

    GGML_ASSERT(kernel->type == GGML_TYPE_F32 || kernel->type == GGML_TYPE_F16 || kernel->type == GGML_TYPE_BF16);
    GGML_ASSERT(kernel->ne[3] == p.channels);
    GGML_ASSERT(dst->ne[3] == p.batch);

    if (ggml_is_contiguous(src)) {
        ggml_compute_forward_conv_2d_dw_whcn(params, src, kernel, dst, p);
    } else if (ggml_is_contiguous_channels(src)) {
        GGML_ASSERT(kernel->nb[0] >= kernel->nb[2] && kernel->nb[1] >= kernel->nb[0]);
        ggml_compute_forward_conv_2d_dw_cwhn(params, src, kernel, dst, p);
    } else {
        GGML_ABORT("non-contiguous memory layout not supported");
    }
}

// ggml_compute_forward_pool_1d_ksp
static void ggml_compute_forward_pool_1d_ksp(
        const ggml_compute_params * params,
        const ggml_op_pool op,
        const int k,
        const int s,
        const int p,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];

    assert(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int64_t IW = src->ne[0];
    const int64_t OW = dst->ne[0];

    const int64_t nr = ggml_nrows(src);

    for (int64_t ir = 0; ir < nr; ++ir) {
        const char * srow_bytes =            (const char *) src->data + ir * src->nb[1];
        float      * drow       = (float *) ((      char *) dst->data + ir * dst->nb[1]);

        for (int64_t ow = 0; ow < OW; ++ow) {
            float res = 0;
            switch (op) {
                case GGML_OP_POOL_AVG: res = 0.0f;     break;
                case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
                case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
            }

            int count = 0;
            const int base = (int) ow * s - p;

            for (int ki = 0; ki < k; ++ki) {
                const int j = base + ki;
                if (j < 0 || j >= (int) IW) {
                    continue;
                }

                float v;
                if (src->type == GGML_TYPE_F32) {
                    v = ((const float *) srow_bytes)[j];
                } else {
                    v = GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) srow_bytes)[j]);
                }

                switch (op) {
                    case GGML_OP_POOL_AVG: res += v;                break;
                    case GGML_OP_POOL_MAX: res =  std::max(v, res); break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                ++count;
            }

            switch (op) {
                case GGML_OP_POOL_AVG: res = (count > 0) ? (res / count) : 0.0f; break;
                case GGML_OP_POOL_MAX:                                           break;
                case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
            }

            drow[ow] = res;
        }
    }
}

// ggml_compute_forward_pool_1d

void ggml_compute_forward_pool_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const int32_t * opts = (const int32_t *)dst->op_params;
    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int s0 = opts[2];
    const int p0 = opts[3];

    ggml_compute_forward_pool_1d_ksp(params, op, k0, s0, p0, dst);
}

// ggml_compute_forward_pool_2d

void ggml_compute_forward_pool_2d(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src = dst->src[0];

    assert(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int32_t * opts = (const int32_t *)dst->op_params;

    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];
    const char * cdata = (const char*)src->data;
    const char * const data_end = cdata + ggml_nbytes(src);

    const int64_t px = dst->ne[0];
    const int64_t py = dst->ne[1];
    const int64_t pa = px * py;

    float * dplane = (float *)dst->data;

    const int ka = k0 * k1;
    const int offset0 = -p0;
    const int offset1 = -p1;

    while (cdata < data_end) {
        for (int oy = 0; oy < py; ++oy) {
            float * const drow = dplane + oy * px;
            float * const out  = drow;

            for (int ox = 0; ox < px; ++ox) {
                float res = 0;
                switch (op) {
                    case GGML_OP_POOL_AVG: res = 0;        break;
                    case GGML_OP_POOL_MAX: res = -FLT_MAX; break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                const int ix = offset0 + ox * s0;
                const int iy = offset1 + oy * s1;

                for (int ky = 0; ky < k1; ++ky) {
                    if (iy + ky < 0 || iy + ky >= src->ne[1]) {
                        continue;
                    }

                    const void * srow = (const void *)(cdata + src->nb[1] * (iy + ky));
                    for (int kx = 0; kx < k0; ++kx) {
                        int j = ix + kx;
                        if (j < 0 || j >= src->ne[0]) {
                            continue;
                        }

                        const float srow_j = (src->type == GGML_TYPE_F32) ? ((const float*)srow)[j] : GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t*)srow)[j]);
                        switch (op) {
                            case GGML_OP_POOL_AVG: res += srow_j;                break;
                            case GGML_OP_POOL_MAX: res =  std::max(srow_j, res); break;
                            case GGML_OP_POOL_COUNT:               GGML_ABORT("fatal error");
                        }
                    }
                }
                switch (op) {
                    case GGML_OP_POOL_AVG:           res /= ka; break;
                    case GGML_OP_POOL_MAX:                      break;
                    case GGML_OP_POOL_COUNT: GGML_ABORT("fatal error");
                }

                out[ox] = res;
            }
        }

        cdata  += src->nb[2];
        dplane += pa;
    }
}

// ggml_compute_forward_pool_2d_back

void ggml_compute_forward_pool_2d_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src  = dst->src[0];
    const ggml_tensor * dstf = dst->src[1]; // forward tensor of dst

    assert(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);

    if (params->ith != 0) {
        return;
    }

    const int32_t * opts = (const int32_t *)dst->op_params;
    ggml_op_pool op = static_cast<ggml_op_pool>(opts[0]);
    const int k0 = opts[1];
    const int k1 = opts[2];
    const int s0 = opts[3];
    const int s1 = opts[4];
    const int p0 = opts[5];
    const int p1 = opts[6];

    char       * cdata  = (char       *) dst->data;
    const char * cdataf = (const char *) dstf->data;
    const char * const data_end = cdata + ggml_nbytes(dst);

    GGML_ASSERT(params->ith == 0);
    memset(cdata, 0, ggml_nbytes(dst));

    const int64_t px = src->ne[0];
    const int64_t py = src->ne[1];
    const int64_t pa = px * py;

    const float * splane = (const float *) src->data;

    const int ka = k0 * k1;
    const int offset0 = -p0;
    const int offset1 = -p1;

    while (cdata < data_end) {
        for (int oy = 0; oy < py; ++oy) {
            const float * const srow = splane + oy * px;
            for (int ox = 0; ox < px; ++ox) {
                const float grad0 = srow[ox];

                const int ix = offset0 + ox * s0;
                const int iy = offset1 + oy * s1;

                if (op == GGML_OP_POOL_MAX) {
                    float maxval = -FLT_MAX;
                    int kxmax = -1;
                    int kymax = -1;

                    for (int ky = 0; ky < k1; ++ky) {
                        if (iy + ky < 0 || iy + ky >= dst->ne[1]) {
                            continue;
                        }
                        const void * drowf = (const void *)(cdataf + dst->nb[1] * (iy + ky));
                        for (int kx = 0; kx < k0; ++kx) {
                            int j = ix + kx;
                            if (j < 0 || j >= dst->ne[0]) {
                                continue;
                            }

                            const float val = dst->type == GGML_TYPE_F32 ?
                                ((const float *) drowf)[j] : GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) drowf)[j]);
                            if (val <= maxval) {
                                continue;
                            }

                            maxval = val;
                            kxmax = kx;
                            kymax = ky;
                        }
                    }

                    if (kxmax == -1 || kymax == -1) {
                        continue;
                    }

                    void * drow = (void *)(cdata + dst->nb[1] * (iy + kymax));
                    const int j = ix + kxmax;
                    if (dst->type == GGML_TYPE_F32) {
                        ((float *) drow)[j] += grad0;
                    } else {
                        ((ggml_fp16_t *) drow)[j] = GGML_CPU_FP32_TO_FP16(grad0 + GGML_CPU_FP16_TO_FP32(((const ggml_fp16_t *) drow)[j]));
                    }
                } else if (op == GGML_OP_POOL_AVG) {
                    const float grad = grad0 / ka;

                    for (int ky = 0; ky < k1; ++ky) {
                        if (iy + ky < 0 || iy + ky >= dst->ne[1]) {
                            continue;
                        }
                        void * drow = (void *)(cdata + dst->nb[1] * (iy + ky));
                        for (int kx = 0; kx < k0; ++kx) {
                            int j = ix + kx;
                            if (j < 0 || j >= dst->ne[0]) {
                                continue;
                            }

                            if (dst->type == GGML_TYPE_F32) {
                                ((float *) drow)[j] += grad;
                            } else {
                                ((ggml_fp16_t *) drow)[j] += GGML_CPU_FP32_TO_FP16(grad);
                            }
                        }
                    }
                } else {
                    GGML_ASSERT(false);
                }
            }
        }

        cdata  += dst->nb[2];
        cdataf += dst->nb[2];
        splane += pa;
    }
}

// ggml_compute_forward_upscale

static void ggml_compute_forward_upscale_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float sf0 = (float)ne0/src0->ne[0];
    float sf1 = (float)ne1/src0->ne[1];
    float sf2 = (float)ne2/src0->ne[2];
    float sf3 = (float)ne3/src0->ne[3];
    float pixel_offset = 0.5f;

    const int32_t mode_flags = ggml_get_op_params_i32(dst, 0);
    const ggml_scale_mode mode = (ggml_scale_mode) (mode_flags & 0xFF);

    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        pixel_offset = 0.0f;
        sf0 = ne0 > 1 && ne00 > 1 ? (float)(ne0 - 1) / (ne00 - 1) : sf0;
        sf1 = ne1 > 1 && ne01 > 1 ? (float)(ne1 - 1) / (ne01 - 1) : sf1;
    }

    if (mode == GGML_SCALE_MODE_NEAREST) {
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const int64_t i01 = i1 / sf1;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const int64_t i00 = i0 / sf0;

                        const float * x = (float *)((char *) src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                              float * y = (float *)((char *)  dst->data +  i0*nb0  +  i1*nb1  +  i2*nb2  +  i3*nb3);

                        *y = *x;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BILINEAR && (mode_flags & GGML_SCALE_FLAG_ANTIALIAS)) {
        // Similar to F.interpolate(..., mode="bilinear", align_corners=False, antialias=True)
        // https://github.com/pytorch/pytorch/blob/8871ff29b743948d1225389d5b7068f37b22750b/aten/src/ATen/native/cpu/UpSampleKernel.cpp
        auto triangle_filter = [](float x) -> float {
            return std::max(1.0f - fabsf(x), 0.0f);
        };

        // support and invscale, minimum 1 pixel for bilinear
        const float support1  = std::max(1.0f, 1.0f / sf1);
        const float invscale1 = 1.0f / support1;
        const float support0  = std::max(1.0f, 1.0f / sf0);
        const float invscale0 = 1.0f / support0;

        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float) i1 + pixel_offset) / sf1;
                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float) i0 + pixel_offset) / sf0;

                        // the range of source pixels that contribute
                        const int64_t x_min = std::max<int64_t>(x - support0 + pixel_offset, 0);
                        const int64_t x_max = std::min<int64_t>(x + support0 + pixel_offset, ne00);
                        const int64_t y_min = std::max<int64_t>(y - support1 + pixel_offset, 0);
                        const int64_t y_max = std::min<int64_t>(y + support1 + pixel_offset, ne01);

                        // bilinear filter with antialiasing
                        float val = 0.0f;
                        float total_weight = 0.0f;

                        for (int64_t sy = y_min; sy < y_max; sy++) {
                            const float weight_y = triangle_filter((sy - y + pixel_offset) * invscale1);

                            for (int64_t sx = x_min; sx < x_max; sx++) {
                                const float weight_x = triangle_filter((sx - x + pixel_offset) * invscale0);
                                const float weight = weight_x * weight_y;

                                if (weight <= 0.0f) {
                                    continue;
                                }

                                const float pixel = *(const float *)((const char *)src0->data + sx*nb00 + sy*nb01 + i02*nb02 + i03*nb03);
                                val += pixel * weight;
                                total_weight += weight;
                            }
                        }

                        if (total_weight > 0.0f) {
                            val /= total_weight;
                        }

                        float * dst_ptr = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *dst_ptr = val;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BILINEAR) {
        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
                    int64_t y0 = (int64_t)floorf(y);
                    int64_t y1 = y0 + 1;

                    y0 = std::max(int64_t(0), std::min(y0, ne01 - 1));
                    y1 = std::max(int64_t(0), std::min(y1, ne01 - 1));

                    float dy = y - (float)y0;
                    dy = std::max(0.0f, std::min(dy, 1.0f));

                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
                        int64_t x0 = (int64_t)floorf(x);
                        int64_t x1 = x0 + 1;

                        x0 = std::max(int64_t(0), std::min(x0, ne00 - 1));
                        x1 = std::max(int64_t(0), std::min(x1, ne00 - 1));

                        float dx = x - (float)x0;
                        dx = std::max(0.0f, std::min(dx, 1.0f));

                        // fetch the four surrounding pixel values and interpolate
                        const float a = *(const float *)((const char *)src0->data + x0*nb00 + y0*nb01 + i02*nb02 + i03*nb03);
                        const float b = *(const float *)((const char *)src0->data + x1*nb00 + y0*nb01 + i02*nb02 + i03*nb03);
                        const float c = *(const float *)((const char *)src0->data + x0*nb00 + y1*nb01 + i02*nb02 + i03*nb03);
                        const float d = *(const float *)((const char *)src0->data + x1*nb00 + y1*nb01 + i02*nb02 + i03*nb03);

                        const float val = a*(1 - dx)*(1 - dy) + b*dx*(1 - dy) + c*(1 - dx)*dy + d*dx*dy;

                        float * y_dst = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *y_dst = val;
                    }
                }
            }
        }
    } else if (mode == GGML_SCALE_MODE_BICUBIC) {
        // https://en.wikipedia.org/wiki/Bicubic_interpolation#Bicubic_convolution_algorithm
        const float a = -0.75f; // use alpha = -0.75 (same as PyTorch)
        auto weight1 = [a](float x) { return ((a + 2) * x - (a + 3)) * x * x + 1; };
        auto weight2 = [a](float x) { return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a; };
        auto bicubic = [=](float p0, float p1, float p2, float p3, float x) {
            const float w0 = weight2(x + 1);
            const float w1 = weight1(x + 0);
            const float w2 = weight1(1 - x);
            const float w3 = weight2(2 - x);
            return p0*w0 + p1*w1 + p2*w2 + p3*w3;
        };

        for (int64_t i3 = 0; i3 < ne3; i3++) {
            const int64_t i03 = i3 / sf3;
            for (int64_t i2 = ith; i2 < ne2; i2 += nth) {
                const int64_t i02 = i2 / sf2;
                for (int64_t i1 = 0; i1 < ne1; i1++) {
                    const float y = ((float)i1 + pixel_offset) / sf1 - pixel_offset;
                    const int64_t y0 = (int64_t)floorf(y);
                    const float dy = y - (float)y0;

                    for (int64_t i0 = 0; i0 < ne0; i0++) {
                        const float x = ((float)i0 + pixel_offset) / sf0 - pixel_offset;
                        const int64_t x0 = (int64_t)floorf(x);
                        const float dx = x - (float)x0;

                        auto p = [=](int64_t x_off, int64_t y_off) -> float {
                            int64_t i00 = std::max(int64_t(0), std::min(x0 + x_off, ne00 - 1));
                            int64_t i01 = std::max(int64_t(0), std::min(y0 + y_off, ne01 - 1));
                            return *(const float *)((const char *)src0->data + i00*nb00 + i01*nb01 + i02*nb02 + i03*nb03);
                        };

                        const float val = bicubic(
                            bicubic(p(-1,-1), p(0,-1), p(1,-1), p(2,-1), dx),
                            bicubic(p(-1, 0), p(0, 0), p(1, 0), p(2, 0), dx),
                            bicubic(p(-1, 1), p(0, 1), p(1, 1), p(2, 1), dx),
                            bicubic(p(-1, 2), p(0, 2), p(1, 2), p(2, 2), dx), dy);

                        float * y_dst = (float *)((char *)dst->data + i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3);
                        *y_dst = val;
                    }
                }
            }
        }
    } else {
        GGML_ABORT("unsupported upscale mode");
    }
}

void ggml_compute_forward_upscale(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_upscale_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_pad

template<bool circular_t>
static void ggml_compute_forward_pad_f32(
    const ggml_compute_params * params,
          ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    assert(dst->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    float * dst_ptr = (float *) dst->data;
    const int32_t lp0 = ggml_get_op_params_i32(dst, 0);
    const int32_t rp0 = ggml_get_op_params_i32(dst, 1);
    const int32_t lp1 = ggml_get_op_params_i32(dst, 2);
    const int32_t rp1 = ggml_get_op_params_i32(dst, 3);
    const int32_t lp2 = ggml_get_op_params_i32(dst, 4);
    const int32_t rp2 = ggml_get_op_params_i32(dst, 5);
    const int32_t lp3 = ggml_get_op_params_i32(dst, 6);
    const int32_t rp3 = ggml_get_op_params_i32(dst, 7);

    const int64_t nrows = ne1 * ne2 * ne3;
    const bool src_row_contig = src0->nb[0] == sizeof(float);

    // modchip: few wide rows (the padded logits of a draft graph), see ggml_wide_row_split
    if constexpr (!circular_t) {
        int64_t c0 = 0;
        int64_t c1 = 0;
        if (src_row_contig && lp0 >= 0 && rp0 >= 0 && ggml_wide_row_split(params, nrows, ne0, sizeof(float), c0, c1)) {
            for (int64_t row = 0; row < nrows && c0 < c1; ++row) {
                const int64_t i1 = row % ne1;
                const int64_t i2 = (row / ne1) % ne2;
                const int64_t i3 = row / (ne1 * ne2);

                float * dst_row = dst_ptr + row * ne0;

                const bool interior = (i1 >= lp1 && i1 < ne1 - rp1)
                                   && (i2 >= lp2 && i2 < ne2 - rp2)
                                   && (i3 >= lp3 && i3 < ne3 - rp3);
                if (!interior) {
                    memset(dst_row + c0, 0, (c1 - c0) * sizeof(float));
                    continue;
                }

                const float * src_row = (const float *) ((const char *) src0->data + (i3 - lp3)*nb03 + (i2 - lp2)*nb02 + (i1 - lp1)*nb01);

                const int64_t e0 = MIN(c1, (int64_t) lp0);
                if (c0 < e0) {
                    memset(dst_row + c0, 0, (e0 - c0) * sizeof(float));
                }
                const int64_t a1 = MAX(c0, (int64_t) lp0);
                const int64_t b1 = MIN(c1, (int64_t) lp0 + ne00);
                if (a1 < b1) {
                    memcpy(dst_row + a1, src_row + (a1 - lp0), (b1 - a1) * sizeof(float));
                }
                const int64_t a2 = MAX(c0, (int64_t) lp0 + ne00);
                if (a2 < c1) {
                    memset(dst_row + a2, 0, (c1 - a2) * sizeof(float));
                }
            }
            return;
        }
    }

    for (int64_t row = ith; row < nrows; row += nth) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / (ne1 * ne2);

        float * dst_row = dst_ptr + row * ne0;

        if constexpr (circular_t) {
            // circular padding wraps around on a torus
            const int64_t src_i1 = ggml_wrap_around(i1 - lp1, ne01);
            const int64_t src_i2 = ggml_wrap_around(i2 - lp2, ne02);
            const int64_t src_i3 = ggml_wrap_around(i3 - lp3, ne03);

            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const int64_t src_i0 = ggml_wrap_around(i0 - lp0, ne00);
                dst_row[i0] = *(const float *)((const char *) src0->data + src_i3*nb03 + src_i2*nb02 + src_i1*nb01 + src_i0*nb00);
            }
        } else {
            const bool interior = (i1 >= lp1 && i1 < ne1 - rp1)
                               && (i2 >= lp2 && i2 < ne2 - rp2)
                               && (i3 >= lp3 && i3 < ne3 - rp3);
            if (!interior) {
                memset(dst_row, 0, ne0 * sizeof(float));
                continue;
            }

            const char * src_row = (const char *) src0->data + (i3 - lp3)*nb03 + (i2 - lp2)*nb02 + (i1 - lp1)*nb01;

            if (src_row_contig && lp0 >= 0 && rp0 >= 0) {
                memset(dst_row, 0, lp0 * sizeof(float));
                memcpy(dst_row + lp0, src_row, ne00 * sizeof(float));
                memset(dst_row + lp0 + ne00, 0, rp0 * sizeof(float));
            } else {
                for (int64_t i0 = 0; i0 < ne0; ++i0) {
                    if (i0 >= lp0 && i0 < ne0 - rp0) {
                        dst_row[i0] = *(const float *)(src_row + (i0 - lp0)*nb00);
                    } else {
                        dst_row[i0] = 0.0f;
                    }
                }
            }
        }
    }
}


void ggml_compute_forward_pad(
    const ggml_compute_params * params,
    ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const bool circular = (bool) ggml_get_op_params_i32(dst, 8);
    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                if (circular) {
                    ggml_compute_forward_pad_f32<true>(params, dst);
                } else {
                    ggml_compute_forward_pad_f32<false>(params, dst);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_pad_reflect_1d

void ggml_compute_forward_pad_reflect_1d(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    const int32_t * opts = (const int32_t *) dst->op_params;
    const int p0 = opts[0];
    const int p1 = opts[1];

    GGML_TENSOR_UNARY_OP_LOCALS

    for (int64_t i3 = 0; i3 < ne3; i3++) {
        for (int64_t i2 = 0; i2 < ne2; i2++) {
            for (int64_t i1 = ith; i1 < ne1; i1 += nth) {
                float * left  = (float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*nb1 +         p0*nb0);
                float * right = (float *) ((char *) dst->data + i3*nb3 + i2*nb2 + i1*nb1 + (ne0-p1-1)*nb0);

                ggml_vec_cpy_f32(ne00, left, (float *) ((char *) src0->data + i3*nb03 + i2*nb02 + i1*nb01));

                for (int i0 = 1; i0 <= p0; i0++) { left[-i0] = left[i0];   }
                for (int i0 = 1; i0 <= p1; i0++) { right[i0] = right[-i0]; }
            }
        }
    }
}

// ggml_compute_forward_roll

static int64_t ggml_wrap_index(int64_t i, int64_t ne) {
    if (i < 0) {
        return i + ne;
    } else if (i >= ne) {
        return i - ne;
    }
    return i;
}

static void ggml_compute_forward_roll_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const float * src_data = (const float *) src0->data;
    float * dst_data = (float *) dst->data;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int s0 = ggml_get_op_params_i32(dst, 0);
    const int s1 = ggml_get_op_params_i32(dst, 1);
    const int s2 = ggml_get_op_params_i32(dst, 2);
    const int s3 = ggml_get_op_params_i32(dst, 3);

    const int64_t total = ne1 * ne2 * ne3;
    const int64_t per_thread = (total + params->nth) / params->nth;
    const int64_t start = params->ith * per_thread;
    const int64_t end   = std::min(start + per_thread, total);

    for (int64_t i = start; i < end; ++i) {
        const int64_t i1 = i % ne1;
        const int64_t i2 = (i / ne1) % ne2;
        const int64_t i3 = i / (ne2 * ne1);
        float * dst_row = dst_data + (i3*nb3 + i2*nb2 + i1*nb1) / sizeof(float);

        const int64_t i01 = ggml_wrap_index(i1 - s1, ne01);
        const int64_t i02 = ggml_wrap_index(i2 - s2, ne02);
        const int64_t i03 = ggml_wrap_index(i3 - s3, ne03);
        const float * src_row = src_data + (i03*nb03 + i02*nb02 + i01*nb01) / sizeof(float);

        const int64_t s = ggml_wrap_index(-s0, ne00);
        const int64_t n = ne00 - s;
        ggml_vec_cpy_f32(n, dst_row,     src_row + s);
        ggml_vec_cpy_f32(s, dst_row + n, src_row);
    }
}

void ggml_compute_forward_roll(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_roll_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_arange

static void ggml_compute_forward_arange_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    GGML_ASSERT(dst->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const float start = ggml_get_op_params_f32(dst, 0);
    const float stop  = ggml_get_op_params_f32(dst, 1);
    const float step  = ggml_get_op_params_f32(dst, 2);

    const int64_t steps = (int64_t) ceilf((stop - start) / step);

    GGML_ASSERT(ggml_nelements(dst) == steps);

    for (int64_t i = ith; i < steps; i+= nth) {
        float value = start + step * i;
        ((float *)dst->data)[i] = value;
    }
}

void ggml_compute_forward_arange(
    const ggml_compute_params * params,
    ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_arange_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_timestep_embedding_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->nb[0] == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_TENSOR_UNARY_OP_LOCALS

    const int dim = ggml_get_op_params_i32(dst, 0);
    const int max_period = ggml_get_op_params_i32(dst, 1);

    int half = dim / 2;

    for (int64_t i = 0; i < ne00; i++) {
        float * embed_data = (float *)((char *)  dst->data +  i*nb1);
        for (int64_t j = ith; j < half; j += nth) {
            float timestep = ((float *)src0->data)[i];
            float freq = (float)expf(-logf(max_period) * j / half);
            float arg = timestep * freq;
            embed_data[j] = cosf(arg);
            embed_data[j + half] = sinf(arg);
        }
        if (dim % 2 != 0 && ith == 0) {
            embed_data[2 * half] = 0.f;
        }
    }
}

void ggml_compute_forward_timestep_embedding(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_timestep_embedding_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_argsort

template<enum ggml_sort_order order>
struct cmp_argsort {
    const float * data;
    bool operator()(int32_t a, int32_t b) const {
        if constexpr (order == GGML_SORT_ORDER_ASC) {
            return data[a] < data[b];
        } else {
            return data[a] > data[b];
        }
    }
};

// modchip: argsort of a row whose values are all distinct (the usual case for router scores) with an LSD radix sort of
// (order-preserving key, index) pairs, without the mispredicted branches of std::sort with an indirect comparator. When no
// two values compare equal and none is NaN the sorted permutation is unique, so it is exactly the one std::sort returns;
// a row with a tie (including -0.0/+0.0) or a NaN returns false and is sorted by std::sort as before.
// MODCHIP_ARGSORT_RADIX=0 always uses std::sort.
#define GGML_ARGSORT_RADIX_MAX 1024
static bool ggml_argsort_f32_radix(const float * src, int32_t * dst, int64_t n, bool desc, uint64_t * a, uint64_t * b) {
    if (n <= 0) {
        return false;
    }
    uint32_t hist[4][256];
    memset(hist, 0, sizeof(hist));
    for (int64_t j = 0; j < n; ++j) {
        uint32_t u;
        memcpy(&u, src + j, sizeof(u));
        if ((u & 0x7fffffffu) > 0x7f800000u) {
            return false; // NaN
        }
        uint32_t k = (u & 0x80000000u) ? ~u : (u | 0x80000000u); // ascending float order -> ascending unsigned order
        if (desc) {
            k = ~k;
        }
        a[j] = ((uint64_t) k << 32) | (uint32_t) j;
        hist[0][k & 0xff]++;
        hist[1][(k >> 8) & 0xff]++;
        hist[2][(k >> 16) & 0xff]++;
        hist[3][k >> 24]++;
    }
    for (int p = 0; p < 4; ++p) {
        const int shift = 32 + 8*p;
        if (hist[p][(a[0] >> shift) & 0xff] == (uint32_t) n) {
            continue; // every key has the same digit here
        }
        uint32_t off[256];
        uint32_t s = 0;
        for (int d = 0; d < 256; ++d) {
            off[d] = s;
            s += hist[p][d];
        }
        for (int64_t j = 0; j < n; ++j) {
            const uint64_t v = a[j];
            b[off[(v >> shift) & 0xff]++] = v;
        }
        std::swap(a, b);
    }
    for (int64_t j = 1; j < n; ++j) {
        if (src[(uint32_t) a[j - 1]] == src[(uint32_t) a[j]]) {
            return false; // tie: std::sort decides the order
        }
    }
    for (int64_t j = 0; j < n; ++j) {
        dst[j] = (int32_t) (uint32_t) a[j];
    }
    return true;
}

static void ggml_compute_forward_argsort_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ggml_nrows(src0);

    ggml_sort_order order = (ggml_sort_order) ggml_get_op_params_i32(dst, 0);

    static const bool radix_enabled = [] {
        const char * e = getenv("MODCHIP_ARGSORT_RADIX");
        return !(e && atoi(e) == 0);
    }();
    const bool use_radix = radix_enabled && ne0 <= GGML_ARGSORT_RADIX_MAX && nb00 == sizeof(float) &&
        (order == GGML_SORT_ORDER_ASC || order == GGML_SORT_ORDER_DESC);
    uint64_t radix_a[GGML_ARGSORT_RADIX_MAX];
    uint64_t radix_b[GGML_ARGSORT_RADIX_MAX];

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (float *)((char *) src0->data + i*nb01);

        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);

        if (use_radix && ggml_argsort_f32_radix(src_data, dst_data, ne0, order == GGML_SORT_ORDER_DESC, radix_a, radix_b)) {
            continue;
        }

        for (int64_t j = 0; j < ne0; j++) {
            dst_data[j] = j;
        }

        switch (order) {
            case GGML_SORT_ORDER_ASC:
                std::sort(dst_data, dst_data + ne0, cmp_argsort<GGML_SORT_ORDER_ASC>{src_data});
                break;

            case GGML_SORT_ORDER_DESC:
                std::sort(dst_data, dst_data + ne0, cmp_argsort<GGML_SORT_ORDER_DESC>{src_data});
                break;

            default:
                GGML_ABORT("invalid sort order");
        }
    }
}

void ggml_compute_forward_argsort(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_argsort_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_top_k

struct cmp_top_k {
    const float * data;
    bool operator()(int32_t a, int32_t b) const {
        return data[a] > data[b];
    }
};

// modchip: for k < 32 the row goes through std::partial_sort, whose first k entries are the k largest values in
// descending order. When the k + 1 largest values are all distinct and no value is NaN that order is unique, so a
// threshold scan (AVX2 compare of 8 values against the current (k+1)-th, insertion only on a hit) returns exactly the
// same ids; with a tie among them (including -0.0/+0.0) or a NaN it returns false and partial_sort runs as before.
// Only rows of at least 4096 values (the vocab-sized row of the draft sampler). MODCHIP_TOP_K_FAST=0 disables it.
#if GGML_HC_USE_AVX2
static bool ggml_top_k_fast_is_active() {
    static const bool active = [] {
        const char * e = getenv("MODCHIP_TOP_K_FAST");
        return !(e && atoi(e) == 0);
    }();
    return active;
}

// insert (v, id) into the descending top list of cap entries, dropping the last one when the list is full
static inline void ggml_top_k_fast_insert(float * tv, int32_t * ti, int cap, int & cnt, float v, int32_t id) {
    int p = cnt < cap ? cnt++ : cap - 1;
    while (p > 0 && tv[p - 1] < v) {
        tv[p] = tv[p - 1];
        ti[p] = ti[p - 1];
        --p;
    }
    tv[p] = v;
    ti[p] = id;
}

static bool ggml_top_k_f32_fast(const float * x, int64_t n, int k, int32_t * out) {
    const int cap = k + 1;
    float   tv[32];
    int32_t ti[32];
    int     cnt = 0;

    for (int64_t j = 0; j < cap; ++j) {
        if (x[j] != x[j]) {
            return false;
        }
        ggml_top_k_fast_insert(tv, ti, cap, cnt, x[j], (int32_t) j);
    }

    __m256  nan_acc = _mm256_setzero_ps();
    __m256  thr     = _mm256_set1_ps(tv[cap - 1]);
    int64_t j       = cap;
    for (; j + 8 <= n; j += 8) {
        const __m256 v = _mm256_loadu_ps(x + j);
        nan_acc = _mm256_or_ps(nan_acc, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        int m = _mm256_movemask_ps(_mm256_cmp_ps(v, thr, _CMP_GT_OQ));
        if (m == 0) {
            continue;
        }
        while (m) {
            const int l = __builtin_ctz(m);
            m &= m - 1;
            const float xv = x[j + l];
            if (xv > tv[cap - 1]) {
                ggml_top_k_fast_insert(tv, ti, cap, cnt, xv, (int32_t) (j + l));
            }
        }
        thr = _mm256_set1_ps(tv[cap - 1]);
    }
    if (_mm256_movemask_ps(nan_acc) != 0) {
        return false;
    }
    for (; j < n; ++j) {
        const float xv = x[j];
        if (xv != xv) {
            return false;
        }
        if (xv > tv[cap - 1]) {
            ggml_top_k_fast_insert(tv, ti, cap, cnt, xv, (int32_t) j);
        }
    }

    for (int i = 0; i + 1 < cap; ++i) {
        if (!(tv[i] > tv[i + 1])) {
            return false;
        }
    }
    for (int i = 0; i < k; ++i) {
        out[i] = ti[i];
    }
    return true;
}
#endif

static void ggml_compute_forward_top_k_f32(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT(nb0 == sizeof(float));

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nr = ggml_nrows(src0);

    const int top_k = ne0;

    int32_t * tmp = (int32_t *) params->wdata + (ne00 + CACHE_LINE_SIZE_F32) * ith;

#if GGML_HC_USE_AVX2
    const bool use_fast = top_k >= 1 && top_k < 32 && ne00 >= 4096 && nb00 == sizeof(float) && ggml_top_k_fast_is_active();
#endif

    for (int64_t i = ith; i < nr; i += nth) {
        const float * src_data = (float *)((char *) src0->data + i*nb01);

#if GGML_HC_USE_AVX2
        if (use_fast) {
            int32_t * dst_fast = (int32_t *)((char *) dst->data + i*nb1);
            if (ggml_top_k_f32_fast(src_data, ne00, top_k, dst_fast)) {
                if (top_k > 1) {
                    std::swap(dst_fast[0], dst_fast[1]);
                }
                continue;
            }
        }
#endif

        for (int64_t j = 0; j < ne00; j++) {
            tmp[j] = j;
        }

        if (top_k >= 32 && top_k < ne00) {
            std::nth_element(tmp, tmp + top_k, tmp + ne00, cmp_top_k{src_data});
        } else {
            std::partial_sort(tmp, tmp + top_k, tmp + ne00, cmp_top_k{src_data});
        }

        int32_t * dst_data = (int32_t *)((char *) dst->data + i*nb1);

        std::copy(tmp, tmp + top_k, dst_data);

        // emphasize that the order is not important
        if (top_k > 1) {
            std::swap(dst_data[0], dst_data[1]);
        }
    }
}

void ggml_compute_forward_top_k(
    const ggml_compute_params * params,
    ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_top_k_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

#if defined(__AVX2__) || defined(__AVX512F__)
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

struct llama_modchip_shm_t {
    uint32_t magic;            // 0x4D4F4443 ("MODC")
    uint32_t version;          // 1
    int32_t  kv_l3_window;     // L3 hot window tokens (0 = disable KV NTA)
    int32_t  attn_window;      // SWA window tokens (0 = full global attention)
    int32_t  attn_sinks;       // Attention sinks (default 16)
    int32_t  swa_stride;       // 0/1 = all layers SWA; 4 = 3:1 Interleaved SWA (keep every 4th layer global)
    int32_t  disable_chunking; // 1 = static GQA Dual-CCD L3 partition
    int32_t  rc_enabled;       // 1 = RouteCrack on, 0 = off
    int32_t  rc_cert_d0;       // Step 0 certainty gate (84 strict / 78 balanced)
    int32_t  rc_cert_d1;       // Step 1 certainty gate (92 strict / 88 balanced)
    int32_t  rc_cert_d2;       // Step 2 certainty gate (96 strict / 94 balanced)
    int32_t  moe_top_k;        // Active MoE Top-K
};

struct kv_l3_policy_config {
    int64_t kv_l3_window;
    int64_t kv_nta_prefix;
    int64_t attn_window;
    int64_t attn_sinks;
    int64_t swa_stride;
    const volatile llama_modchip_shm_t * shm_ptr;

    kv_l3_policy_config() : shm_ptr(nullptr) {
        const char * env_w  = getenv("LLAMA_KV_L3_WINDOW");
        kv_l3_window        = env_w ? atoll(env_w) : 2048;
        const char * env_p  = getenv("LLAMA_KV_L3_NTA_PREFIX");
        kv_nta_prefix       = env_p ? atoll(env_p) : -1;
        const char * env_aw = getenv("LLAMA_ATTN_WINDOW");
        attn_window         = env_aw ? atoll(env_aw) : 0;
        const char * env_as = getenv("LLAMA_ATTN_SINKS");
        attn_sinks          = env_as ? atoll(env_as) : 16;
        const char * env_st = getenv("LLAMA_SWA_STRIDE");
        swa_stride          = env_st ? atoll(env_st) : 0;

#if defined(__linux__)
        int fd = -1;
        const char * custom_shm = getenv("MODCHIP_SHM_PATH");
        if (custom_shm && custom_shm[0]) {
            fd = open(custom_shm, O_RDONLY | O_NOFOLLOW);
        }
        if (fd < 0) {
            const char * xdg = getenv("XDG_RUNTIME_DIR");
            if (xdg && xdg[0]) {
                char path_buf[512];
                snprintf(path_buf, sizeof(path_buf), "%s/llama_modchip.bin", xdg);
                fd = open(path_buf, O_RDONLY | O_NOFOLLOW);
            }
        }
        if (fd < 0) {
            char uid_buf[128];
            snprintf(uid_buf, sizeof(uid_buf), "/dev/shm/llama_modchip_%u.bin", (unsigned)geteuid());
            fd = open(uid_buf, O_RDONLY | O_NOFOLLOW);
        }
        if (fd >= 0) {
            struct stat st;
            if (fstat(fd, &st) == 0 &&
                S_ISREG(st.st_mode) &&
                st.st_size >= (off_t)sizeof(llama_modchip_shm_t) &&
                st.st_uid == geteuid() &&
                (st.st_mode & 0022) == 0) {
                void * p = mmap(nullptr, sizeof(llama_modchip_shm_t), PROT_READ, MAP_SHARED, fd, 0);
                if (p != MAP_FAILED) {
                    const llama_modchip_shm_t * s = (const llama_modchip_shm_t *)p;
                    if (s->magic == 0x4D4F4443u) {
                        shm_ptr = s;
                    } else {
                        munmap(p, sizeof(llama_modchip_shm_t));
                    }
                }
            }
            close(fd);
        }
#endif

        if (attn_window > 0) {
            fprintf(stderr, "[GGML-MODCHIP] SWA ACTIVE: Window=%ld, Sinks=%ld, Stride=%ld, L3 Window=%ld\n",
                    (long)attn_window, (long)attn_sinks, (long)swa_stride, (long)kv_l3_window);
        } else {
            fprintf(stderr, "[GGML-MODCHIP] Full 256K Global Attention ACTIVE: Window=FULL, L3 NTA Window=%ld\n",
                    (long)kv_l3_window);
        }
    }
};

static inline const kv_l3_policy_config & get_kv_l3_policy() {
    static const kv_l3_policy_config cfg;
    return cfg;
}

static inline int parse_tensor_layer_id(const ggml_tensor * t) {
    if (!t) return -1;
    const char * s = (t->view_src && t->view_src->name[0]) ? t->view_src->name : t->name;
    int last_num = -1;
    while (*s) {
        if (*s >= '0' && *s <= '9') {
            int v = 0;
            while (*s >= '0' && *s <= '9') {
                v = v * 10 + (*s - '0');
                s++;
            }
            last_num = v;
        } else {
            s++;
        }
    }
    return last_num;
}
#endif

static inline bool fa_runtime_swa_active() {
#if defined(__AVX2__) || defined(__AVX512F__)
    const kv_l3_policy_config & l3_cfg = get_kv_l3_policy();
    const int64_t eff_aw = (l3_cfg.shm_ptr && l3_cfg.shm_ptr->magic == 0x4D4F4443u)
        ? l3_cfg.shm_ptr->attn_window
        : l3_cfg.attn_window;
    return eff_aw > 0;
#else
    return false;
#endif
}

static void ggml_compute_forward_flash_attn_ext_f16_one_chunk(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int ir0, int ir1,
        int64_t ic_start, int64_t ic_end,
        float * partials, int64_t partial_stride) {

    const bool write_partials = (partials != nullptr);
#if defined(__AVX2__) || defined(__AVX512F__)
    const kv_l3_policy_config & l3_cfg = get_kv_l3_policy();
#endif
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // broadcast factors
    const int64_t rk2 = neq2/nek2;
    const int64_t rk3 = neq3/nek3;

    const int64_t rv2 = neq2/nev2;
    const int64_t rv3 = neq3/nev3;

    const int64_t n_bins = bias ? bias->ne[0] : 0;

    // parallelize by q rows using ggml_vec_dot_f32

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    ggml_type         const k_vec_dot_type = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    ggml_from_float_t const q_to_vec_dot   = ggml_get_type_traits_cpu(k_vec_dot_type)->from_float;
    ggml_vec_dot_t    const kq_vec_dot     = ggml_get_type_traits_cpu(k->type)->vec_dot;
    ggml_to_float_t   const v_to_float     = ggml_get_type_traits(v->type)->to_float;

    GGML_ASSERT((                            q_to_vec_dot) && "fattn: unsupported K-type");
    GGML_ASSERT((v->type == GGML_TYPE_F32 || v_to_float  ) && "fattn: unsupported V-type");

    int ith = params->ith;

    // Register-Stationary AVX-512 MQA8/MQA4 Fused Kernel for MLA (DK=DV=512, nek2=nev2=1, F16 KV):
    // Unpacks each 16-element FP16 KV segment ONCE in a ZMM register (_mm512_cvtph_ps) and multiplies/accumulates
    // across 8 (prefill) or 4 (decode) query heads simultaneously in a single pass without intermediate buffers.
#if defined(__AVX512F__) && defined(__F16C__)
    if (!write_partials && kv_rows == nullptr && bias == nullptr && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
        DK == 512 && DV == 512 && nek2 == 1 && nev2 == 1 && neq3 == 1 &&
        max_bias == 0.0f && (!mask || mask->ne[2] == 1)) {
        float VKQ32_grp[8][512];

        int ir = ir0;
        while (ir < ir1) {
            const int iq1 = ir / neq2;
            const int iq2 = ir % neq2;
            const int b_cnt = std::min(8, std::min(ir1 - ir, (int)(neq2 - iq2)));

            const float * pq_grp[8];
            float M_grp[8];
            float S_grp[8];
            for (int b = 0; b < b_cnt; ++b) {
                M_grp[b] = -INFINITY;
                S_grp[b] = 0.0f;
                memset(VKQ32_grp[b], 0, 512 * sizeof(float));
                pq_grp[b] = (const float *)((const char *) q->data + (iq1*nbq1 + (iq2 + b)*nbq2));
            }

            const uint16_t * mp_u16 = mask ? (const uint16_t *)((const char *) mask->data + iq1*mask->nb[1]) : NULL;
            const ggml_fp16_t * mp  = (const ggml_fp16_t *) mp_u16;

            for (int64_t ic = ic_start; ic < ic_end; ++ic) {
                if (mp_u16 && mp_u16[ic] == 0xFC00u) {
                    continue;
                }
                const float mv = (mp_u16 && mp_u16[ic] != 0u) ? GGML_CPU_FP16_TO_FP32(mp[ic]) : 0.0f;
                if (mv == -INFINITY) {
                    continue;
                }

                if (ic + 1 < ic_end && (!mp_u16 || mp_u16[ic + 1] != 0xFC00u)) {
                    const char * k_pref = (const char *) k->data + (ic + 1)*nbk1;
                    _mm_prefetch(k_pref,       _MM_HINT_T0);
                    _mm_prefetch(k_pref + 64,  _MM_HINT_T0);
                    _mm_prefetch(k_pref + 128, _MM_HINT_T0);
                    _mm_prefetch(k_pref + 192, _MM_HINT_T0);
                }

                const uint16_t * k_f16 = (const uint16_t *)((const char *) k->data + ic*nbk1);
                const uint16_t * v_f16 = (const uint16_t *)((const char *) v->data + ic*nbv1);

                float s_arr[8];
                if (b_cnt == 8) {
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                    __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
                    const float * p0 = pq_grp[0], * p1 = pq_grp[1], * p2 = pq_grp[2], * p3 = pq_grp[3];
                    const float * p4 = pq_grp[4], * p5 = pq_grp[5], * p6 = pq_grp[6], * p7 = pq_grp[7];
                    for (int d = 0; d < 512; d += 16) {
                        const __m512 vk = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k_f16 + d)));
                        a0 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(p0 + d), a0);
                        a1 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(p1 + d), a1);
                        a2 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(p2 + d), a2);
                        a3 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(p3 + d), a3);
                        a4 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(p4 + d), a4);
                        a5 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(p5 + d), a5);
                        a6 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(p6 + d), a6);
                        a7 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(p7 + d), a7);
                    }
                    s_arr[0] = _mm512_reduce_add_ps(a0); s_arr[1] = _mm512_reduce_add_ps(a1);
                    s_arr[2] = _mm512_reduce_add_ps(a2); s_arr[3] = _mm512_reduce_add_ps(a3);
                    s_arr[4] = _mm512_reduce_add_ps(a4); s_arr[5] = _mm512_reduce_add_ps(a5);
                    s_arr[6] = _mm512_reduce_add_ps(a6); s_arr[7] = _mm512_reduce_add_ps(a7);
                } else {
                    for (int b = 0; b < b_cnt; ++b) {
                        __m512 ab = _mm512_setzero_ps();
                        const float * pb = pq_grp[b];
                        for (int d = 0; d < 512; d += 16) {
                            const __m512 vk = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k_f16 + d)));
                            ab = _mm512_fmadd_ps(vk, _mm512_loadu_ps(pb + d), ab);
                        }
                        s_arr[b] = _mm512_reduce_add_ps(ab);
                    }
                }

                float ms_arr[8], vs_arr[8];
                int need_rescale = 0;
                for (int b = 0; b < b_cnt; ++b) {
                    float s = s_arr[b] * scale;
                    if (logit_softcap != 0.0f) {
                        s = logit_softcap * tanhf(s);
                    }
                    s += mv;
                    const float Mold = M_grp[b];
                    if (s > Mold) {
                        M_grp[b] = s;
                        ms_arr[b] = (Mold == -INFINITY) ? 0.0f : expf(Mold - s);
                        vs_arr[b] = 1.0f;
                        need_rescale = 1;
                    } else {
                        ms_arr[b] = 1.0f;
                        vs_arr[b] = expf(s - Mold);
                    }
                    S_grp[b] = S_grp[b] * ms_arr[b] + vs_arr[b];
                }

                if (b_cnt == 8) {
                    const __m512 vvs0 = _mm512_set1_ps(vs_arr[0]), vvs1 = _mm512_set1_ps(vs_arr[1]);
                    const __m512 vvs2 = _mm512_set1_ps(vs_arr[2]), vvs3 = _mm512_set1_ps(vs_arr[3]);
                    const __m512 vvs4 = _mm512_set1_ps(vs_arr[4]), vvs5 = _mm512_set1_ps(vs_arr[5]);
                    const __m512 vvs6 = _mm512_set1_ps(vs_arr[6]), vvs7 = _mm512_set1_ps(vs_arr[7]);
                    if (!need_rescale) {
                        for (int d = 0; d < 512; d += 16) {
                            const __m512 vv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(v_f16 + d)));
                            _mm512_storeu_ps(VKQ32_grp[0] + d, _mm512_fmadd_ps(vv, vvs0, _mm512_loadu_ps(VKQ32_grp[0] + d)));
                            _mm512_storeu_ps(VKQ32_grp[1] + d, _mm512_fmadd_ps(vv, vvs1, _mm512_loadu_ps(VKQ32_grp[1] + d)));
                            _mm512_storeu_ps(VKQ32_grp[2] + d, _mm512_fmadd_ps(vv, vvs2, _mm512_loadu_ps(VKQ32_grp[2] + d)));
                            _mm512_storeu_ps(VKQ32_grp[3] + d, _mm512_fmadd_ps(vv, vvs3, _mm512_loadu_ps(VKQ32_grp[3] + d)));
                            _mm512_storeu_ps(VKQ32_grp[4] + d, _mm512_fmadd_ps(vv, vvs4, _mm512_loadu_ps(VKQ32_grp[4] + d)));
                            _mm512_storeu_ps(VKQ32_grp[5] + d, _mm512_fmadd_ps(vv, vvs5, _mm512_loadu_ps(VKQ32_grp[5] + d)));
                            _mm512_storeu_ps(VKQ32_grp[6] + d, _mm512_fmadd_ps(vv, vvs6, _mm512_loadu_ps(VKQ32_grp[6] + d)));
                            _mm512_storeu_ps(VKQ32_grp[7] + d, _mm512_fmadd_ps(vv, vvs7, _mm512_loadu_ps(VKQ32_grp[7] + d)));
                        }
                    } else {
                        const __m512 vms0 = _mm512_set1_ps(ms_arr[0]), vms1 = _mm512_set1_ps(ms_arr[1]);
                        const __m512 vms2 = _mm512_set1_ps(ms_arr[2]), vms3 = _mm512_set1_ps(ms_arr[3]);
                        const __m512 vms4 = _mm512_set1_ps(ms_arr[4]), vms5 = _mm512_set1_ps(ms_arr[5]);
                        const __m512 vms6 = _mm512_set1_ps(ms_arr[6]), vms7 = _mm512_set1_ps(ms_arr[7]);
                        for (int d = 0; d < 512; d += 16) {
                            const __m512 vv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(v_f16 + d)));
                            _mm512_storeu_ps(VKQ32_grp[0] + d, _mm512_fmadd_ps(vv, vvs0, _mm512_mul_ps(vms0, _mm512_loadu_ps(VKQ32_grp[0] + d))));
                            _mm512_storeu_ps(VKQ32_grp[1] + d, _mm512_fmadd_ps(vv, vvs1, _mm512_mul_ps(vms1, _mm512_loadu_ps(VKQ32_grp[1] + d))));
                            _mm512_storeu_ps(VKQ32_grp[2] + d, _mm512_fmadd_ps(vv, vvs2, _mm512_mul_ps(vms2, _mm512_loadu_ps(VKQ32_grp[2] + d))));
                            _mm512_storeu_ps(VKQ32_grp[3] + d, _mm512_fmadd_ps(vv, vvs3, _mm512_mul_ps(vms3, _mm512_loadu_ps(VKQ32_grp[3] + d))));
                            _mm512_storeu_ps(VKQ32_grp[4] + d, _mm512_fmadd_ps(vv, vvs4, _mm512_mul_ps(vms4, _mm512_loadu_ps(VKQ32_grp[4] + d))));
                            _mm512_storeu_ps(VKQ32_grp[5] + d, _mm512_fmadd_ps(vv, vvs5, _mm512_mul_ps(vms5, _mm512_loadu_ps(VKQ32_grp[5] + d))));
                            _mm512_storeu_ps(VKQ32_grp[6] + d, _mm512_fmadd_ps(vv, vvs6, _mm512_mul_ps(vms6, _mm512_loadu_ps(VKQ32_grp[6] + d))));
                            _mm512_storeu_ps(VKQ32_grp[7] + d, _mm512_fmadd_ps(vv, vvs7, _mm512_mul_ps(vms7, _mm512_loadu_ps(VKQ32_grp[7] + d))));
                        }
                    }
                } else {
                    for (int b = 0; b < b_cnt; ++b) {
                        const __m512 vms = _mm512_set1_ps(ms_arr[b]);
                        const __m512 vvs = _mm512_set1_ps(vs_arr[b]);
                        float * dst_b = VKQ32_grp[b];
                        for (int d = 0; d < 512; d += 16) {
                            const __m512 vv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(v_f16 + d)));
                            _mm512_storeu_ps(dst_b + d, _mm512_fmadd_ps(vv, vvs, _mm512_mul_ps(vms, _mm512_loadu_ps(dst_b + d))));
                        }
                    }
                }
            }

            for (int b = 0; b < b_cnt; ++b) {
                if (sinks && ic_start == 0) {
                    const uint32_t h = iq2 + b;
                    const float s = ((const float *)((const char *) sinks->data))[h];
                    float ms = 1.0f;
                    float vs = 1.0f;
                    if (s > M_grp[b]) {
                        ms = expf(M_grp[b] - s);
                        M_grp[b] = s;
                        ggml_vec_scale_f32(512, VKQ32_grp[b], ms);
                    } else {
                        vs = expf(s - M_grp[b]);
                    }
                    S_grp[b] = S_grp[b] * ms + vs;
                }
                const float S_inv = S_grp[b] == 0.0f ? 0.0f : 1.0f / S_grp[b];
                ggml_vec_scale_f32(512, VKQ32_grp[b], S_inv);
                memcpy((char *) dst->data + ((iq2 + b) + iq1*ne1)*nb1, VKQ32_grp[b], nb1);
            }

            ir += b_cnt;
        }
        return;
    }
#endif

    for (int ir = ir0; ir < ir1; ++ir) {
        // q indices
        const int iq3 = ir/(neq2*neq1);
        const int iq2 = (ir - iq3*neq2*neq1)/neq1;
        const int iq1 = (ir - iq3*neq2*neq1 - iq2*neq1);

        const uint32_t h = iq2; // head index
        const float slope = (max_bias > 0.0f) ? h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1) : 1.0f;

        float S = 0.0f;      // sum
        float M = -INFINITY; // maximum KQ value

        float       * VKQ32 = (float       *) params->wdata + ith*(1*DK + 2*DV + CACHE_LINE_SIZE_F32); // FP32 VKQ accumulator
        float       * V32   =                 (VKQ32 + 1*DV); // (temporary) FP32 V buffer
        ggml_fp16_t * Q_q   = (ggml_fp16_t *) (VKQ32 + 2*DV); // (temporary) buffer for Q converted to quantized/FP16

        memset(VKQ32, 0, DV*sizeof(float));

        const ggml_fp16_t * mp = mask ? (ggml_fp16_t *)((char *) mask->data + iq1*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]) : NULL;

        // k indices
        const int ik3 = iq3 / rk3;
        const int ik2 = iq2 / rk2;

        // v indices
        const int iv3 = iq3 / rv3;
        const int iv2 = iq2 / rv2;

        const float * pq = (const float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + iq3*nbq3));
        q_to_vec_dot(pq, Q_q, DK);

        const int32_t * rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + iq3*kv_rows->nb[1]) : nullptr;

        // bias rows of this query and head, queries of all streams are flattened
        static thread_local std::vector<float> tl_bias_row;
        if (mc_fa_bias_lazy(bias) && tl_bias_row.size() < (size_t) bias->ne[0]) {
            tl_bias_row.resize(bias->ne[0]);
        }
        const float   * bias_row = bias      ? mc_fa_bias_row(bias, iq3*neq1 + iq1, iq2, tl_bias_row.data()) : nullptr;
        const int32_t * bins     = bias_idxs ? (const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1)*bias_idxs->nb[1]) : nullptr;

        // online softmax / attention
        // loop over n_kv and n_head_kv
        // ref: https://arxiv.org/pdf/2112.05682.pdf
        const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : nek1;
        const int64_t cur_pos   = (N == 1) ? (n_kv_cols - 1) : (n_kv_cols - N + iq1);

        for (int64_t ic = ic_start; ic < ic_end; ++ic) {
#if defined(__AVX2__) || defined(__AVX512F__)
            const bool is_dsv4_mla = (k->data == v->data) || (k->op == GGML_OP_CONCAT);
            const int64_t eff_aw = is_dsv4_mla ? 0 : ((l3_cfg.shm_ptr && l3_cfg.shm_ptr->magic == 0x4D4F4443u) ? l3_cfg.shm_ptr->attn_window : l3_cfg.attn_window);
            const int64_t eff_as = (l3_cfg.shm_ptr && l3_cfg.shm_ptr->magic == 0x4D4F4443u) ? l3_cfg.shm_ptr->attn_sinks  : l3_cfg.attn_sinks;
            const int64_t eff_st = (l3_cfg.shm_ptr && l3_cfg.shm_ptr->magic == 0x4D4F4443u) ? l3_cfg.shm_ptr->swa_stride  : l3_cfg.swa_stride;
            if (eff_aw > 0 && cur_pos > eff_aw) {
                const int lid = (eff_st > 1) ? parse_tensor_layer_id(k) : 0;
                const bool is_global_anchor = (eff_st > 1) && (lid < 0 || ((lid + 1) % eff_st == 0));
                if (!is_global_anchor && ic >= eff_as && ic < (cur_pos - eff_aw)) {
                    continue; // Skip out-of-window tokens (SWA or Interleaved SWA)
                }
            }
#endif
            float mv = mp ? GGML_CPU_FP16_TO_FP32(mp[ic]) : 0.0f;
            if (bias_row) {
                GGML_ASSERT(bins[ic] >= 0 && bins[ic] < n_bins);
                mv += bias_row[bins[ic]];
            }
            mv *= slope;
            if (mv == -INFINITY) {
                continue;
            }

            const int64_t ik1 = rows ? rows[ic] : ic;
            if (ik1 < 0) {
                continue;
            }

            float s; // KQ value

#if defined(__AVX2__) || defined(__AVX512F__)
            if (ic + 1 < ic_end) {
                const bool is_sparse_mask = mp && (is_dsv4_mla || (mask && strncmp(mask->name, "kq_mask_qsa", 11) == 0));
                int64_t next_ic = ic + 1;
                if (is_sparse_mask) {
                    int scan_budget = 128;
                    while (next_ic < ic_end && scan_budget-- > 0 && GGML_CPU_FP16_TO_FP32(mp[next_ic]) == -INFINITY) {
                        ++next_ic;
                    }
                } else {
                    next_ic = (ic + 4 < ic_end) ? (ic + 4) : (ic + 1);
                }
                if (next_ic < ic_end) {
                    const int64_t next_ik1 = rows ? rows[next_ic] : next_ic;
                    if (next_ik1 >= 0) {
                        const char * k_pref = (const char *) k->data + (next_ik1*nbk1 + ik2*nbk2 + ik3*nbk3);
                        const int64_t eff_l3w = (l3_cfg.shm_ptr && l3_cfg.shm_ptr->magic == 0x4D4F4443u) ? l3_cfg.shm_ptr->kv_l3_window : l3_cfg.kv_l3_window;
                        const bool is_nta = (N == 1) && (is_dsv4_mla ? (next_ic >= 512) :
                                            ((l3_cfg.kv_nta_prefix > 0 && next_ic < l3_cfg.kv_nta_prefix) ||
                                             (eff_l3w > 0 && (n_kv_cols - next_ic) > eff_l3w)));
                        if (is_dsv4_mla) {
                            if (is_nta) {
                                _mm_prefetch(k_pref,       _MM_HINT_NTA);
                                _mm_prefetch(k_pref + 64,  _MM_HINT_NTA);
                                _mm_prefetch(k_pref + 128, _MM_HINT_NTA);
                                _mm_prefetch(k_pref + 192, _MM_HINT_NTA);
                            } else {
                                _mm_prefetch(k_pref,       _MM_HINT_T0);
                                _mm_prefetch(k_pref + 64,  _MM_HINT_T0);
                                _mm_prefetch(k_pref + 128, _MM_HINT_T0);
                                _mm_prefetch(k_pref + 192, _MM_HINT_T0);
                            }
                        } else {
                            const char * v_pref = ((const char *) v->data + (next_ik1*nbv1 + iv2*nbv2 + iv3*nbv3));
                            if (is_nta) {
                                _mm_prefetch(k_pref,      _MM_HINT_NTA);
                                _mm_prefetch(k_pref + 64, _MM_HINT_NTA);
                                _mm_prefetch(v_pref,      _MM_HINT_NTA);
                                _mm_prefetch(v_pref + 64, _MM_HINT_NTA);
                            } else {
                                _mm_prefetch(k_pref,      _MM_HINT_T0);
                                _mm_prefetch(k_pref + 64, _MM_HINT_T0);
                                _mm_prefetch(v_pref,      _MM_HINT_T0);
                                _mm_prefetch(v_pref + 64, _MM_HINT_T0);
                            }
                        }
                    }
                }
            }
#endif
            const char * k_data = (const char *) k->data + (ik1*nbk1 + ik2*nbk2 + ik3*nbk3);
            kq_vec_dot(DK, &s, 0, k_data, 0, Q_q, 0, 1);

            s = s*scale; // scale KQ value

            if (logit_softcap != 0.0f) {
                s = logit_softcap*tanhf(s);
            }

            s += mv; // apply mask

            const float Mold = M;

            float ms = 1.0f; // upon new higher max val, scale VKQ and KQ sum with this value
            float vs = 1.0f; // post-softmax KQ value, expf(s - M)

            const char * v_data = ((const char *) v->data + (ik1*nbv1 + iv2*nbv2 + iv3*nbv3));

            if (s > M) {
                // s is new maximum, ms < 1.0f, vs == expf(s - s) == 1.0f
                M = s;
                ms = expf(Mold - M);

                // V = V*expf(Mold - M)
                ggml_vec_scale_f32(DV, VKQ32, ms);
            } else {
                // no new maximum, ms == 1.0f, vs != 1.0f
                vs = expf(s - M);
            }

            // V += v*expf(s - M)
            if (v->type == GGML_TYPE_F16) {
                ggml_vec_mad_f16_f32(DV, VKQ32, (const ggml_fp16_t *) v_data, vs);
            } else if (v_to_float) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(__AVX512F__)
                if (!fa_avx2_vec_mad_q_f32(v->type, DV, VKQ32, v_data, vs)) {
                    v_to_float(v_data, V32, DV);
                    ggml_vec_mad_f32(DV, VKQ32, V32, vs);
                }
#else
                v_to_float(v_data, V32, DV);
                ggml_vec_mad_f32(DV, VKQ32, V32, vs);
#endif
            } else {
                // V is F32
                ggml_vec_mad_f32(DV, VKQ32, (const float *) v_data, vs);
            }

            S = S*ms + vs; // scale and increment sum with partial sum
        }

        // sinks - apply only on the first kv-chunk
        if (sinks && ic_start == 0) {
            const float s = ((float *)((char *) sinks->data))[h];

            float ms = 1.0f;
            float vs = 1.0f;

            if (s > M) {
                ms = expf(M - s);
                M = s;
                ggml_vec_scale_f32(DV, VKQ32, ms);
            } else {
                vs = expf(s - M);
            }

            S = S*ms + vs;
        }

        if (write_partials) {
            // Write M, S, VKQ to partials for later reduction
            // partials layout: [M, S, VKQ[DV]] per query head
            float * partial = partials + ir * partial_stride;
            partial[0] = M;
            partial[1] = S;
            memcpy(partial + 2, VKQ32, DV * sizeof(float));
        } else {
            // V /= S
            const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
            ggml_vec_scale_f32(DV, VKQ32, S_inv);

            // dst indices
            const int i1 = iq1;
            const int i2 = iq2;
            const int i3 = iq3;

            // permute(0, 2, 1, 3)
            memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + i1*ne1)*nb1, VKQ32, nb1);
        }
    }
}

// GQA-batched single-query decode chunk: loads K, V, and mask once per KV column
// across g_cnt (1..GGML_FA_GQA_MAX) query heads sharing (ik2, ik3).
#if GGML_FA_USE_AVX2
// modchip: MODCHIP_FA_DEC_ORDER=0 numbers the GQA decode FA tasks with the KV chunk fastest; unset or 1: with the KV head
// fastest and the chunk slowest on hosts without AVX-512, 2: everywhere. The tasks of the last chunk, shorter when the
// columns do not split evenly (and often partly masked), then fill the tail of the dynamic schedule, and the heads of a
// chunk read the same token rows at the same time. Same tasks, same partials, same values.
static bool mc_fa_dec_order_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_DEC_ORDER");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}

// modchip: MODCHIP_FA_DEC_VBLOCK=0 accumulates the q8_0 V rows of the GQA decode FA one column at a time; unset or 1: the
// rows of a block of columns at once (fa_avx2_vec_mad_q8_0_gqa_rows) on hosts without AVX-512, 2: everywhere. Same values.
static bool mc_fa_dec_vblock_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_DEC_VBLOCK");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}

// modchip: MODCHIP_FA_DEC_VLOAD=0 keeps the 16-byte load + psrldq per half block in those V rows; unset or 1: each half
// of 8 int8 loaded by its vpmovsxbd on hosts without AVX-512, 2: everywhere. Same values.
static bool mc_fa_dec_vload_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_DEC_VLOAD");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}
#endif

#if GGML_FA_USE_AVX2
static bool mc_fa_exp_ninf_enabled(void);
static bool mc_fa_exact_exp_enabled(void);
static void mc_fa_expf_exact(const float * x, float * y, int n);
#endif

static void ggml_compute_forward_flash_attn_ext_f16_gqa_chunk(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const int64_t iq3,
        const int64_t iq1,
        const int64_t ik2,
        const int64_t h0,
        const int     g_cnt,
        const int64_t ic_start,
        const int64_t ic_end,
        float *       partials_base,
        const int64_t chunk_idx,
        const int64_t n_chunks) {

    (void) params;
    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * k       = dst->src[1];
    const ggml_tensor * v       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK  = nek0;
    const int64_t DV  = nev0;
    const int64_t rk3 = neq3 / nek3;
    const int64_t ik3 = iq3 / rk3;
    const int64_t iv2 = ik2;
    const int64_t iv3 = ik3;

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));
    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const ggml_type         k_vec_dot_type = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    const ggml_from_float_t q_to_vec_dot   = ggml_get_type_traits_cpu(k_vec_dot_type)->from_float;
    const ggml_vec_dot_t    kq_vec_dot     = ggml_get_type_traits_cpu(k->type)->vec_dot;
    const ggml_to_float_t   v_to_float     = ggml_get_type_traits(v->type)->to_float;

    GGML_ASSERT(g_cnt >= 1 && g_cnt <= GGML_FA_GQA_MAX);
    GGML_ASSERT(DK <= 512 && DV <= 512);

    alignas(32) float   VKQ32[GGML_FA_GQA_MAX][512];
    alignas(32) uint8_t Q_q[GGML_FA_GQA_MAX][512 * 4];
    float   V32[512];
    float * VKQ_ptrs[GGML_FA_GQA_MAX];
    const void * Q_ptrs[GGML_FA_GQA_MAX];

    float S[GGML_FA_GQA_MAX];
    float M[GGML_FA_GQA_MAX];
    float slope[GGML_FA_GQA_MAX];
    const ggml_fp16_t * mp[GGML_FA_GQA_MAX];

    bool all_slopes_pos = true;
    for (int g = 0; g < g_cnt; ++g) {
        const uint32_t h = (uint32_t) (h0 + g);
        slope[g] = (max_bias > 0.0f) ? (h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1)) : 1.0f;
        if (!(slope[g] > 0.0f)) {
            all_slopes_pos = false;
        }
        S[g] = 0.0f;
        M[g] = -INFINITY;
        VKQ_ptrs[g] = VKQ32[g];
        memset(VKQ_ptrs[g], 0, (size_t) DV * sizeof(float));

        const float * pq = (const float *) ((const char *) q->data + (iq1*nbq1 + (h0 + g)*nbq2 + iq3*nbq3));
        if (q_to_vec_dot) {
            q_to_vec_dot(pq, Q_q[g], DK);
        } else {
            memcpy(Q_q[g], pq, (size_t) DK * sizeof(float));
        }
        Q_ptrs[g] = Q_q[g];

        mp[g] = mask ? (const ggml_fp16_t *) ((const char *) mask->data + iq1*mask->nb[1] + ((h0 + g)%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]) : nullptr;
    }
    (void) all_slopes_pos;

    const int32_t * rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + iq3*kv_rows->nb[1]) : nullptr;

    // indexed bias, as in the one-chunk path: the mask value becomes (mask + bias[bins[ic]]) * slope
    const int32_t * bins   = nullptr;
    const int64_t   n_bins = bias ? bias->ne[0] : 0;
    const float *   brow[GGML_FA_GQA_MAX] = {};
    static thread_local std::vector<float> tl_bias_rows;
    if (bias) {
        bins = (const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1)*bias_idxs->nb[1]);
        if (mc_fa_bias_lazy(bias) && tl_bias_rows.size() < (size_t) (GGML_FA_GQA_MAX * n_bins)) {
            tl_bias_rows.resize(GGML_FA_GQA_MAX * n_bins);
        }
        for (int g = 0; g < g_cnt; ++g) {
            brow[g] = mc_fa_bias_row(bias, iq3*neq1 + iq1, h0 + g, tl_bias_rows.data() + (size_t) g * n_bins);
        }
    }

    const bool mask_shared   = (!mask || mask->ne[2] == 1);
    const ggml_fp16_t * mp0  = mp[0];
    const char * k_head_base = (const char *) k->data + (ik2*nbk2 + ik3*nbk3);
    const char * v_head_base = (const char *) v->data + (iv2*nbv2 + iv3*nbv3);
#if GGML_FA_USE_AVX2
    // modchip: the int8 K and V paths take q8_0, q4_0 and nvfp4 rows (fa_avx2_kv_i8_kind; nvfp4 needs 64 values a block)
    const int  k_i8 = fa_avx2_kv_i8_kind(k->type);
    const int  v_i8 = fa_avx2_kv_i8_kind(v->type);
    const bool k_q8_fast = (k_i8 >= 0 && k_vec_dot_type == GGML_TYPE_Q8_0 && (DK % (k_i8 == 2 ? 64 : QK8_0)) == 0);
    const bool v_q8_rows = (v_i8 >= 0 && (DV % (v_i8 == 2 ? 64 : QK8_0)) == 0 && mc_fa_dec_vblock_enabled());
    const bool v_q8_ld8  = mc_fa_dec_vload_enabled();
    const bool exp_nodn  = mc_fa_exp_ninf_enabled();
    const bool mc_fa_dec_exact = mc_fa_exact_exp_enabled();
#endif

    auto flush_block = [&](const int64_t * ik1_buf, const float (*mv_buf)[GGML_FA_GQA_MAX], const bool (*act_buf)[GGML_FA_GQA_MAX], int cnt) {
        float s_buf[8][GGML_FA_GQA_MAX];
        for (int m = 0; m < cnt; ++m) {
            if (m + 2 < cnt) {
                fa_prefetch_t0(k_head_base + ik1_buf[m + 2]*nbk1);
            }
            const char * k_data = k_head_base + ik1_buf[m]*nbk1;
#if GGML_FA_USE_AVX2
            if (k_q8_fast) {
                fa_avx2_kq_vec_dot_q8_0_gqa(DK, k_data, Q_ptrs, g_cnt, s_buf[m], k_i8);
            } else
#endif
            {
                for (int g = 0; g < g_cnt; ++g) {
                    if (act_buf[m][g]) {
                        kq_vec_dot(DK, &s_buf[m][g], 0, k_data, 0, Q_ptrs[g], 0, 1);
                    }
                }
            }
        }

        float vs_buf[GGML_FA_GQA_MAX][8];
#if GGML_FA_USE_AVX2
        // modchip: see mc_fa_exact_exp_enabled; the scores and maxima of all heads first, the rescale factors in one
        // call, then the steps below for each head (every head has its own M, S and VKQ: same values)
        if (mc_fa_dec_exact) {
            float blk_scores[GGML_FA_GQA_MAX][8];
            float M_new[GGML_FA_GQA_MAX];
            bool  live[GGML_FA_GQA_MAX];
            float rs_arg[GGML_FA_GQA_MAX];
            float rs_ms[GGML_FA_GQA_MAX];
            int   rs_g[GGML_FA_GQA_MAX];
            int   n_rs = 0;
            for (int g = 0; g < g_cnt; ++g) {
                M_new[g] = M[g];
                bool any_g = false;
                for (int m = 0; m < cnt; ++m) {
                    if (!act_buf[m][g]) {
                        blk_scores[g][m] = -INFINITY;
                        continue;
                    }
                    any_g = true;
                    float sg = s_buf[m][g] * scale;
                    if (logit_softcap != 0.0f) {
                        sg = logit_softcap * tanhf(sg);
                    }
                    sg += mv_buf[m][g];
                    blk_scores[g][m] = sg;
                    if (sg > M_new[g]) {
                        M_new[g] = sg;
                    }
                }
                for (int m = cnt; m < 8; ++m) {
                    blk_scores[g][m] = -INFINITY;
                }
                live[g] = any_g && M_new[g] != -INFINITY;
                if (live[g] && M_new[g] > M[g] && S[g] > 0.0f) {
                    rs_arg[n_rs] = M[g] - M_new[g];
                    rs_g[n_rs++] = g;
                }
            }
            if (n_rs > 0) {
                mc_fa_expf_exact(rs_arg, rs_ms, n_rs);
            }
            int i_rs = 0;
            for (int g = 0; g < g_cnt; ++g) {
                if (!live[g]) {
                    for (int m = 0; m < cnt; ++m) {
                        vs_buf[g][m] = 0.0f;
                    }
                    continue;
                }
                if (M_new[g] > M[g]) {
                    if (S[g] > 0.0f) {
                        GGML_ASSERT(i_rs < n_rs && rs_g[i_rs] == g);
                        const float ms = rs_ms[i_rs++];
                        fa_avx2_scale_f32(DV, VKQ_ptrs[g], ms);
                        S[g] *= ms;
                    }
                    M[g] = M_new[g];
                }
                const __m256 vdiff = _mm256_sub_ps(_mm256_loadu_ps(blk_scores[g]), _mm256_set1_ps(M[g]));
                const __m256 vexp  = exp_nodn ? fa_avx2_exp_ps_nodn(vdiff) : fa_avx2_exp_ps(vdiff);
                _mm256_storeu_ps(vs_buf[g], vexp);
                S[g] += fa_avx2_hsum_ps(vexp);
            }
        } else
#endif
        for (int g = 0; g < g_cnt; ++g) {
            float blk_scores[8];
            float M_new = M[g];
            bool  any_g = false;
            for (int m = 0; m < cnt; ++m) {
                if (!act_buf[m][g]) {
                    blk_scores[m] = -INFINITY;
                    continue;
                }
                any_g = true;
                float sg = s_buf[m][g] * scale;
                if (logit_softcap != 0.0f) {
                    sg = logit_softcap * tanhf(sg);
                }
                sg += mv_buf[m][g];
                blk_scores[m] = sg;
                if (sg > M_new) {
                    M_new = sg;
                }
            }
            for (int m = cnt; m < 8; ++m) {
                blk_scores[m] = -INFINITY;
            }
            if (!any_g || M_new == -INFINITY) {
                for (int m = 0; m < cnt; ++m) {
                    vs_buf[g][m] = 0.0f;
                }
                continue;
            }
            if (M_new > M[g]) {
                if (S[g] > 0.0f) {
                    const float ms = expf(M[g] - M_new);
#if GGML_FA_USE_AVX2
                    fa_avx2_scale_f32(DV, VKQ_ptrs[g], ms);
#else
                    ggml_vec_scale_f32(DV, VKQ_ptrs[g], ms);
#endif
                    S[g] *= ms;
                }
                M[g] = M_new;
            }
#if GGML_FA_USE_AVX2
            const __m256 vdiff = _mm256_sub_ps(_mm256_loadu_ps(blk_scores), _mm256_set1_ps(M[g]));
            const __m256 vexp  = exp_nodn ? fa_avx2_exp_ps_nodn(vdiff) : fa_avx2_exp_ps(vdiff);
            _mm256_storeu_ps(vs_buf[g], vexp);
            S[g] += fa_avx2_hsum_ps(vexp);
#else
            float sum_g = 0.0f;
            for (int m = 0; m < cnt; ++m) {
                const float w = act_buf[m][g] ? expf(blk_scores[m] - M[g]) : 0.0f;
                vs_buf[g][m] = w;
                sum_g += w;
            }
            S[g] += sum_g;
#endif
        }

#if GGML_FA_USE_AVX2
        // modchip: see mc_fa_dec_vblock_enabled; the columns with a non-zero weight, in order
        if (v_q8_rows) {
            const char * vrow[8];
            float        vsr[8][GGML_FA_GQA_MAX];
            int          nm = 0;
            for (int m = 0; m < cnt; ++m) {
                bool any_nz = false;
                for (int g = 0; g < g_cnt; ++g) {
                    vsr[nm][g] = vs_buf[g][m];
                    if (vsr[nm][g] != 0.0f) {
                        any_nz = true;
                    }
                }
                if (any_nz) {
                    vrow[nm++] = v_head_base + ik1_buf[m]*nbv1;
                }
            }
            if (nm > 0) {
                fa_avx2_vec_mad_q8_0_gqa_rows(g_cnt, DV, VKQ_ptrs, vrow, vsr, nm, v_q8_ld8, v_i8);
            }
            return;
        }
#endif
        for (int m = 0; m < cnt; ++m) {
            if (m + 2 < cnt) {
                fa_prefetch_t0(v_head_base + ik1_buf[m + 2]*nbv1);
            }
            float vs_m[GGML_FA_GQA_MAX];
            bool  any_nz = false;
            for (int g = 0; g < g_cnt; ++g) {
                vs_m[g] = vs_buf[g][m];
                if (vs_m[g] != 0.0f) {
                    any_nz = true;
                }
            }
            if (!any_nz) {
                continue;
            }

            const char * v_data = v_head_base + ik1_buf[m]*nbv1;
#if GGML_FA_USE_AVX2
            if (!fa_avx2_vec_mad_q_f32_gqa(v->type, DV, g_cnt, VKQ_ptrs, v_data, vs_m))
#endif
            {
                if (v->type == GGML_TYPE_F16) {
                    for (int g = 0; g < g_cnt; ++g) {
                        if (vs_m[g] != 0.0f) {
                            ggml_vec_mad_f16_f32(DV, VKQ_ptrs[g], (const ggml_fp16_t *) v_data, vs_m[g]);
                        }
                    }
                } else if (v_to_float) {
                    v_to_float(v_data, V32, DV);
                    for (int g = 0; g < g_cnt; ++g) {
                        if (vs_m[g] != 0.0f) {
                            ggml_vec_mad_f32(DV, VKQ_ptrs[g], V32, vs_m[g]);
                        }
                    }
                } else {
                    for (int g = 0; g < g_cnt; ++g) {
                        if (vs_m[g] != 0.0f) {
                            ggml_vec_mad_f32(DV, VKQ_ptrs[g], (const float *) v_data, vs_m[g]);
                        }
                    }
                }
            }
        }
    };

    int64_t ik1_buf[8];
    float   mv_buf[8][GGML_FA_GQA_MAX];
    bool    act_buf[8][GGML_FA_GQA_MAX];
    int     blk_cnt = 0;

    auto push_col = [&](int64_t ic) {
        const int64_t ik1 = rows ? rows[ic] : ic;
        if (ik1 < 0) {
            return;
        }

        bool any_active = false;
        if (bins) {
            const int32_t bin = bins[ic];
            GGML_ASSERT(bin >= 0 && bin < n_bins);
            const float m_base = mask_shared && mp0 ? GGML_CPU_FP16_TO_FP32(mp0[ic]) : 0.0f;
            for (int g = 0; g < g_cnt; ++g) {
                float mg = mask_shared ? m_base : (mp[g] ? GGML_CPU_FP16_TO_FP32(mp[g][ic]) : 0.0f);
                mg += brow[g][bin];
                const float m = mg * slope[g];
                mv_buf[blk_cnt][g]  = m;
                act_buf[blk_cnt][g] = (m != -INFINITY);
                any_active |= act_buf[blk_cnt][g];
            }
        } else if (mask_shared) {
            const float m_base = mp0 ? GGML_CPU_FP16_TO_FP32(mp0[ic]) : 0.0f;
            for (int g = 0; g < g_cnt; ++g) {
                const float m = m_base * slope[g];
                mv_buf[blk_cnt][g]  = m;
                act_buf[blk_cnt][g] = (m != -INFINITY);
                any_active |= act_buf[blk_cnt][g];
            }
        } else {
            for (int g = 0; g < g_cnt; ++g) {
                const float m = (mp[g] ? GGML_CPU_FP16_TO_FP32(mp[g][ic]) : 0.0f) * slope[g];
                mv_buf[blk_cnt][g]  = m;
                act_buf[blk_cnt][g] = (m != -INFINITY);
                any_active |= act_buf[blk_cnt][g];
            }
        }
        if (!any_active) {
            return;
        }
        ik1_buf[blk_cnt++] = ik1;
        if (blk_cnt == 8) {
            flush_block(ik1_buf, mv_buf, act_buf, 8);
            blk_cnt = 0;
        }
    };

    int64_t ic = ic_start;
#if GGML_FA_USE_AVX2
    if (mp0 && mask_shared && all_slopes_pos) {
        for (; ic + 8 <= ic_end; ic += 8) {
            if (fa_avx2_mask8_all_neginf_f16(mp0 + ic)) {
                continue;
            }
            if (ic + 16 <= ic_end && !fa_avx2_mask8_all_neginf_f16(mp0 + ic + 8)) {
                const int64_t pf_row = rows ? rows[ic + 8] : (ic + 8);
                if (pf_row >= 0) {
                    fa_prefetch_t0(k_head_base + pf_row*nbk1);
                    fa_prefetch_t0(v_head_base + pf_row*nbv1);
                }
            }
            for (int k_off = 0; k_off < 8; ++k_off) {
                if (mp0[ic + k_off] == (ggml_fp16_t) 0xFC00) {
                    continue;
                }
                push_col(ic + k_off);
            }
        }
    }
#endif
    for (; ic < ic_end; ++ic) {
        if (!mp0 && ic + 8 < ic_end) {
            const int64_t pf_row = rows ? rows[ic + 8] : (ic + 8);
            if (pf_row >= 0) {
                fa_prefetch_t0(k_head_base + pf_row*nbk1);
            }
        }
        push_col(ic);
    }
    if (blk_cnt > 0) {
        flush_block(ik1_buf, mv_buf, act_buf, blk_cnt);
    }

    if (sinks && ic_start == 0) {
        for (int g = 0; g < g_cnt; ++g) {
            const float s = ((const float *)((const char *) sinks->data))[h0 + g];
            float ms = 1.0f;
            float vs = 1.0f;
            if (s > M[g]) {
                ms = expf(M[g] - s);
                M[g] = s;
                ggml_vec_scale_f32(DV, VKQ_ptrs[g], ms);
            } else {
                vs = expf(s - M[g]);
            }
            S[g] = S[g] * ms + vs;
        }
    }

    if (partials_base) {
        const int64_t partial_size = 2 + DV;
        for (int g = 0; g < g_cnt; ++g) {
            float * partial = partials_base + ((iq1*neq2 + h0 + g)*n_chunks + chunk_idx)*partial_size;
            partial[0] = M[g];
            partial[1] = S[g];
            memcpy(partial + 2, VKQ_ptrs[g], (size_t) DV * sizeof(float));
        }
    } else {
        for (int g = 0; g < g_cnt; ++g) {
            const float S_inv = S[g] == 0.0f ? 0.0f : 1.0f / S[g];
            ggml_vec_scale_f32(DV, VKQ_ptrs[g], S_inv);
            const int64_t i2 = h0 + g;
            const int64_t i3 = iq3;
            memcpy((char *) dst->data + (i3*ne2*ne1 + i2 + iq1*ne1)*nb1, VKQ_ptrs[g], nb1);
        }
    }
}

// GQA-aware tiled prefill FlashAttention: shares K_f32 and V32 dequantization + L1 tiles
// across g_cnt (1..scratch_gqa_blk) query heads for the same [iq1, iq1 + tile_rows) query tile.
#if GGML_FA_USE_AVX2
// modchip: in the tiled FA, the KV columns of a tile that the mask hides from every query row of the tile (the QSA
// selection of qwen4exp hides ~20% of them at 7k context, more further on) are neither converted nor multiplied. With
// F32/F16/Q8_0 K and V (whose conversion gives the same floats on every path) and a mask shared by the heads, the
// visible columns are packed compacted, QK is computed on them (simd_gemm micro-kernels: every element is its own FMA
// chain over DK, whatever the other columns and rows) and put back in place, mask, max and softmax run over the whole
// tile row as before, and PV runs on P and V compacted to the visible columns (a column hidden from every row has P = 0,
// and the accumulators start at +0 and never become -0, so the steps skipped only added zeros). When the two halves of
// the tile (32 rows each) see clearly fewer columns than the whole, each half is done on its own columns: every row's
// arithmetic stays the same. Bit-identical. MODCHIP_FA_DEAD_SKIP=0 disables it.
static bool mc_fa_dead_skip_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_DEAD_SKIP");
        return !(e && e[0] != '\0' && atoi(e) == 0);
    }();
    return en;
}

static inline bool mc_fa_dead_skip_type(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_NVFP4 || t == GGML_TYPE_Q4_0;
}

// bit c set: column c < kv_tile of the packed tile mask is not -inf in some row (NaN counts as visible)
static inline uint64_t mc_fa_visible_cols(const float * mask32, int rows, int kv_tile, int stride) {
    uint64_t vis = 0;
    const __m256 ninf = _mm256_set1_ps(-INFINITY);
    for (int g8 = 0; g8 < stride; g8 += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int tq = 0; tq < rows; ++tq) {
            acc = _mm256_or_ps(acc, _mm256_cmp_ps(_mm256_loadu_ps(mask32 + tq*stride + g8), ninf, _CMP_NEQ_UQ));
        }
        vis |= (uint64_t) (unsigned) _mm256_movemask_ps(acc) << g8;
    }
    return kv_tile >= 64 ? vis : vis & ((1ull << kv_tile) - 1);
}
#endif

#if GGML_FA_USE_AVX2
// modchip: MODCHIP_FA_BIAS_PACK=0 keeps the scalar pack of mask + indexed bias in the tiled FA; unset or 1: the AVX2 pack
// on hosts without AVX-512, 2: everywhere. Same values (see fa_avx2_pack_mask_f16_bias).
static bool mc_fa_bias_pack_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_BIAS_PACK");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}
#endif

#if GGML_FA_USE_AVX2
// modchip: MODCHIP_FA_FUSED_SOFTMAX=0 keeps the separate scale, mask add, scalar row max and ggml_vec_soft_max_f32 calls of
// the dense tiled FA; unset or 1: mc_fa_scale_mask_max + mc_fa_soft_max_rows on hosts without AVX-512; 2: everywhere.
static bool mc_fa_fused_softmax_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_FUSED_SOFTMAX");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}

// rows [0, rows) of KQ: KQ*scale, -inf from column kv_tile on, + mask32, and the max of each row, in one pass. The
// product is rounded before the add as in ggml_vec_scale_f32 then ggml_vec_add_f32; the max is the largest value of the
// row, as the scalar loop of ggml_vec_max_f32 finds it (only the sign of a zero max may differ, and every later use of
// the max goes through a subtraction, a comparison or fmaxf, where that sign does not show)
static void mc_fa_scale_mask_max(float * KQ, const float * mask32, int rows, int kv_tile, int kv_tile_sz, float scale,
                                 float * row_max) {
    const __m256  vs   = _mm256_set1_ps(scale);
    const __m256  ninf = _mm256_set1_ps(-INFINITY);
    const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for (int tq = 0; tq < rows; ++tq) {
        float       * r = KQ + (size_t) tq*kv_tile_sz;
        const float * m = mask32 + (size_t) tq*kv_tile_sz;
        __m256 mx = ninf;
        for (int c = 0; c < kv_tile_sz; c += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(r + c), vs);
            __asm__("" : "+x"(v));
            if (c + 8 > kv_tile) {
                const __m256 valid = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(kv_tile - c), lane));
                v = _mm256_blendv_ps(ninf, v, valid);
            }
            const __m256 mv = _mm256_loadu_ps(m + c);
            v = _mm256_blendv_ps(_mm256_add_ps(v, mv), ninf, _mm256_cmp_ps(mv, ninf, _CMP_EQ_OQ));
            _mm256_storeu_ps(r + c, v);
            mx = _mm256_max_ps(mx, v);
        }
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        row_max[tq] = _mm_cvtss_f32(h);
    }
}

// modchip: MODCHIP_FA_EXP_NINF=0 keeps ggml_v_expf and one horizontal sum per row in mc_fa_soft_max_rows; unset or 1:
// mc_fa_v_expf_ninf and the sums of 4 rows together on hosts without AVX-512; 2: everywhere. Same values.
static bool mc_fa_exp_ninf_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_EXP_NINF");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}

// ggml_v_expf with the -inf lanes (masked columns) as +0 without the slow path. ggml_v_expf takes the slow path for a
// vector with any |n| > 126 lane. There a -inf lane gives s1*s1 = 2^-250, rounded to +0: an underflow, which costs a
// microcode assist on the E-cores. A lane with |n| <= 126 gives fma(k, j, k), the fast path value (finite j and k). A
// vector with a NaN lane or a finite lane with |n| > 126 still goes to ggml_v_expf.
inline static __m256 mc_fa_v_expf_ninf(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f),
                                      _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256 ninf = _mm256_cmp_ps(x, _mm256_set1_ps(-INFINITY), _CMP_EQ_OQ);
    const __m256 big  = _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(126), _CMP_NLE_UQ);
    if (_mm256_movemask_ps(_mm256_andnot_ps(ninf, big))) {
        return ggml_v_expf(x);
    }
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b,
                                                                     _mm256_set1_ps(0x1.573e2ep-5f)), u,
                                                     _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b,
                                                                     _mm256_set1_ps(0x1.fffdb6p-2f))),
                                     u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    return _mm256_andnot_ps(ninf, _mm256_fmadd_ps(j, k, k));
}

// x[r][i] = exp(x[r][i] - mx[r]) and sum[r] of them, R rows at a time, with the operations and order of
// ggml_vec_soft_max_f32 (n a multiple of 8). NINF: mc_fa_v_expf_ninf, and with R = 4 the last two steps of the 4
// horizontal sums together: the same adds with the same operand order ((p0 + p2) + (p1 + p3) of p = hi + lo)
template <int R, bool NINF>
static inline void mc_fa_soft_max_rows(float * const * x, const float * mx, ggml_float * sum, int n) {
    __m256 vm[R];
    for (int r = 0; r < R; ++r) {
        vm[r]  = _mm256_set1_ps(mx[r]);
        sum[r] = 0;
    }
    if constexpr (NINF && R == 4) {
        __m256d s4 = _mm256_setzero_pd();
        for (int i = 0; i < n; i += 8) {
            __m128 p[4];
            for (int r = 0; r < 4; ++r) {
                const __m256 val = mc_fa_v_expf_ninf(_mm256_sub_ps(_mm256_loadu_ps(x[r] + i), vm[r]));
                _mm256_storeu_ps(x[r] + i, val);
                p[r] = _mm_add_ps(_mm256_extractf128_ps(val, 1), _mm256_castps256_ps128(val));
            }
            const __m128 t = _mm_add_ps(_mm_castpd_ps(_mm_unpacklo_pd(_mm_castps_pd(p[0]), _mm_castps_pd(p[1]))),
                                        _mm_castpd_ps(_mm_unpackhi_pd(_mm_castps_pd(p[0]), _mm_castps_pd(p[1]))));
            const __m128 u = _mm_add_ps(_mm_castpd_ps(_mm_unpacklo_pd(_mm_castps_pd(p[2]), _mm_castps_pd(p[3]))),
                                        _mm_castpd_ps(_mm_unpackhi_pd(_mm_castps_pd(p[2]), _mm_castps_pd(p[3]))));
            const __m128 w = _mm_add_ps(_mm_shuffle_ps(t, u, _MM_SHUFFLE(2, 0, 2, 0)),
                                        _mm_shuffle_ps(t, u, _MM_SHUFFLE(3, 1, 3, 1)));
            s4 = _mm256_add_pd(s4, _mm256_cvtps_pd(w));
        }
        _mm256_storeu_pd(sum, s4);
        return;
    }
    for (int i = 0; i < n; i += 8) {
        for (int r = 0; r < R; ++r) {
            const __m256 a   = _mm256_sub_ps(_mm256_loadu_ps(x[r] + i), vm[r]);
            const __m256 val = NINF ? mc_fa_v_expf_ninf(a) : ggml_v_expf(a);
            _mm256_storeu_ps(x[r] + i, val);
            __m128 val2 = _mm_add_ps(_mm256_extractf128_ps(val, 1), _mm256_castps256_ps128(val));
            val2 = _mm_add_ps(val2, _mm_movehl_ps(val2, val2));
            val2 = _mm_add_ss(val2, _mm_movehdup_ps(val2));
            sum[r] += (ggml_float) _mm_cvtss_f32(val2);
        }
    }
}

// the rows act[0..n_act) of KQ: exp against M and S += the sum, as S[tq] += ggml_vec_soft_max_f32(...)
template <bool NINF>
static void mc_fa_soft_max_tile_t(float * KQ, int kv_tile_sz, const int * act, int n_act, const float * M, float * S) {
    int i = 0;
    for (; i + 4 <= n_act; i += 4) {
        float * x[4]  = { KQ + (size_t) act[i]*kv_tile_sz, KQ + (size_t) act[i + 1]*kv_tile_sz,
                          KQ + (size_t) act[i + 2]*kv_tile_sz, KQ + (size_t) act[i + 3]*kv_tile_sz };
        const float mx[4] = { M[act[i]], M[act[i + 1]], M[act[i + 2]], M[act[i + 3]] };
        ggml_float sum[4];
        mc_fa_soft_max_rows<4, NINF>(x, mx, sum, kv_tile_sz);
        for (int r = 0; r < 4; ++r) {
            S[act[i + r]] += sum[r];
        }
    }
    for (; i < n_act; ++i) {
        float * x[1] = { KQ + (size_t) act[i]*kv_tile_sz };
        const float mx[1] = { M[act[i]] };
        ggml_float sum[1];
        mc_fa_soft_max_rows<1, NINF>(x, mx, sum, kv_tile_sz);
        S[act[i]] += sum[0];
    }
}

static void mc_fa_soft_max_tile(float * KQ, int kv_tile_sz, const int * act, int n_act, const float * M, float * S) {
    if (mc_fa_exp_ninf_enabled()) {
        mc_fa_soft_max_tile_t<true>(KQ, kv_tile_sz, act, n_act, M, S);
    } else {
        mc_fa_soft_max_tile_t<false>(KQ, kv_tile_sz, act, n_act, M, S);
    }
}

// modchip: MODCHIP_FA_EXACT_EXP=0 calls the library expf for the rescale and sink factors of the tiled FA, one row at a
// time; unset or 1: mc_fa_expf_exact over the rows of a tile, on hosts without AVX-512 and only with the C runtime it
// was checked against (mingw-w64 on msvcrt); 2: everywhere.
static bool mc_fa_exact_exp_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_EXACT_EXP");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
#if defined(__MINGW32__) && !defined(_UCRT)
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
#else
        return v == 2;
#endif
    }();
    return en;
}

// expf over an array, the same float as the library expf for every input (as mc_expf_exact_avx2 in
// tools/server/server-common.cpp). That expf (mingw-w64 on msvcrt) is correctly rounded: here exp is computed in double
// (2^k times a degree-13 polynomial on |r| <= ln2/2) and rounded once to float. A lane whose double result lies within
// 2^-46 (relative) of a float rounding midpoint, or whose input is outside [-104, 0], takes the library expf. Compared
// with expf on every float in [-104, 0] when built with the flags of this file: no difference.
static void mc_fa_expf_exact(const float * x, float * y, int n) {
    const __m256d log2e = _mm256_set1_pd(1.4426950408889634);
    const __m256d ln2hi = _mm256_set1_pd(6.93147180369123816490e-01);
    const __m256d ln2lo = _mm256_set1_pd(1.90821492927058770002e-10);
    const double  c[14] = { 1.0, 1.0, 1.0/2, 1.0/6, 1.0/24, 1.0/120, 1.0/720, 1.0/5040, 1.0/40320, 1.0/362880,
                            1.0/3628800, 1.0/39916800, 1.0/479001600, 1.0/6227020800.0 };
    const __m128  lo    = _mm_set1_ps(-104.0f);
    const __m128  hi    = _mm_set1_ps(0.0f);
    const __m256d tol   = _mm256_set1_pd(0x1p-46);
    const __m256d sign  = _mm256_set1_pd(-0.0);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128  xf = _mm_loadu_ps(x + i);
        const int     ok = _mm_movemask_ps(_mm_and_ps(_mm_cmpge_ps(xf, lo), _mm_cmple_ps(xf, hi)));
        const __m256d xd = _mm256_cvtps_pd(xf);
        const __m256d k  = _mm256_round_pd(_mm256_mul_pd(xd, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256d r = _mm256_fnmadd_pd(k, ln2hi, xd);
        r = _mm256_fnmadd_pd(k, ln2lo, r);
        __m256d p = _mm256_set1_pd(c[13]);
        for (int j = 12; j >= 0; --j) {
            p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(c[j]));
        }
        // 2^k with k in [-151, 0]: a normal double
        const __m256i ki = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k));
        const __m256d sc = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(ki, _mm256_set1_epi64x(1023)), 52));
        const __m256d d  = _mm256_mul_pd(p, sc);
        const __m128  f  = _mm256_cvtpd_ps(d);
        // the float midpoints next to f: (f + next)/2 and (f + prev)/2 are exact in double
        const __m128i fb = _mm_castps_si128(f);
        const __m256d fd = _mm256_cvtps_pd(f);
        const __m256d up = _mm256_cvtps_pd(_mm_castsi128_ps(_mm_add_epi32(fb, _mm_set1_epi32(1))));
        const __m256d dn = _mm256_cvtps_pd(_mm_castsi128_ps(_mm_sub_epi32(fb, _mm_set1_epi32(1))));
        const __m256d mu = _mm256_mul_pd(_mm256_add_pd(fd, up), _mm256_set1_pd(0.5));
        const __m256d md = _mm256_mul_pd(_mm256_add_pd(fd, dn), _mm256_set1_pd(0.5));
        const __m256d lim = _mm256_mul_pd(tol, _mm256_andnot_pd(sign, d));
        const __m256d nu = _mm256_cmp_pd(_mm256_andnot_pd(sign, _mm256_sub_pd(d, mu)), lim, _CMP_LE_OQ);
        const __m256d nd = _mm256_cmp_pd(_mm256_andnot_pd(sign, _mm256_sub_pd(d, md)), lim, _CMP_LE_OQ);
        const int mid_hit = _mm256_movemask_pd(_mm256_or_pd(nu, nd));
        // f == 0 (dn would wrap to -0 - 1 ulp): leave it to expf as well
        const int zero = _mm_movemask_ps(_mm_cmpeq_ps(f, _mm_setzero_ps()));
        _mm_storeu_ps(y + i, f);
        int slow = (~ok | mid_hit | zero) & 0xF;
        while (slow) {
            const int j = __builtin_ctz((unsigned) slow);
            slow &= slow - 1;
            y[i + j] = expf(x[i + j]);
        }
    }
    for (; i < n; ++i) {
        y[i] = expf(x[i]);
    }
}
#endif

#if GGML_FA_USE_AVX2
// modchip: MODCHIP_FA_BIAS_RUNS=0 gathers every bias bin in fa_avx2_pack_mask_f16_bias; unset or 1: runs of bins as a load
// or a broadcast on hosts without AVX-512, 2: everywhere. Same values.
static bool mc_fa_bias_runs_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_BIAS_RUNS");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}
#endif

// modchip: MODCHIP_FA_TILE_ROWS=0 keeps QK and PV of the dense tiled FA on all GGML_FA_TILE_Q rows; unset or 1: only the
// tile_rows valid rows (the last query tile of a ubatch is short), with the last rows % GEMM_RM as one block instead of
// one row at a time, on hosts without AVX-512; 2: everywhere. Each element keeps its FMA sequence, same values.
static bool mc_fa_tile_rows_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_TILE_ROWS");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && GGML_FA_USE_AVX2 && !ggml_cpu_has_avx512());
    }();
    return en;
}

#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v)
// RM rows of simd_gemm (the same micro-kernels)
template <int RM>
static void mc_simd_gemm_block(float * GGML_RESTRICT C, const float * GGML_RESTRICT A, const float * GGML_RESTRICT B,
                               int K, int N) {
    static constexpr int KN = GGML_F32_EPR;
    int64_t jj = 0;
    for (; jj + GEMM_RN * KN <= N; jj += GEMM_RN * KN) {
        simd_gemm_ukernel<RM, GEMM_RN>(C + jj, A, B + jj, K, N);
    }
    for (; jj + KN <= N; jj += KN) {
        simd_gemm_ukernel<RM, 1>(C + jj, A, B + jj, K, N);
    }
    if (jj < N) {
        simd_gemm_ukernel_tail<RM>(C + jj, A, B + jj, K, N, N - jj);
    }
}

// simd_gemm with the last M % GEMM_RM rows in one block
static void mc_simd_gemm_rows(float * GGML_RESTRICT C, const float * GGML_RESTRICT A, const float * GGML_RESTRICT B,
                              int M, int K, int N) {
    const int full = M - M % GEMM_RM;
    if (full > 0) {
        simd_gemm(C, A, B, full, K, N);
    }
    C += (size_t) full * N;
    A += (size_t) full * K;
    switch (M - full) {
        case 0: break;
        case 1: mc_simd_gemm_block<1>(C, A, B, K, N); break;
        case 2: mc_simd_gemm_block<2>(C, A, B, K, N); break;
        case 3: mc_simd_gemm_block<3>(C, A, B, K, N); break;
        case 4: mc_simd_gemm_block<4>(C, A, B, K, N); break;
        case 5: mc_simd_gemm_block<5>(C, A, B, K, N); break;
        default: simd_gemm(C, A, B, M - full, K, N); break;
    }
}
#else
static void mc_simd_gemm_rows(float * GGML_RESTRICT C, const float * GGML_RESTRICT A, const float * GGML_RESTRICT B,
                              int M, int K, int N) {
    simd_gemm(C, A, B, M, K, N);
}
#endif

static void ggml_compute_forward_flash_attn_ext_tiled(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const int64_t iq3,
        const int64_t ik2,
        const int64_t iv2,
        const int64_t h0,
        const int     g_cnt,
        const int64_t iq1,
        const int     tile_rows,
        const int64_t scratch_gqa_blk) {
    const ggml_tensor * q       = dst->src[0];
    const ggml_tensor * k       = dst->src[1];
    const ggml_tensor * v       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;

    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));
    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);
    GGML_ASSERT(neq1 == N);
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);
    GGML_ASSERT(g_cnt >= 1 && g_cnt <= scratch_gqa_blk && scratch_gqa_blk <= GGML_FA_GQA_MAX);

    const ggml_type k_type = k->type;
    const ggml_type v_type = v->type;
    ggml_to_float_t const k_to_float = ggml_get_type_traits(k_type)->to_float;
    ggml_to_float_t const v_to_float = ggml_get_type_traits(v_type)->to_float;
    if (k_type != GGML_TYPE_F16 && k_type != GGML_TYPE_F32) {
        GGML_ASSERT(k_to_float != nullptr);
    }
    if (v_type != GGML_TYPE_F16 && v_type != GGML_TYPE_F32) {
        GGML_ASSERT(v_to_float != nullptr);
    }

    const int64_t rk3 = neq3 / nek3;
    const int64_t rv3 = neq3 / nev3;
    const int64_t ik3 = iq3 / rk3;
    const int64_t iv3 = iq3 / rv3;

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;

    memcpy(&scale,         (float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (float *) dst->op_params + 2, sizeof(float));

    if (logit_softcap != 0) {
        scale /= logit_softcap;
    }

    const uint32_t n_head      = neq2;
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    const int ith = params->ith;

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;
    static constexpr int KV_TILE_SZ = ggml_fa_tile_config::KV;

    // with kv_rows the loop runs over the mask columns and reads K/V rows through kv_rows
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : nek1;

    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];
    const int64_t n_bins = bias ? bias->ne[0] : 0;

    // modchip: lazy bias rows of the tile, [g][tq][n_bins] (see mc_fa_bias_row)
    static thread_local std::vector<float> tl_tile_bias;
    const bool bias_lazy = mc_fa_bias_lazy(bias);
    if (bias_lazy) {
        if (tl_tile_bias.size() < (size_t) (g_cnt * Q_TILE_SZ * n_bins)) {
            tl_tile_bias.resize(g_cnt * Q_TILE_SZ * n_bins);
        }
        // only the bins the row reads: its distance bins and the pad bin
        for (int tq = 0; tq < tile_rows; ++tq) {
            int64_t lo, hi;
            mc_fa_bins_range((const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1 + tq)*bias_idxs->nb[1]),
                             bias_idxs->ne[0], (int32_t) (n_bins - 1), &lo, &hi);
            for (int g = 0; g < g_cnt; ++g) {
                mc_fa_bias_row(bias, iq3*neq1 + iq1 + tq, h0 + g, tl_tile_bias.data() + ((size_t) g*Q_TILE_SZ + tq)*n_bins,
                               lo, hi);
            }
        }
    }

    // padding rows are masked, read row 0 for them
    const int32_t * rows = kv_rows ? (const int32_t *) ((const char *) kv_rows->data + iq3*kv_rows->nb[1]) : nullptr;
    auto kv_row = [rows](int64_t i) -> int64_t { return rows ? std::max<int32_t>(rows[i], 0) : i; };

    GGML_ASSERT(tile_rows > 0 && tile_rows <= Q_TILE_SZ && iq1 + tile_rows <= neq1);

    float S[GGML_FA_GQA_MAX][Q_TILE_SZ];
    float M[GGML_FA_GQA_MAX][Q_TILE_SZ];
    float slope[GGML_FA_GQA_MAX];
    bool all_slopes_pos = true;
    for (int g = 0; g < g_cnt; ++g) {
        const uint32_t h = (uint32_t) (h0 + g);
        slope[g] = (max_bias > 0.0f) ? (h < n_head_log2 ? powf(m0, h + 1) : powf(m1, 2*(h - n_head_log2) + 1)) : 1.0f;
        if (!(slope[g] > 0.0f)) {
            all_slopes_pos = false;
        }
        for (int i = 0; i < Q_TILE_SZ; ++i) {
            S[g][i] = 0.0f;
            M[g][i] = -INFINITY;
        }
    }
    (void) all_slopes_pos;

    const size_t per_thread = ggml_fa_tiled_scratch_floats(scratch_gqa_blk, DK, DV, CACHE_LINE_SIZE_F32);
    float * base    = (float *) params->wdata + (size_t) ith * per_thread;
    float * Q_all   = base;
    float * KQ_all  = Q_all   + (size_t) g_cnt * Q_TILE_SZ * DK;
    float * mask32  = KQ_all  + (size_t) g_cnt * Q_TILE_SZ * KV_TILE_SZ;
    float * VKQ_all = mask32  + Q_TILE_SZ * KV_TILE_SZ;
    float * V32     = VKQ_all + (size_t) g_cnt * Q_TILE_SZ * DV;
    float * K_f32   = V32     + KV_TILE_SZ * DV;
    float * k_tmp   = K_f32   + KV_TILE_SZ * DK;

    memset(mask32, 0, tile_rows * KV_TILE_SZ * sizeof(float));
    memset(K_f32,  0, DK * KV_TILE_SZ * sizeof(float));
    memset(V32,    0, KV_TILE_SZ * DV * sizeof(float));

    for (int g = 0; g < g_cnt; ++g) {
        float * Q_f32 = Q_all + (size_t) g * Q_TILE_SZ * DK;
        float * VKQ32 = VKQ_all + (size_t) g * Q_TILE_SZ * DV;
        memset(VKQ32, 0, tile_rows * DV * sizeof(float));
        for (int tq = 0; tq < tile_rows; ++tq) {
            const float * pq = (const float *) ((char *) q->data + ((iq1 + tq)*nbq1 + (h0 + g)*nbq2 + iq3*nbq3));
            memcpy(Q_f32 + tq * DK, pq, DK * sizeof(float));
        }
        for (int tq = tile_rows; tq < Q_TILE_SZ; ++tq) {
            memset(Q_f32 + tq * DK, 0, DK * sizeof(float));
        }
    }

#if GGML_FA_USE_AVX2
    const bool dead_skip = logit_softcap == 0.0f && mc_fa_dead_skip_type(k_type) && mc_fa_dead_skip_type(v_type) &&
                           mc_fa_dead_skip_enabled();
#endif
    const bool mask_shared_geom = (mask && mask->ne[2] == 1);
    const bool mask_shared_val  = (mask_shared_geom && !bias && (max_bias == 0.0f || g_cnt == 1));
    const bool tile_rows_only   = mc_fa_tile_rows_enabled();
#if GGML_FA_USE_AVX2
    static_assert(KV_TILE_SZ % 8 == 0, "mc_fa_scale_mask_max needs whole vectors");
    const bool fused_softmax    = mask && logit_softcap == 0.0f && mc_fa_fused_softmax_enabled();
    const bool exact_exp        = mc_fa_exact_exp_enabled();
#endif
    const char * k_head_base = (const char *) k->data + ik2*nbk2 + ik3*nbk3;
    const char * v_head_base = (const char *) v->data + iv2*nbv2 + iv3*nbv3;

    auto pack_mask_tile = [&](int iq2, float head_slope, int64_t ic, int kv_tile, bool & has_neg_inf) -> bool {
        const float * lazy_rows = bias_lazy ? tl_tile_bias.data() + (size_t) (iq2 - h0)*Q_TILE_SZ*n_bins : nullptr;
#if GGML_FA_USE_AVX2
        if (head_slope > 0.0f && !bias) {
            fa_avx2_pack_mask_f16(mask, (int) iq1, iq2, (int) iq3, tile_rows, ic, kv_tile, KV_TILE_SZ, head_slope, mask32);
            has_neg_inf = true;
            return false;
        }
        if (bias && bias_idxs && mc_fa_bias_pack_enabled()) {
            has_neg_inf = true;
            return fa_avx2_pack_mask_f16_bias(mask, bias, bias_idxs, neq1, (int) iq1, iq2, (int) iq3, tile_rows, ic, kv_tile,
                                              KV_TILE_SZ, head_slope, mask32, lazy_rows, mc_fa_bias_runs_enabled());
        }
#endif
        bool can_skip = true;
        has_neg_inf = (kv_tile < KV_TILE_SZ);
        for (int tq = 0; tq < tile_rows; ++tq) {
            const ggml_fp16_t * mp_row = (const ggml_fp16_t *)((const char *) mask->data + (iq1 + tq)*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]);
            const float   * bias_row = !bias     ? nullptr : lazy_rows ? lazy_rows + (size_t) tq*n_bins :
                                       (const float   *) ((const char *) bias->data      + (iq3*neq1 + iq1 + tq)*bias->nb[2] + iq2*bias->nb[1]);
            const int32_t * bins     = bias_idxs ? (const int32_t *) ((const char *) bias_idxs->data + (iq3*neq1 + iq1 + tq)*bias_idxs->nb[1]) : nullptr;
            for (int tk = 0; tk < kv_tile; ++tk) {
                float m = GGML_CPU_FP16_TO_FP32(mp_row[ic + tk]);
                if (bias_row) {
                    GGML_ASSERT(bins[ic + tk] >= 0 && bins[ic + tk] < n_bins);
                    m += bias_row[bins[ic + tk]];
                }
                mask32[tq * KV_TILE_SZ + tk] = head_slope * m;
                if (mask32[tq * KV_TILE_SZ + tk] != -INFINITY) {
                    can_skip = false;
                } else {
                    has_neg_inf = true;
                }
            }
            for (int tk = kv_tile; tk < KV_TILE_SZ; ++tk) {
                mask32[tq * KV_TILE_SZ + tk] = -INFINITY;
            }
        }
        return can_skip;
    };

    for (int64_t ic = 0; ic < n_kv_cols; ic += KV_TILE_SZ) {
        const int kv_tile = (int)std::min((int64_t)KV_TILE_SZ, n_kv_cols - ic);

        if (mask_shared_geom && all_slopes_pos) {
#if GGML_FA_USE_AVX2
            if (fa_avx2_mask_all_neginf_f16(mask, (int) iq1, (int) h0, (int) iq3, tile_rows, ic, kv_tile)) {
                continue;
            }
#endif
        }

        bool shared_mask_ready = false;
        bool has_neg_inf = (kv_tile < KV_TILE_SZ);
        if (mask && mask_shared_val) {
            if (pack_mask_tile((int) h0, slope[0], ic, kv_tile, has_neg_inf)) {
                continue;
            }
            shared_mask_ready = true;
        }

#if GGML_FA_USE_AVX2
        // modchip: the tile on its visible columns only (see mc_fa_dead_skip_enabled)
        if (shared_mask_ready && dead_skip) {
            const uint64_t vis = mc_fa_visible_cols(mask32, tile_rows, kv_tile, KV_TILE_SZ);
            if (vis == 0) {
                continue;
            }
            if (vis != ~0ull) {
                // rows [r0, r1) on the columns of rv
                auto sparse_rows = [&](int r0, int r1, uint64_t rv) {
                    int vis_idx[KV_TILE_SZ];
                    int n_vis = 0;
                    for (int tk = 0; tk < kv_tile; ++tk) {
                        if ((rv >> tk) & 1ull) {
                            vis_idx[n_vis++] = tk;
                        }
                    }
                    if (n_vis == 0) {
                        return;
                    }
                    const int n_vis8 = (n_vis + 7) & ~7;

                    // K: column a of K_f32 is cell vis_idx[a], zeros up to a multiple of 8
                    int a = 0;
                    for (; a + 8 <= n_vis; a += 8) {
                        const char * k_ptrs[8];
                        for (int p = 0; p < 8; ++p) {
                            k_ptrs[p] = k_head_base + kv_row(ic + vis_idx[a + p])*nbk1;
                        }
                        if (!fa_avx2_pack_k_8rows(k_type, k_ptrs, K_f32 + a, DK, KV_TILE_SZ)) {
                            break;
                        }
                    }
                    for (; a < n_vis; ++a) {
                        const char * k_data = k_head_base + kv_row(ic + vis_idx[a])*nbk1;
                        if (k_type == GGML_TYPE_F16) {
                            const ggml_fp16_t * k_f16 = (const ggml_fp16_t *)k_data;
                            for (int64_t dk = 0; dk < DK; ++dk) {
                                K_f32[dk * KV_TILE_SZ + a] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
                            }
                        } else if (k_type == GGML_TYPE_F32) {
                            const float * k_f32_src = (const float *)k_data;
                            for (int64_t dk = 0; dk < DK; ++dk) {
                                K_f32[dk * KV_TILE_SZ + a] = k_f32_src[dk];
                            }
                        } else {
                            if (!fa_avx2_dequant_row(k_type, k_data, k_tmp, DK)) {
                                k_to_float(k_data, k_tmp, DK);
                            }
                            for (int64_t dk = 0; dk < DK; ++dk) {
                                K_f32[dk * KV_TILE_SZ + a] = k_tmp[dk];
                            }
                        }
                    }
                    if (n_vis8 > n_vis) {
                        for (int64_t dk = 0; dk < DK; ++dk) {
                            memset(K_f32 + dk * KV_TILE_SZ + n_vis, 0, (n_vis8 - n_vis) * sizeof(float));
                        }
                    }

                    bool rskip[GGML_FA_GQA_MAX][Q_TILE_SZ];
                    bool ractive[GGML_FA_GQA_MAX] = {};
                    bool any_active = false;
                    for (int g = 0; g < g_cnt; ++g) {
                        float * Q_f32 = Q_all + (size_t) g * Q_TILE_SZ * DK;
                        float * KQ    = KQ_all + (size_t) g * Q_TILE_SZ * KV_TILE_SZ;
                        float * KQr   = KQ + (size_t) r0 * KV_TILE_SZ;
                        const int nr  = r1 - r0;

                        // QK on the compacted columns with the simd_gemm micro-kernels
                        memset(KQr, 0, (size_t) nr * KV_TILE_SZ * sizeof(float));
                        int pg = 0;
                        for (; pg + 16 <= n_vis8; pg += 16) {
                            int64_t ii = r0;
                            for (; ii + GEMM_RM <= r1; ii += GEMM_RM) {
                                simd_gemm_ukernel<GEMM_RM, 2>(KQ + ii*KV_TILE_SZ + pg, Q_f32 + ii*DK, K_f32 + pg, DK, KV_TILE_SZ);
                            }
                            for (; ii < r1; ++ii) {
                                simd_gemm_ukernel<1, 2>(KQ + ii*KV_TILE_SZ + pg, Q_f32 + ii*DK, K_f32 + pg, DK, KV_TILE_SZ);
                            }
                        }
                        if (pg < n_vis8) {
                            int64_t ii = r0;
                            for (; ii + GEMM_RM <= r1; ii += GEMM_RM) {
                                simd_gemm_ukernel<GEMM_RM, 1>(KQ + ii*KV_TILE_SZ + pg, Q_f32 + ii*DK, K_f32 + pg, DK, KV_TILE_SZ);
                            }
                            for (; ii < r1; ++ii) {
                                simd_gemm_ukernel<1, 1>(KQ + ii*KV_TILE_SZ + pg, Q_f32 + ii*DK, K_f32 + pg, DK, KV_TILE_SZ);
                            }
                        }
                        // back to the columns of the tile; the hidden ones stay 0 (the mask makes them -inf)
                        for (int tq = r0; tq < r1; ++tq) {
                            float * row = KQ + tq*KV_TILE_SZ;
                            float   tmp[KV_TILE_SZ];
                            memcpy(tmp, row, n_vis * sizeof(float));
                            memset(row, 0, KV_TILE_SZ * sizeof(float));
                            for (int b = 0; b < n_vis; ++b) {
                                row[vis_idx[b]] = tmp[b];
                            }
                        }
                        ggml_vec_scale_f32(nr * KV_TILE_SZ, KQr, scale);
                        if (kv_tile < KV_TILE_SZ) {
                            for (int tq = r0; tq < r1; ++tq) {
                                for (int tk = kv_tile; tk < KV_TILE_SZ; ++tk) {
                                    KQ[tq * KV_TILE_SZ + tk] = -INFINITY;
                                }
                            }
                        }
                        ggml_vec_add_f32(nr * KV_TILE_SZ, KQr, KQr, mask32 + (size_t) r0 * KV_TILE_SZ);

                        // online softmax of each row, as below
                        for (int tq = r0; tq < r1; ++tq) {
                            float * kq_row = KQ + tq * KV_TILE_SZ;
                            float tile_max;
                            ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);
                            if (tile_max == -INFINITY) {
                                rskip[g][tq] = true;
                                continue;
                            }
                            rskip[g][tq] = false;
                            ractive[g] = true;
                            const float Mold = M[g][tq];
                            const float Mnew = fmaxf(Mold, tile_max);
                            if (Mnew > Mold) {
                                const float ms = expf(Mold - Mnew);
                                ggml_vec_scale_f32(DV, VKQ_all + (size_t) g * Q_TILE_SZ * DV + tq * DV, ms);
                                S[g][tq] *= ms;
                            }
                            M[g][tq] = Mnew;
                            S[g][tq] = (float) ((ggml_float) S[g][tq] + ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew));
                        }
                        any_active |= ractive[g];
                    }
                    if (!any_active) {
                        return;
                    }

                    // V of the visible columns, compacted
                    for (int b = 0; b < n_vis; ++b) {
                        const char * v_data = v_head_base + kv_row(ic + vis_idx[b])*nbv1;
                        if (b + 4 < n_vis) {
                            fa_prefetch_t0(v_head_base + kv_row(ic + vis_idx[b + 4])*nbv1);
                        }
                        float * v_dst = V32 + b * DV;
                        if (v_type == GGML_TYPE_F16) {
                            ggml_cpu_fp16_to_fp32((const ggml_fp16_t *)v_data, v_dst, DV);
                        } else if (v_type == GGML_TYPE_F32) {
                            memcpy(v_dst, v_data, DV * sizeof(float));
                        } else {
                            if (!fa_avx2_dequant_row(v_type, v_data, v_dst, DV)) {
                                v_to_float(v_data, v_dst, DV);
                            }
                        }
                    }

                    // PV on P compacted to the visible columns (rows of n_vis in place: every read is at or after the write)
                    for (int g = 0; g < g_cnt; ++g) {
                        if (!ractive[g]) {
                            continue;
                        }
                        float * KQ    = KQ_all  + (size_t) g * Q_TILE_SZ * KV_TILE_SZ;
                        float * VKQ32 = VKQ_all + (size_t) g * Q_TILE_SZ * DV;
                        for (int tq = r0; tq < r1; ++tq) {
                            if (rskip[g][tq]) {
                                memset(KQ + tq * KV_TILE_SZ, 0, KV_TILE_SZ * sizeof(float));
                            }
                        }
                        for (int tq = r0; tq < r1; ++tq) {
                            for (int b = 0; b < n_vis; ++b) {
                                KQ[(tq - r0) * n_vis + b] = KQ[tq * KV_TILE_SZ + vis_idx[b]];
                            }
                        }
                        simd_gemm(VKQ32 + (size_t) r0 * DV, KQ, V32, r1 - r0, n_vis, DV);
                    }
                };

                // two halves when they see clearly fewer columns than the whole tile
                bool split = false;
                uint64_t v0 = 0, v1 = 0;
                if (tile_rows > 32) {
                    v0 = mc_fa_visible_cols(mask32, 32, kv_tile, KV_TILE_SZ);
                    v1 = mc_fa_visible_cols(mask32 + 32*KV_TILE_SZ, tile_rows - 32, kv_tile, KV_TILE_SZ);
                    split = (__builtin_popcountll(v0) + __builtin_popcountll(v1))*100 <= __builtin_popcountll(vis)*2*85;
                }
                if (split) {
                    sparse_rows(0, 32, v0);
                    sparse_rows(32, tile_rows, v1);
                } else {
                    sparse_rows(0, tile_rows, vis);
                }
                continue;
            }
        }
#endif

        // Pack K tile once for all g_cnt query heads sharing this KV head.
        {
            int tk = 0;
#if GGML_FA_USE_AVX2
            for (; tk + 8 <= kv_tile; tk += 8) {
                const char * k_ptrs[8] = {
                    k_head_base + kv_row(ic + tk + 0)*nbk1,
                    k_head_base + kv_row(ic + tk + 1)*nbk1,
                    k_head_base + kv_row(ic + tk + 2)*nbk1,
                    k_head_base + kv_row(ic + tk + 3)*nbk1,
                    k_head_base + kv_row(ic + tk + 4)*nbk1,
                    k_head_base + kv_row(ic + tk + 5)*nbk1,
                    k_head_base + kv_row(ic + tk + 6)*nbk1,
                    k_head_base + kv_row(ic + tk + 7)*nbk1,
                };
                if (tk + 16 <= kv_tile) {
                    for (int p = 8; p < 12; ++p) {
                        fa_prefetch_t0(k_head_base + kv_row(ic + tk + p)*nbk1);
                    }
                }
                if (!fa_avx2_pack_k_8rows(k_type, k_ptrs, K_f32 + tk, DK, KV_TILE_SZ)) {
                    break;
                }
            }
#endif
            for (; tk < kv_tile; ++tk) {
                const char * k_data = k_head_base + kv_row(ic + tk)*nbk1;
                if (k_type == GGML_TYPE_F16) {
                    const ggml_fp16_t * k_f16 = (const ggml_fp16_t *)k_data;
                    for (int64_t dk = 0; dk < DK; ++dk) {
                        K_f32[dk * KV_TILE_SZ + tk] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
                    }
                } else if (k_type == GGML_TYPE_F32) {
                    const float * k_f32_src = (const float *)k_data;
                    for (int64_t dk = 0; dk < DK; ++dk) {
                        K_f32[dk * KV_TILE_SZ + tk] = k_f32_src[dk];
                    }
                } else {
#if GGML_FA_USE_AVX2
                    if (!fa_avx2_dequant_row(k_type, k_data, k_tmp, DK)) {
                        k_to_float(k_data, k_tmp, DK);
                    }
#else
                    k_to_float(k_data, k_tmp, DK);
#endif
                    for (int64_t dk = 0; dk < DK; ++dk) {
                        K_f32[dk * KV_TILE_SZ + tk] = k_tmp[dk];
                    }
                }
            }
        }
        if (kv_tile < KV_TILE_SZ) {
            for (int64_t dk = 0; dk < DK; ++dk) {
                memset(K_f32 + dk * KV_TILE_SZ + kv_tile, 0, (KV_TILE_SZ - kv_tile) * sizeof(float));
            }
        }

        bool skip[GGML_FA_GQA_MAX][Q_TILE_SZ];
        bool head_active[GGML_FA_GQA_MAX] = {};
        bool any_v_active = false;

        for (int g = 0; g < g_cnt; ++g) {
            float * Q_f32 = Q_all + (size_t) g * Q_TILE_SZ * DK;
            float * KQ    = KQ_all + (size_t) g * Q_TILE_SZ * KV_TILE_SZ;

            if (mask && !shared_mask_ready) {
#if GGML_FA_USE_AVX2
                if (!mask_shared_geom && slope[g] > 0.0f && fa_avx2_mask_all_neginf_f16(mask, (int) iq1, (int)(h0 + g), (int) iq3, tile_rows, ic, kv_tile)) {
                    for (int tq = 0; tq < Q_TILE_SZ; ++tq) {
                        skip[g][tq] = true;
                    }
                    continue;
                }
#endif
                if (pack_mask_tile((int)(h0 + g), slope[g], ic, kv_tile, has_neg_inf)) {
                    for (int tq = 0; tq < Q_TILE_SZ; ++tq) {
                        skip[g][tq] = true;
                    }
                    continue;
                }
            }

            memset(KQ, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));
            if (tile_rows_only) {
                mc_simd_gemm_rows(KQ, Q_f32, K_f32, tile_rows, DK, KV_TILE_SZ);
            } else {
                simd_gemm(KQ, Q_f32, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);
            }
#if GGML_FA_USE_AVX2
            // modchip: see mc_fa_fused_softmax_enabled; the online softmax steps of each row as below
            if (fused_softmax) {
                float row_max[Q_TILE_SZ];
                int   act[Q_TILE_SZ];
                int   n_act = 0;
                mc_fa_scale_mask_max(KQ, mask32, tile_rows, kv_tile, KV_TILE_SZ, scale, row_max);
                float * VKQ32 = VKQ_all + (size_t) g * Q_TILE_SZ * DV;
                // modchip: see mc_fa_exact_exp_enabled; the factors of the rows whose max grows, then the same scaling
                float rs_arg[Q_TILE_SZ];
                int   rs_row[Q_TILE_SZ];
                int   n_rs = 0;
                for (int tq = 0; tq < tile_rows; ++tq) {
                    const float tile_max = row_max[tq];
                    if (tile_max == -INFINITY) {
                        skip[g][tq] = true;
                        continue;
                    }
                    skip[g][tq] = false;
                    head_active[g] = true;
                    const float Mold = M[g][tq];
                    const float Mnew = fmaxf(Mold, tile_max);
                    if (Mnew > Mold) {
                        if (exact_exp) {
                            rs_arg[n_rs]   = Mold - Mnew;
                            rs_row[n_rs++] = tq;
                        } else {
                            const float ms = expf(Mold - Mnew);
                            ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                            S[g][tq] *= ms;
                        }
                    }
                    M[g][tq] = Mnew;
                    act[n_act++] = tq;
                }
                if (n_rs > 0) {
                    float rs_ms[Q_TILE_SZ];
                    mc_fa_expf_exact(rs_arg, rs_ms, n_rs);
                    for (int i = 0; i < n_rs; ++i) {
                        ggml_vec_scale_f32(DV, VKQ32 + rs_row[i] * DV, rs_ms[i]);
                        S[g][rs_row[i]] *= rs_ms[i];
                    }
                }
                mc_fa_soft_max_tile(KQ, KV_TILE_SZ, act, n_act, M[g], S[g]);
                for (int tq = tile_rows; tq < Q_TILE_SZ; ++tq) {
                    skip[g][tq] = true;
                }
                any_v_active |= head_active[g];
                continue;
            }
#endif
            ggml_vec_scale_f32(tile_rows * KV_TILE_SZ, KQ, scale);

            if (logit_softcap != 0.0f) {
                ggml_vec_tanh_f32(tile_rows * KV_TILE_SZ, KQ, KQ);
                ggml_vec_scale_f32(tile_rows * KV_TILE_SZ, KQ, logit_softcap);
            }

            if (kv_tile < KV_TILE_SZ) {
                for (int tq = 0; tq < tile_rows; ++tq) {
                    for (int tk = kv_tile; tk < KV_TILE_SZ; ++tk) {
                        KQ[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }
            }

            if (mask) {
                const int n_kq = tile_rows * KV_TILE_SZ;
                if (has_neg_inf) {
                    for (int i = 0; i < n_kq; i++) {
                        KQ[i] = (mask32[i] == -INFINITY) ? -INFINITY : KQ[i] + mask32[i];
                    }
                } else {
                    ggml_vec_add_f32(n_kq, KQ, KQ, mask32);
                }
            }

            for (int tq = 0; tq < tile_rows; ++tq) {
                float * kq_row = KQ + tq * KV_TILE_SZ;

                float tile_max;
                ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);

                if (tile_max == -INFINITY) {
                    skip[g][tq] = true;
                    continue;
                }
                skip[g][tq] = false;
                head_active[g] = true;

                const float Mold = M[g][tq];
                const float Mnew = fmaxf(Mold, tile_max);

                if (Mnew > Mold) {
                    const float ms = expf(Mold - Mnew);
                    ggml_vec_scale_f32(DV, VKQ_all + (size_t) g * Q_TILE_SZ * DV + tq * DV, ms);
                    S[g][tq] *= ms;
                }
                M[g][tq] = Mnew;
                S[g][tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);
            }
            for (int tq = tile_rows; tq < Q_TILE_SZ; ++tq) {
                skip[g][tq] = true;
            }
            any_v_active |= head_active[g];
        }

        if (!any_v_active) {
            continue;
        }

        // Pack V tile once for all active query heads sharing this KV head.
        for (int tk = 0; tk < kv_tile; ++tk) {
            const char * v_data = v_head_base + kv_row(ic + tk)*nbv1;
            if (tk + 4 < kv_tile) {
                fa_prefetch_t0(v_head_base + kv_row(ic + tk + 4)*nbv1);
            }
            if (v_type == GGML_TYPE_F16) {
                ggml_cpu_fp16_to_fp32((const ggml_fp16_t *)v_data, V32 + tk * DV, DV);
            } else if (v_type == GGML_TYPE_F32) {
                memcpy(V32 + tk * DV, v_data, DV * sizeof(float));
            } else {
#if GGML_FA_USE_AVX2
                if (!fa_avx2_dequant_row(v_type, v_data, V32 + tk * DV, DV)) {
                    v_to_float(v_data, V32 + tk * DV, DV);
                }
#else
                v_to_float(v_data, V32 + tk * DV, DV);
#endif
            }
        }
        if (kv_tile < KV_TILE_SZ) {
            memset(V32 + kv_tile * DV, 0, (KV_TILE_SZ - kv_tile) * DV * sizeof(float));
        }

        for (int g = 0; g < g_cnt; ++g) {
            if (!head_active[g]) {
                continue;
            }
            float * KQ    = KQ_all  + (size_t) g * Q_TILE_SZ * KV_TILE_SZ;
            float * VKQ32 = VKQ_all + (size_t) g * Q_TILE_SZ * DV;
            for (int tq = 0; tq < tile_rows; ++tq) {
                if (skip[g][tq]) {
                    memset(KQ + tq * KV_TILE_SZ, 0, KV_TILE_SZ * sizeof(float));
                }
            }
            if (tile_rows_only) {
                mc_simd_gemm_rows(VKQ32, KQ, V32, tile_rows, KV_TILE_SZ, DV);
            } else {
                simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);
            }
        }
    }

    for (int g = 0; g < g_cnt; ++g) {
        const int64_t iq2 = h0 + g;
        float * VKQ32 = VKQ_all + (size_t) g * Q_TILE_SZ * DV;
#if GGML_FA_USE_AVX2
        // modchip: see mc_fa_exact_exp_enabled; the factors of all rows first, then the same steps per row
        if (sinks && exact_exp) {
            const float s = ((float *)((char *) sinks->data))[iq2];
            float sk_arg[Q_TILE_SZ];
            float sk_exp[Q_TILE_SZ];
            for (int tq = 0; tq < tile_rows; ++tq) {
                sk_arg[tq] = s > M[g][tq] ? M[g][tq] - s : s - M[g][tq];
            }
            mc_fa_expf_exact(sk_arg, sk_exp, tile_rows);
            for (int tq = 0; tq < tile_rows; ++tq) {
                float ms = 1.0f;
                float vs = 1.0f;
                if (s > M[g][tq]) {
                    ms = sk_exp[tq];
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                } else {
                    vs = sk_exp[tq];
                }
                S[g][tq] = S[g][tq] * ms + vs;
            }
        } else
#endif
        if (sinks) {
            const float s = ((float *)((char *) sinks->data))[iq2];
            for (int tq = 0; tq < tile_rows; ++tq) {
                float ms = 1.0f;
                float vs = 1.0f;
                if (s > M[g][tq]) {
                    ms = expf(M[g][tq] - s);
                    ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                } else {
                    vs = expf(s - M[g][tq]);
                }
                S[g][tq] = S[g][tq] * ms + vs;
            }
        }
        for (int tq = 0; tq < tile_rows; ++tq) {
            const float S_inv = S[g][tq] == 0.0f ? 0.0f : 1.0f / S[g][tq];
            ggml_vec_scale_f32(DV, VKQ32 + tq * DV, S_inv);
            const int64_t i1 = iq1 + tq;
            memcpy((char *) dst->data + (iq3*ne2*ne1 + iq2 + i1*ne1)*nb1, VKQ32 + tq * DV, nb1);
        }
    }
}

// Preserves exact upstream v3.2.3 nr-range tiled prefill dispatch when GQA FA is inactive
// (e.g., default on AVX-512, ARM/SVE/NEON, RISC-V, MSVC, or LLAMA_MODCHIP_GQA_FA=0).
static void ggml_compute_forward_flash_attn_ext_tiled_range(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        int64_t ir0,
        int64_t ir1) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const int64_t neq1 = q->ne[1];
    const int64_t neq2 = q->ne[2];
    const int64_t rk2  = neq2 / k->ne[2];
    const int64_t rv2  = neq2 / v->ne[2];
    static constexpr int Q_TILE_SZ = ggml_fa_tile_config::Q;

    int64_t ir = ir0;
    while (ir < ir1) {
        const int64_t iq3 = ir / (neq2 * neq1);
        const int64_t iq2 = (ir - iq3 * neq2 * neq1) / neq1;
        const int64_t iq1 = (ir - iq3 * neq2 * neq1 - iq2 * neq1);
        const int tile_rows = MIN(Q_TILE_SZ, MIN((int)(ir1 - ir), (int)(neq1 - iq1)));
        ggml_compute_forward_flash_attn_ext_tiled(params, dst, iq3, iq2 / rk2, iq2 / rv2, iq2, 1, iq1, tile_rows, 1);
        ir += tile_rows;
    }
}

// Reduction function: combines partial results across KV chunks
// Partials layout in wdata: [n_q_heads][n_chunks][2 + DV]
static void ggml_flash_attn_ext_reduce_partials(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        const int64_t n_chunks,
        const int64_t chunk_size,
        const int64_t n_kv_cols) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    const int64_t DK        = k->ne[0];
    const int64_t DV        = v->ne[0];
    const int64_t n_q_heads = q->ne[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t wdata_per_thread = DK + 2*DV + CACHE_LINE_SIZE_F32;
    float *       thread_wdata     = (float *) params->wdata + ith * wdata_per_thread;

    const int64_t partials_offset  = nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);
    const int64_t partial_size     = 2 + DV;
    const float * partials_base    = (const float *) params->wdata + partials_offset;

    // Output layout
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const size_t  nb1 = dst->nb[1];

    // Each thread reduces a subset of (query row, query head) pairs; the GQA path also splits short batches
    const int64_t n_q_rows = q->ne[1];
    for (int64_t q_rh = ith; q_rh < n_q_rows*n_q_heads; q_rh += nth) {
        const int64_t q_head = q_rh % n_q_heads;
        const int64_t q_row  = q_rh / n_q_heads;
        float   M_final   = -INFINITY;
        float   S_final   = 0.0f;
        float * VKQ_final = thread_wdata;
        memset(VKQ_final, 0, DV * sizeof(float));

        // Combine partials from all chunks
        for (int64_t chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
            const int64_t ic_start = chunk_idx * chunk_size;
            if (ic_start >= n_kv_cols) continue;

            const float * partial   = partials_base + (q_rh * n_chunks + chunk_idx) * partial_size;
            const float   M_chunk   = partial[0];
            const float   S_chunk   = partial[1];
            const float * VKQ_chunk = partial + 2;

            if (S_chunk == 0.0f) continue;

            const float M_new     = fmaxf(M_final, M_chunk);
            const float scale_old = expf(M_final - M_new);
            const float scale_new = expf(M_chunk - M_new);

            for (int64_t d = 0; d < DV; ++d) {
                VKQ_final[d] = VKQ_final[d] * scale_old + VKQ_chunk[d] * scale_new;
            }
            S_final = S_final * scale_old + S_chunk * scale_new;
            M_final = M_new;
        }

        // Normalize and write to output
        if (S_final != 0.0f) {
            const float S_inv = 1.0f / S_final;
            ggml_vec_scale_f32(DV, VKQ_final, S_inv);
        }
        // iq3=0 for decode
        memcpy((char *) dst->data + (0*ne2*ne1 + q_head + q_row*ne1)*nb1, VKQ_final, nb1);
    }
}

// modchip: MODCHIP_FA_GQA_BIAS=0 sends FA with an indexed bias (inkling2 relative bias) to the one-chunk path
// instead of the GQA decode chunk
static bool mc_fa_gqa_bias_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_GQA_BIAS");
        return !(e && e[0] != '\0' && atoi(e) == 0);
    }();
    return en;
}

// modchip: MODCHIP_FA_TAIL_SPLIT=0 keeps whole head groups for every tiled prefill task
static bool mc_fa_tail_split_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_TAIL_SPLIT");
        return !(e && e[0] != '\0' && atoi(e) == 0);
    }();
    return en;
}

#if GGML_FA_USE_AVX2
// modchip: MODCHIP_FA_QSA_ROWS. With the QSA selection of qwen4exp (the kq_mask_qsa masks) every query row sees its own
// ~2k cells, in pools of 4 spread over the whole context. The tiled FA went over every 64-cell KV tile for each tile of
// query rows and computed on the columns any of its rows sees, so its time grew with the context even though the cells
// per row do not (at 34K: 7.6 s of a 15.6 s prefill ubatch; smaller query tiles did not help, the per-tile work grows
// instead). Here each query row goes alone over the KV tiles where it has visible cells, on those cells only, with the 8
// query heads of a KV head in the 8 lanes. Per row and head these are the operations of the sparse tiles of the tiled FA,
// in the same order: QK as the FMA chain over DK from 0, the scale product then the mask add, the tile max, the rescale
// by the same exp when the max grows, ggml_v_expf against the running max, the tile sum with the adds of
// ggml_vec_soft_max_f32 for each 8 columns (zeros for the hidden ones) in double, PV as the FMA chain over the visible
// cells in cell order, then 1/S. A row's result does not depend on the other rows of its tile in the tiled FA, so the
// output is bit-identical. Unset or 1: on for the kq_mask_qsa masks that reach the tiled FA (>= 64 query rows, no sinks,
// bias, softcap, ALiBi or kv_rows; K and V f32, f16 or q8_0; query heads per KV head a multiple of 8) once the last row
// of the ubatch sees at most 60% of the cells; 0: off; 2: the tiled FA runs, then every row is computed here too and
// compared bit for bit (the mismatches go to stderr). Qwen4-35B-A3B, i7-1255U, prefill of 18K tokens: FA per ubatch
// at the end 6.0 -> 1.3 s, 42.8 -> 53.4 t/s; 4K unchanged.
static int mc_fa_qsa_rows_mode(void) {
    static const int mode = [] {
        const char * e = getenv("MODCHIP_FA_QSA_ROWS");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v < 0 ? 0 : (v > 2 ? 2 : v);
    }();
    return mode;
}

static bool mc_fa_qsa_rows_ok(const ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (mask == nullptr || mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || strncmp(mask->name, "kq_mask_qsa", 11) != 0) {
        return false;
    }
    if (dst->src[4] != nullptr || dst->src[5] != nullptr || dst->src[6] != nullptr) {
        return false;
    }
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    auto type_ok = [](ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_NVFP4 || t == GGML_TYPE_Q4_0; };
    const int64_t DK = k->ne[0];
    const int64_t DV = v->ne[0];
    return q->type == GGML_TYPE_F32 && type_ok(k->type) && type_ok(v->type) &&
           DK % 32 == 0 && DV % 64 == 0 && DK <= 512 && DV <= 512 &&
           k->ne[2] == v->ne[2] && q->ne[2] % k->ne[2] == 0 && (q->ne[2] / k->ne[2]) % 8 == 0 &&
           mask->ne[0] >= k->ne[1] && q->ne[3] % k->ne[3] == 0 && q->ne[3] % v->ne[3] == 0;
}

// modchip: MODCHIP_FA_QSA_MID. Batches of 9..63 query rows (verify of the n-gram drafts; up to 8 rows take the GQA
// decode path, 64 and more the tiled FA) went to the per-head one-chunk path, which converts K and V again for every row
// and head: ~15 ms a row on the 10 QSA layers at 9K, against ~1.6 ms in the row path (Qwen4-35B-A3B, i7-1255U). With
// the kq_mask_qsa masks, once the last row sees at most 60% of the cells, they take the row path. Unset or 1: on; 0: off.
static bool mc_fa_qsa_mid_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_QSA_MID");
        return !(e && e[0] != '\0' && atoi(e) == 0);
    }();
    return en;
}

static void mc_fa_qsa_row(const ggml_tensor * dst, int64_t i1, int64_t iq3, float * out);

// every query row of dst through mc_fa_qsa_row, one row a task
static void mc_fa_qsa_rows_run(const ggml_compute_params * params, const ggml_tensor * dst, bool no_chunking) {
    const int64_t neq1   = dst->src[0]->ne[1];
    const int64_t n_rows = neq1*dst->src[0]->ne[3];
    const int ith = params->ith;
    const int nth = params->nth;
    if (no_chunking || n_rows <= nth) {
        for (int64_t r = ith; r < n_rows; r += nth) {
            mc_fa_qsa_row(dst, r % neq1, r / neq1, nullptr);
        }
        return;
    }
    if (ith == 0) {
        ggml_threadpool_chunk_set(params->threadpool, nth);
    }
    ggml_barrier(params->threadpool);
    for (int64_t r = ith; r < n_rows; r = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        mc_fa_qsa_row(dst, r % neq1, r / neq1, nullptr);
    }
}

// the cells of mask row i1 (stream iq3) that are not -inf
static int64_t mc_fa_qsa_n_visible(const ggml_tensor * mask, int64_t i1, int64_t iq3, int64_t n_kv) {
    const ggml_fp16_t * mrow = (const ggml_fp16_t *) ((const char *) mask->data + i1*mask->nb[1] + (iq3 % mask->ne[3])*mask->nb[3]);
    const __m256i ninf = _mm256_set1_epi16((short) 0xFC00);
    int64_t n = 0;
    int64_t c = 0;
    for (; c + 16 <= n_kv; c += 16) {
        const __m256i mv = _mm256_loadu_si256((const __m256i *) (mrow + c));
        n += 16 - __builtin_popcount((uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi16(mv, ninf)))/2;
    }
    for (; c < n_kv; ++c) {
        n += GGML_CPU_FP16_TO_FP32(mrow[c]) != -INFINITY;
    }
    return n;
}

// a K or V row as f32, with the conversions of the tiled FA (exact for these types)
static inline void mc_fa_qsa_load_row(ggml_type t, const char * src, float * dst, int64_t n) {
    if (t == GGML_TYPE_F32) {
        memcpy(dst, src, n*sizeof(float));
    } else if (t == GGML_TYPE_F16) {
        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) src, dst, n);
    } else {
        const bool ok = fa_avx2_dequant_row(t, src, dst, n);
        GGML_ASSERT(ok);
    }
}

// NC columns: X[j] (8 heads) = the FMA chain over DK of Qt (DK x 8 heads) with the K row Kf[j]
template <int NC>
static inline void mc_fa_qsa_qk(const float * Qt, const float * Kf, int64_t DK, int64_t ks, float * X) {
    __m256 acc[NC];
    for (int j = 0; j < NC; ++j) {
        acc[j] = _mm256_setzero_ps();
    }
    for (int64_t dk = 0; dk < DK; ++dk) {
        const __m256 qv = _mm256_loadu_ps(Qt + dk*8);
        for (int j = 0; j < NC; ++j) {
            acc[j] = _mm256_fmadd_ps(qv, _mm256_broadcast_ss(Kf + j*ks + dk), acc[j]);
        }
    }
    for (int j = 0; j < NC; ++j) {
        _mm256_storeu_ps(X + j*8, acc[j]);
    }
}

// modchip: MODCHIP_FA_QSA_QK8. The QK products of the row path in int8 on the q8_0 K rows of the cache as they are stored:
// the 8 query heads of a KV head are quantized like a q8_0 row (one scale per head and 32 values) and laid out with the
// heads in the 8 lanes, 4 values per lane; a K row gives 4 of its bytes to every lane (vpbroadcastd) and one vpdpbusd adds
// 4 products for the 8 heads, instead of 4 broadcasts and 4 FMAs after the row's conversion to f32. vpdpbusd wants an
// unsigned operand: K ^ 0x80 = K + 128, and 128 times the sum of the query values of the block is taken off after. Per
// 32 values the int32 sums become float once, times the two scales. The K rows are exact, the queries are rounded to 8
// bits, so the output CHANGES (the logits move by a few 1e-3; KLD against BF16 and the perplexity at 32K tokens of
// context stay the same). 0: off; unset or 1: on without AVX-512; 2: on everywhere. Needs q8_0, q4_0 or nvfp4 K, DK a multiple of 32 (nvfp4: 64)
// and an AVX-VNNI build.
#if defined(__AVXVNNI__)
#define MC_FA_QSA_QK8_BUILT 1
static bool mc_fa_qsa_qk8_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_QSA_QK8");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}

// modchip: MODCHIP_FA_QSA_PV8. The PV sums of the row path in int8 on the q8_0 V rows as they are stored, up to 64 visible
// cells at a time. A weight of a cell is probability x the scale of the cell's block (8 heads, one per 32 values). The
// cells are put in classes by their size (largest probability x largest block scale) in binary orders under the row's
// largest; the weights of a class are rounded to 14 bits against the bound of the class, a power of two, and split in
// two 7-bit halves. A weight is so a function of its cell and of the set of visible cells only, never of the place of
// the cell in the cache or of the cells it is grouped with, and the sums are kept in int32 and then in double, where
// they add exactly: the same tokens give the same output wherever their cells are.
// 4 cells give their bytes to the 4 bytes of a lane, the heads are the lanes. The
// rows are transposed 4 at a time, so that a dword holds one value of each of the 4 cells (^ 0x80: vpdpbusd wants the
// unsigned operand there, and 128 x the sum of the weights is taken off after). A value's sum over the group is then 2
// vpdpbusd per 4 cells, with the weights as their memory operand, in int32; once per group it is added to the double
// sums. In this path the row's QK are all computed first, the softmax is over the whole row (no running max)
// and its sum is added cell by cell. The V rows are exact; a weight moves by at most 1/32766 of its class's bound, so
// the output CHANGES; same values and same default as MODCHIP_FA_QSA_QK8. Needs q8_0, q4_0 or nvfp4 V and DV a multiple of 32 (nvfp4: 64), up to 256.
static bool mc_fa_qsa_pv8_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_QSA_PV8");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}

// modchip: MODCHIP_FA_QSA_PV8_1P (only with MODCHIP_FA_QSA_PV8; same values and same default). The classes of cells
// that are 5 or more binary orders under the row's largest keep only one 7-bit weight per cell, against the bound of
// their class: 1 vpdpbusd per 4 cells and value instead of 2. Such a weight moves by at most 1/254 of a bound that is
// under 2^-4 of the row's largest weight.
static bool mc_fa_qsa_pv8_1p_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FA_QSA_PV8_1P");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}

// Qt [DK][8 heads] -> Qi [DK/4][8 heads][4] int8, dq [DK/32][8] scales, qoff [DK/32][8] = 128 * sum of the block,
// qs16 [DK/32][8] = sum of the first 16 values of the block (for the nvfp4 K rows, one scale per 16 values)
static inline void mc_fa_qsa_qk8_pack(const float * Qt, int64_t DK, int8_t * Qi, float * dq, int32_t * qoff, int32_t * qs16) {
    const __m256  sign = _mm256_set1_ps(-0.0f);
    const __m256i ff   = _mm256_set1_epi32(0xff);
    for (int64_t b = 0; b < DK/32; ++b) {
        const float * qb = Qt + b*32*8;
        __m256 am = _mm256_setzero_ps();
        for (int i = 0; i < 32; ++i) {
            am = _mm256_max_ps(am, _mm256_andnot_ps(sign, _mm256_loadu_ps(qb + i*8)));
        }
        const __m256 d  = _mm256_div_ps(am, _mm256_set1_ps(127.0f));
        const __m256 is = _mm256_and_ps(_mm256_div_ps(_mm256_set1_ps(127.0f), am), _mm256_cmp_ps(am, _mm256_setzero_ps(), _CMP_GT_OQ));
        _mm256_storeu_ps(dq + b*8, d);
        __m256i sum = _mm256_setzero_si256();
        for (int st = 0; st < 8; ++st) {
            const __m256i v0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(qb + (4*st + 0)*8), is));
            const __m256i v1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(qb + (4*st + 1)*8), is));
            const __m256i v2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(qb + (4*st + 2)*8), is));
            const __m256i v3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(qb + (4*st + 3)*8), is));
            const __m256i w = _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(v0, ff), _mm256_slli_epi32(_mm256_and_si256(v1, ff), 8)),
                    _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(v2, ff), 16), _mm256_slli_epi32(v3, 24)));
            _mm256_storeu_si256((__m256i *) (Qi + (b*8 + st)*32), w);
            sum = _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_add_epi32(v0, v1), _mm256_add_epi32(v2, v3)));
            if (st == 3) {
                _mm256_storeu_si256((__m256i *) (qs16 + b*8), sum);
            }
        }
        _mm256_storeu_si256((__m256i *) (qoff + b*8), _mm256_slli_epi32(sum, 7));
    }
}

// NC cells: X[j] (8 heads) = the dots of the packed queries with the K row kr[j], q8_0, (KT 1) q4_0 or (KT 2) nvfp4.
// A q4_0 block has one fp16 scale per 32 values like q8_0 and the values nibble - 8: the nibbles are the unsigned
// operand as they are (values 0..15 low nibbles, 16..31 high nibbles of the same 16 bytes) and 8 times the sum of the
// query values is taken off instead of 128 times. nvfp4: the values 2 x E2M1 + 12 (0..24) in value order, converted once
// per row and 32 values; one scale per 16 values, so the sums of st 0-3 and 4-7 are kept apart, each less 12 x the sum of
// its 16 query values (qs16). All exact like the q8_0 rows.
template <int NC, int KT>
static inline void mc_fa_qsa_qk8(const int8_t * Qi, const float * dq, const int32_t * qoff, const int32_t * qs16,
                                 const char * const * kr, int64_t DK, float * X) {
    const __m256i c80 = _mm256_set1_epi8((char) 0x80);
    const __m256i m4  = _mm256_set1_epi8(0x0F);
    const float * ue  = KT == 2 ? fa_ue4m3_lut() : nullptr;
    alignas(32) uint8_t ku[KT == 2 ? NC : 1][32];
    __m256 xf[NC];
    for (int j = 0; j < NC; ++j) {
        xf[j] = _mm256_setzero_ps();
    }
    for (int64_t b = 0; b < DK/32; ++b) {
        __m256i acc[NC];
        __m256i acc2[KT == 2 ? NC : 1];      // nvfp4: values 16..31
        __m256  dkv[KT == 2 ? NC : 1];
        for (int j = 0; j < NC; ++j) {
            acc[j] = _mm256_setzero_si256();
        }
        if (KT == 2) {
            for (int j = 0; j < NC; ++j) {
                acc2[j] = _mm256_setzero_si256();
                const __m256i k8 = fa_avx2_row_chunk_i8<2>(kr[j], b, &dkv[j], ue);
                _mm256_store_si256((__m256i *) ku[j], _mm256_add_epi8(k8, _mm256_set1_epi8(12)));
            }
        }
        for (int st = 0; st < 8; ++st) {
            const __m256i qv = _mm256_loadu_si256((const __m256i *) (Qi + (b*8 + st)*32));
            for (int j = 0; j < NC; ++j) {
                int32_t w;
                if (KT == 2) {
                    memcpy(&w, ku[j] + 4*st, sizeof(w));
                    if (st < 4) {
                        acc[j] = _mm256_dpbusd_avx_epi32(acc[j], _mm256_set1_epi32(w), qv);
                    } else {
                        acc2[j] = _mm256_dpbusd_avx_epi32(acc2[j], _mm256_set1_epi32(w), qv);
                    }
                } else if (KT == 1) {
                    memcpy(&w, ((const block_q4_0 *) kr[j] + b)->qs + 4*(st & 3), sizeof(w));
                    const __m256i wv = _mm256_set1_epi32(w);
                    acc[j] = _mm256_dpbusd_avx_epi32(acc[j], st < 4 ? _mm256_and_si256(wv, m4) : _mm256_and_si256(_mm256_srli_epi16(wv, 4), m4), qv);
                } else {
                    memcpy(&w, ((const block_q8_0 *) kr[j] + b)->qs + 4*st, sizeof(w));
                    acc[j] = _mm256_dpbusd_avx_epi32(acc[j], _mm256_xor_si256(_mm256_set1_epi32(w), c80), qv);
                }
            }
        }
        const __m256i off0 = _mm256_loadu_si256((const __m256i *) (qoff + b*8));
        const __m256  dqv = _mm256_loadu_ps(dq + b*8);
        if (KT == 2) {
            // 12 x the sums of the two halves: sum = qoff / 128
            const __m256i s0 = _mm256_loadu_si256((const __m256i *) (qs16 + b*8));
            const __m256i s1 = _mm256_sub_epi32(_mm256_srai_epi32(off0, 7), s0);
            const __m256i o0 = _mm256_add_epi32(_mm256_slli_epi32(s0, 3), _mm256_slli_epi32(s0, 2));
            const __m256i o1 = _mm256_add_epi32(_mm256_slli_epi32(s1, 3), _mm256_slli_epi32(s1, 2));
            for (int j = 0; j < NC; ++j) {
                // the scales of the two groups: lanes 0 and 4 of dkv
                const __m256 d0 = _mm256_permutevar8x32_ps(dkv[j], _mm256_setzero_si256());
                const __m256 d1 = _mm256_permutevar8x32_ps(dkv[j], _mm256_set1_epi32(4));
                xf[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j], o0)), _mm256_mul_ps(dqv, d0), xf[j]);
                xf[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc2[j], o1)), _mm256_mul_ps(dqv, d1), xf[j]);
            }
            continue;
        }
        const __m256i off  = KT == 1 ? _mm256_srai_epi32(off0, 4) : off0;     // 8 or 128 x the sum of the block
        for (int j = 0; j < NC; ++j) {
            const float dk = GGML_CPU_FP16_TO_FP32(KT == 1 ? ((const block_q4_0 *) kr[j] + b)->d : ((const block_q8_0 *) kr[j] + b)->d);
            xf[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j], off)), _mm256_mul_ps(dqv, _mm256_set1_ps(dk)), xf[j]);
        }
    }
    for (int j = 0; j < NC; ++j) {
        _mm256_storeu_ps(X + j*8, xf[j]);
    }
}
// kt: fa_avx2_kv_i8_kind of the K type
template <int NC>
static inline void mc_fa_qsa_qk8_kt(int kt, const int8_t * Qi, const float * dq, const int32_t * qoff, const int32_t * qs16,
                                    const char * const * kr, int64_t DK, float * X) {
    switch (kt) {
        case 1:  mc_fa_qsa_qk8<NC, 1>(Qi, dq, qoff, qs16, kr, DK, X); return;
        case 2:  mc_fa_qsa_qk8<NC, 2>(Qi, dq, qoff, qs16, kr, DK, X); return;
        default: mc_fa_qsa_qk8<NC, 0>(Qi, dq, qoff, qs16, kr, DK, X); return;
    }
}
#else
#define MC_FA_QSA_QK8_BUILT 0
#endif

// query row i1 of stream iq3, every head; out == nullptr: into dst, else into out ([n_head][DV], for the check)
static void mc_fa_qsa_row(const ggml_tensor * dst, int64_t i1, int64_t iq3, float * out) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    static constexpr int KV_TILE_SZ = ggml_fa_tile_config::KV;
    static_assert(KV_TILE_SZ % 8 == 0, "the tile sum goes by 8 columns");

    const int64_t DK        = k->ne[0];
    const int64_t DV        = v->ne[0];
    const int64_t n_kv      = k->ne[1];
    const int64_t n_head_kv = k->ne[2];
    const int64_t rk2       = q->ne[2] / n_head_kv;
    const int64_t ik3       = iq3 / (q->ne[3] / k->ne[3]);
    const int64_t iv3       = iq3 / (q->ne[3] / v->ne[3]);

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    static thread_local std::vector<int32_t> tl_vis;
    static thread_local std::vector<float>   tl_vism;
    static thread_local std::vector<float>   tl_buf;
    if ((int64_t) tl_vis.size() < n_kv) {
        tl_vis.resize(n_kv);
        tl_vism.resize(n_kv);
    }
    // the K rows go 8 at a time and the V rows 16 at a time, so that they stay in L1 with Qt and VKQt; the rows are
    // 16 floats longer than DK and DV, so that the 1 KB rows do not fall on the same L1 sets
    static constexpr int KB = 8;
    static constexpr int VB = 16;
    const int64_t ks = DK + 16;
    const int64_t vs = DV + 16;
    // then, for MODCHIP_FA_QSA_QK8: the queries in int8 (DK*8 bytes), their scales, their offsets and the sums of their
    // first 16 values of a block (DK/32*8 each)
    const size_t n_buf = (size_t) DK*8 + DV*8 + KB*ks + VB*vs + KV_TILE_SZ*8 + DK*2 + DK/2 + DK/4 + 32;
    if (tl_buf.size() < n_buf) {
        tl_buf.resize(n_buf);
    }
    float * Qt   = tl_buf.data();
    float * VKQt = Qt   + DK*8;
    float * Kf   = VKQt + DV*8;
    float * Vf   = Kf   + KB*ks;
    float * X    = Vf   + VB*vs;
#if MC_FA_QSA_QK8_BUILT
    // q8_0, q4_0 and nvfp4 rows in the int8 paths (see mc_fa_qsa_qk8 and the PV sums below)
    const int  kt  = fa_avx2_kv_i8_kind(k->type);
    const int  vt8 = fa_avx2_kv_i8_kind(v->type);
    const bool qk8 = kt >= 0 && (DK % (kt == 2 ? 64 : 32)) == 0 && mc_fa_qsa_qk8_enabled();
    const bool pv8 = vt8 >= 0 && (DV % (vt8 == 2 ? 64 : 32)) == 0 && DV <= 256 && mc_fa_qsa_pv8_enabled();
    const bool v4  = vt8 == 1;
    const bool vnv = vt8 == 2;      // nvfp4: one scale per 16 values, so the weights of a cell per half block
    int8_t  * Qi   = (int8_t *)  (X + KV_TILE_SZ*8);
    float   * Qd   = X + KV_TILE_SZ*8 + DK*2;
    int32_t * Qoff = (int32_t *) (Qd + DK/4);
    int32_t * Qs16 = Qoff + DK/4;
#endif

    // the visible columns of the row (not -inf), in cell order, with their mask values
    const ggml_fp16_t * mrow = (const ggml_fp16_t *) ((const char *) mask->data + i1*mask->nb[1] + (iq3 % mask->ne[3])*mask->nb[3]);
    int32_t * vis  = tl_vis.data();
    float   * vism = tl_vism.data();
    int64_t n_vis = 0;
    {
        const __m256i ninf = _mm256_set1_epi16((short) 0xFC00);
        int64_t c = 0;
        for (; c + 16 <= n_kv; c += 16) {
            const __m256i mv = _mm256_loadu_si256((const __m256i *) (mrow + c));
            uint32_t bits = ~(uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi16(mv, ninf));
            while (bits) {
                const int b = __builtin_ctz(bits);
                vis[n_vis]  = (int32_t) (c + b/2);
                vism[n_vis] = GGML_CPU_FP16_TO_FP32(mrow[c + b/2]);
                n_vis++;
                bits &= ~(3u << (b & ~1));
            }
        }
        for (; c < n_kv; ++c) {
            const float m = GGML_CPU_FP16_TO_FP32(mrow[c]);
            if (m != -INFINITY) {
                vis[n_vis]  = (int32_t) c;
                vism[n_vis] = m;
                n_vis++;
            }
        }
    }

    const __m256 vscale = _mm256_set1_ps(scale);
    const bool   exact  = mc_fa_exact_exp_enabled();

#if MC_FA_QSA_QK8_BUILT
    if (pv8) {
        static constexpr int G = 64;
        static thread_local std::vector<float>   tl_xr;
        static thread_local std::vector<int32_t> tl_ord;
        static thread_local std::vector<uint8_t> tl_ex;
        static thread_local std::vector<float>   tl_dj;
        static thread_local std::vector<float>   tl_pm;
        static thread_local std::vector<double>  tl_vd;
        static thread_local std::vector<int32_t> tl_ti;
        if ((int64_t) tl_xr.size() < (n_vis + 8)*8) {
            tl_xr.resize((n_vis + 8)*8);
            tl_dj.resize((n_vis + 8)*16);
            tl_pm.resize(n_vis + 8);
            tl_ord.resize(n_vis + 8);
            tl_ex.resize(n_vis + 8);
        }
        if ((int64_t) tl_vd.size() < DV*8) {
            tl_vd.resize(DV*8);
            tl_ti.resize(DV*8);
        }
        float   * XR   = tl_xr.data();
        float   * DJ   = tl_dj.data();     // the scales of the blocks of every visible cell, 16 a cell (nvfp4: of the halves)
        float   * PM   = tl_pm.data();     // the largest probability of a cell, then its size
        double  * VKQd = tl_vd.data();
        int32_t * TI   = tl_ti.data();     // the int32 sums of the groups of a class
        int32_t * ord  = tl_ord.data();
        uint8_t * ex   = tl_ex.data();
        const bool one_pass = mc_fa_qsa_pv8_1p_enabled();
        const int nbv = (int) (DV/32);
        uint8_t vt[G/4][256*4];      // [4 cells][value position] one byte of each cell, ^ 0x80
        uint8_t wh[2][G/4][32];      // per block (nvfp4: and half), [4 cells][head][4]: the high and the low 7 bits of the weights
        uint8_t wl[2][G/4][32];
        const float * ue_lut = vnv ? fa_ue4m3_lut() : nullptr;
        const __m256i c80 = _mm256_set1_epi8((char) 0x80);

        for (int64_t ih = 0; ih < n_head_kv; ++ih) {
            const char * k_base = (const char *) k->data + ih*k->nb[2] + ik3*k->nb[3];
            const char * v_base = (const char *) v->data + ih*v->nb[2] + iv3*v->nb[3];
            for (int64_t h0 = ih*rk2; h0 < (ih + 1)*rk2; h0 += 8) {
                for (int l = 0; l < 8; ++l) {
                    const float * pq = (const float *) ((const char *) q->data + i1*q->nb[1] + (h0 + l)*q->nb[2] + iq3*q->nb[3]);
                    for (int64_t dk = 0; dk < DK; ++dk) {
                        Qt[dk*8 + l] = pq[dk];
                    }
                }
                if (qk8) {
                    mc_fa_qsa_qk8_pack(Qt, DK, Qi, Qd, Qoff, Qs16);
                }

                // QK on all the visible cells
                for (int64_t j = 0; j < n_vis; ) {
                    const int nc = n_vis - j >= 8 ? 8 : (n_vis - j >= 4 ? 4 : 1);
                    if (qk8) {
                        const char * kr[8];
                        for (int i = 0; i < nc; ++i) {
                            kr[i] = k_base + vis[j + i]*k->nb[1];
                        }
                        if (nc == 8) {
                            mc_fa_qsa_qk8_kt<8>(kt, Qi, Qd, Qoff, Qs16, kr, DK, XR + j*8);
                        } else if (nc == 4) {
                            mc_fa_qsa_qk8_kt<4>(kt, Qi, Qd, Qoff, Qs16, kr, DK, XR + j*8);
                        } else {
                            mc_fa_qsa_qk8_kt<1>(kt, Qi, Qd, Qoff, Qs16, kr, DK, XR + j*8);
                        }
                    } else {
                        for (int i = 0; i < nc; ++i) {
                            mc_fa_qsa_load_row(k->type, k_base + vis[j + i]*k->nb[1], Kf + i*ks, DK);
                        }
                        if (nc == 8) {
                            mc_fa_qsa_qk<8>(Qt, Kf, DK, ks, XR + j*8);
                        } else if (nc == 4) {
                            mc_fa_qsa_qk<4>(Qt, Kf, DK, ks, XR + j*8);
                        } else {
                            mc_fa_qsa_qk<1>(Qt, Kf, DK, ks, XR + j*8);
                        }
                    }
                    j += nc;
                }

                // scale, mask, max; the probabilities, their sum, and the largest of a cell's 8 probabilities
                __m256 Mv = _mm256_set1_ps(-INFINITY);
                for (int64_t j = 0; j < n_vis; ++j) {
                    const __m256 x = _mm256_fmadd_ps(_mm256_loadu_ps(XR + j*8), vscale, _mm256_set1_ps(vism[j]));
                    _mm256_storeu_ps(XR + j*8, x);
                    Mv = _mm256_max_ps(Mv, x);
                }
                __m256d s_lo = _mm256_setzero_pd();
                __m256d s_hi = _mm256_setzero_pd();
                for (int64_t j = 0; j < n_vis; ++j) {
                    const __m256 pr = ggml_v_expf(_mm256_sub_ps(_mm256_loadu_ps(XR + j*8), Mv));
                    _mm256_storeu_ps(XR + j*8, pr);
                    s_lo = _mm256_add_pd(s_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(pr)));
                    s_hi = _mm256_add_pd(s_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(pr, 1)));
                    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(pr), _mm256_extractf128_ps(pr, 1));
                    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
                    m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
                    PM[j] = _mm_cvtss_f32(m4);
                }
                // the scales of every cell's blocks, and the size of a cell: its largest probability x its largest scale
                float M = 0.0f;
                for (int64_t j = 0; j < n_vis; ++j) {
                    const char * r = v_base + vis[j]*v->nb[1];
                    __m256 d;
                    if (vnv) {
                        float dd[16] = {};
                        for (int g = 0; g < 2*nbv; ++g) {
                            dd[g] = ue_lut[((const block_nvfp4 *) r)[g/4].d[g % 4]];
                        }
                        const __m256 d0 = _mm256_loadu_ps(dd);
                        const __m256 d1 = _mm256_loadu_ps(dd + 8);
                        _mm256_storeu_ps(DJ + j*16, d0);
                        _mm256_storeu_ps(DJ + j*16 + 8, d1);
                        d = _mm256_max_ps(d0, d1);
                    } else {
                        uint16_t hd[8] = {};
                        for (int b = 0; b < nbv; ++b) {
                            if (v4) {
                                // a q4_0 scale can be negative (d = max / -8): |d| here, the values flipped in vrow
                                memcpy(hd + b, &((const block_q4_0 *) r)[b].d, sizeof(uint16_t));
                                hd[b] &= 0x7FFF;
                            } else {
                                memcpy(hd + b, &((const block_q8_0 *) r)[b].d, sizeof(uint16_t));
                            }
                        }
                        d = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) hd));
                        _mm256_storeu_ps(DJ + j*16, d);
                    }
                    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(d), _mm256_extractf128_ps(d, 1));
                    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
                    m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
                    const float m = PM[j] * _mm_cvtss_f32(m4);
                    PM[j] = m;
                    M = m > M ? m : M;
                }
                // the class of a cell: how many binary orders its size is under the row's largest, 0..emax (the smaller
                // cells go in the last class). A class has the bound 2^(exponent of the largest + 1 - class), over every
                // weight of its cells; a counting sort by class. emax: a cell adds less than 2^21 units of its class to a
                // value, so n_vis cells stay under 2^53 units of the last class and the double sums below are exact,
                // whatever the order of the cells
                int emax = 31;
                while (emax > 5 && n_vis > ((int64_t) 1 << (32 - emax))) {
                    emax--;
                }
                uint32_t bM;
                memcpy(&bM, &M, sizeof(bM));
                const int eM = (int) (bM >> 23);
                int32_t st[33] = {};
                for (int64_t j = 0; j < n_vis; ++j) {
                    uint32_t bm;
                    memcpy(&bm, &PM[j], sizeof(bm));
                    const int e2 = eM - (int) (bm >> 23);
                    ex[j] = (uint8_t) (e2 < 0 ? 0 : (e2 > emax ? emax : e2));
                    st[ex[j] + 1]++;
                }
                for (int i = 0; i < 32; ++i) {
                    st[i + 1] += st[i];
                }
                {
                    int32_t cnt[32];
                    memcpy(cnt, st, sizeof(cnt));
                    for (int64_t j = 0; j < n_vis; ++j) {
                        ord[cnt[ex[j]]++] = (int32_t) j;
                    }
                }

                // the sums, in double and in units of 2^(eM - 126) / 16383: the integers of the groups are exact in it.
                // The groups of a class add up in int32 first (TI, 15 groups at most: 15 x 64 cells x 2^21 < 2^31)
                memset(VKQd, 0, DV*8*sizeof(double));
                for (int e = 0; e <= emax && M > 0.0f; ++e) {
                  if (st[e] == st[e + 1]) {
                      continue;
                  }
                  const float Be = ldexpf(1.0f, eM - 126 - e);
                  if (!(Be >= 1e-30f)) {
                      break;      // a row whose largest weight is itself next to nothing
                  }
                  // one weight per cell in the classes under 2^-5 of the row's largest
                  const bool one = one_pass && e >= 5;
                  const __m256d ue = _mm256_set1_pd(ldexp(one ? 129.0 : 1.0, -e));     // 16383 = 127 * 129
                  int ng = 0;
                  memset(TI, 0, DV*8*sizeof(int32_t));
                  for (int64_t g0 = st[e]; g0 < st[e + 1]; g0 += G) {
                    const int n  = (int) std::min<int64_t>(G, st[e + 1] - g0);
                    const int nq = (n + 3)/4;
                    const char * vr[G];
                    const float * pr[G];
                    const float * dj[G];
                    for (int i = 0; i < n; ++i) {
                        vr[i] = v_base + vis[ord[g0 + i]]*v->nb[1];
                        pr[i] = XR + (int64_t) ord[g0 + i]*8;
                        dj[i] = DJ + (int64_t) ord[g0 + i]*16;
                    }
                    for (int i = n; i < 4*nq; ++i) {
                        vr[i] = vr[n - 1];
                    }

                    // the rows of 4 cells, one value of each per dword; the positions p of a block hold the values
                    // (p & 4 ? 16 : 0) + (p >> 3)*4 + (p & 3). Unsigned values: q8_0 ^ 0x80, or the q4_0 nibbles in
                    // value order (low nibbles 0..15, high 16..31), offset 8 instead of 128, or nvfp4 2 x E2M1 + 12
                    // (offset 12)
                    const __m128i m4x = _mm_set1_epi8(0x0F);
                    auto vrow = [&](int i, int b) -> __m256i {
                        if (vnv) {
                            __m256 dummy;
                            return _mm256_add_epi8(fa_avx2_row_chunk_i8<2>(vr[i], b, &dummy, ue_lut), _mm256_set1_epi8(12));
                        }
                        if (v4) {
                            // the weights take |d| (they must be >= 0): with d < 0 the value (n - 8) d is (16 - n - 8) |d|
                            const block_q4_0 * bb = (const block_q4_0 *) vr[i] + b;
                            const __m128i x = _mm_loadu_si128((const __m128i *) bb->qs);
                            const __m256i u = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(x, 4), m4x), _mm_and_si128(x, m4x));
                            uint16_t dh;
                            memcpy(&dh, &bb->d, sizeof(dh));
                            const __m256i neg = _mm256_set1_epi8((char) -(int) (dh >> 15));
                            return _mm256_blendv_epi8(u, _mm256_sub_epi8(_mm256_set1_epi8(16), u), neg);
                        }
                        return _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) ((const block_q8_0 *) vr[i] + b)->qs), c80);
                    };
                    for (int qd = 0; qd < nq; ++qd) {
                        for (int b = 0; b < nbv; ++b) {
                            const __m256i r0 = vrow(4*qd + 0, b);
                            const __m256i r1 = vrow(4*qd + 1, b);
                            const __m256i r2 = vrow(4*qd + 2, b);
                            const __m256i r3 = vrow(4*qd + 3, b);
                            const __m256i t0 = _mm256_unpacklo_epi8(r0, r1);
                            const __m256i t1 = _mm256_unpackhi_epi8(r0, r1);
                            const __m256i t2 = _mm256_unpacklo_epi8(r2, r3);
                            const __m256i t3 = _mm256_unpackhi_epi8(r2, r3);
                            uint8_t * o = vt[qd] + b*128;
                            _mm256_storeu_si256((__m256i *) (o +  0), _mm256_unpacklo_epi16(t0, t2));
                            _mm256_storeu_si256((__m256i *) (o + 32), _mm256_unpackhi_epi16(t0, t2));
                            _mm256_storeu_si256((__m256i *) (o + 64), _mm256_unpacklo_epi16(t1, t3));
                            _mm256_storeu_si256((__m256i *) (o + 96), _mm256_unpackhi_epi16(t1, t3));
                        }
                    }

                    for (int b = 0; b < nbv; ++b) {
                        if (one) {
                            // w = round(p * d / bound * 127), the cells past n are 0; nvfp4: per half block
                            const __m256 inv1 = _mm256_set1_ps(127.0f / Be);
                            __m256i corr1[2];
                            for (int hh = 0; hh < (vnv ? 2 : 1); ++hh) {
                                const int di = vnv ? 2*b + hh : b;
                                __m256i sw1 = _mm256_setzero_si256();
                                for (int qd = 0; qd < nq; ++qd) {
                                    __m256i lo = _mm256_setzero_si256();
                                    for (int c = 3; c >= 0; --c) {
                                        const int i = 4*qd + c;
                                        __m256i w = _mm256_setzero_si256();
                                        if (i < n) {
                                            w = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(pr[i]), _mm256_set1_ps(dj[i][di])), inv1));
                                        }
                                        sw1 = _mm256_add_epi32(sw1, w);
                                        lo = _mm256_or_si256(_mm256_slli_epi32(lo, 8), w);
                                    }
                                    _mm256_storeu_si256((__m256i *) wl[hh][qd], lo);
                                }
                                corr1[hh] = vnv ? _mm256_add_epi32(_mm256_slli_epi32(sw1, 3), _mm256_slli_epi32(sw1, 2))
                                          : v4  ? _mm256_slli_epi32(sw1, 3) : _mm256_slli_epi32(sw1, 7);
                            }
                            for (int kq = 0; kq < 8; ++kq) {
                                const int hs = vnv ? (kq & 1) : 0;      // kq odd: the values 16..31 of the block
                                __m256i al[4];
                                for (int i = 0; i < 4; ++i) {
                                    al[i] = _mm256_setzero_si256();
                                }
                                for (int qd = 0; qd < nq; ++qd) {
                                    const float * pv = (const float *) (vt[qd] + b*128 + kq*16);
                                    const __m256i wv = _mm256_loadu_si256((const __m256i *) wl[hs][qd]);
                                    for (int i = 0; i < 4; ++i) {
                                        al[i] = _mm256_dpbusd_avx_epi32(al[i], _mm256_castps_si256(_mm256_broadcast_ss(pv + i)), wv);
                                    }
                                }
                                int32_t * o = TI + (b*32 + ((kq & 1) ? 16 : 0) + (kq >> 1)*4)*8;
                                for (int i = 0; i < 4; ++i) {
                                    const __m256i t = _mm256_sub_epi32(al[i], corr1[hs]);
                                    _mm256_storeu_si256((__m256i *) (o + i*8), _mm256_add_epi32(t, _mm256_loadu_si256((const __m256i *) (o + i*8))));
                                }
                            }
                            continue;
                        }
                        // w = round(p * d / bound * 16383) in two 7-bit halves; nvfp4: per half block
                        const __m256  inv = _mm256_set1_ps(16383.0f / Be);
                        const __m256i m7  = _mm256_set1_epi32(127);
                        __m256i corr[2];
                        for (int hh = 0; hh < (vnv ? 2 : 1); ++hh) {
                            const int di = vnv ? 2*b + hh : b;
                            __m256i sw = _mm256_setzero_si256();
                            for (int qd = 0; qd < nq; ++qd) {
                                __m256i lo = _mm256_setzero_si256();
                                __m256i hi = _mm256_setzero_si256();
                                for (int c = 3; c >= 0; --c) {
                                    const int i = 4*qd + c;
                                    __m256i w = _mm256_setzero_si256();
                                    if (i < n) {
                                        w = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(pr[i]), _mm256_set1_ps(dj[i][di])), inv));
                                    }
                                    sw = _mm256_add_epi32(sw, w);
                                    lo = _mm256_or_si256(_mm256_slli_epi32(lo, 8), _mm256_and_si256(w, m7));
                                    hi = _mm256_or_si256(_mm256_slli_epi32(hi, 8), _mm256_srli_epi32(w, 7));
                                }
                                _mm256_storeu_si256((__m256i *) wl[hh][qd], lo);
                                _mm256_storeu_si256((__m256i *) wh[hh][qd], hi);
                            }
                            corr[hh] = vnv ? _mm256_add_epi32(_mm256_slli_epi32(sw, 3), _mm256_slli_epi32(sw, 2))
                                     : v4  ? _mm256_slli_epi32(sw, 3) : _mm256_slli_epi32(sw, 7);
                        }

                        // 4 values at a time: 2 vpdpbusd per 4 cells and value
                        for (int kq = 0; kq < 8; ++kq) {
                            const int hs = vnv ? (kq & 1) : 0;
                            __m256i ah[4], al[4];
                            for (int i = 0; i < 4; ++i) {
                                ah[i] = _mm256_setzero_si256();
                                al[i] = _mm256_setzero_si256();
                            }
                            for (int qd = 0; qd < nq; ++qd) {
                                const float * pv = (const float *) (vt[qd] + b*128 + kq*16);
                                for (int i = 0; i < 4; ++i) {
                                    const __m256i vb = _mm256_castps_si256(_mm256_broadcast_ss(pv + i));
                                    ah[i] = _mm256_dpbusd_avx_epi32(ah[i], vb, _mm256_loadu_si256((const __m256i *) wh[hs][qd]));
                                    al[i] = _mm256_dpbusd_avx_epi32(al[i], vb, _mm256_loadu_si256((const __m256i *) wl[hs][qd]));
                                }
                            }
                            int32_t * o = TI + (b*32 + ((kq & 1) ? 16 : 0) + (kq >> 1)*4)*8;
                            for (int i = 0; i < 4; ++i) {
                                const __m256i t = _mm256_sub_epi32(_mm256_add_epi32(_mm256_slli_epi32(ah[i], 7), al[i]), corr[hs]);
                                _mm256_storeu_si256((__m256i *) (o + i*8), _mm256_add_epi32(t, _mm256_loadu_si256((const __m256i *) (o + i*8))));
                            }
                        }
                    }
                    if (++ng == 15 || g0 + G >= st[e + 1]) {
                        for (int64_t i = 0; i < DV*8; i += 4) {
                            const __m256d t = _mm256_cvtepi32_pd(_mm_loadu_si128((const __m128i *) (TI + i)));
                            _mm256_storeu_pd(VKQd + i, _mm256_fmadd_pd(t, ue, _mm256_loadu_pd(VKQd + i)));
                        }
                        if (g0 + G < st[e + 1]) {
                            memset(TI, 0, DV*8*sizeof(int32_t));
                        }
                        ng = 0;
                    }
                  }
                }

                // unit / S and the output rows
                double S[8];
                _mm256_storeu_pd(S, s_lo);
                _mm256_storeu_pd(S + 4, s_hi);
                const double unit = M > 0.0f ? ldexp(1.0, eM - 126) / 16383.0 : 0.0;
                for (int l = 0; l < 8; ++l) {
                    const double k = S[l] == 0.0 ? 0.0 : unit / S[l];
                    const int64_t iq2 = h0 + l;
                    float * row = out ? out + iq2*DV
                                      : (float *) ((char *) dst->data + (iq3*dst->ne[2]*dst->ne[1] + iq2 + i1*dst->ne[1])*dst->nb[1]);
                    for (int64_t d = 0; d < DV; ++d) {
                        row[d] = (float) (VKQd[d*8 + l] * k);
                    }
                }
            }
        }
        return;
    }
#endif

    for (int64_t ih = 0; ih < n_head_kv; ++ih) {
        const char * k_base = (const char *) k->data + ih*k->nb[2] + ik3*k->nb[3];
        const char * v_base = (const char *) v->data + ih*v->nb[2] + iv3*v->nb[3];
        for (int64_t h0 = ih*rk2; h0 < (ih + 1)*rk2; h0 += 8) {
            for (int l = 0; l < 8; ++l) {
                const float * pq = (const float *) ((const char *) q->data + i1*q->nb[1] + (h0 + l)*q->nb[2] + iq3*q->nb[3]);
                for (int64_t dk = 0; dk < DK; ++dk) {
                    Qt[dk*8 + l] = pq[dk];
                }
            }
#if MC_FA_QSA_QK8_BUILT
            if (qk8) {
                mc_fa_qsa_qk8_pack(Qt, DK, Qi, Qd, Qoff, Qs16);
            }
#endif
            memset(VKQt, 0, DV*8*sizeof(float));
            __m256 Mv = _mm256_set1_ps(-INFINITY);
            __m256 Sv = _mm256_setzero_ps();

            for (int64_t a = 0; a < n_vis; ) {
                const int32_t tile = vis[a] / KV_TILE_SZ;
                int64_t e = a + 1;
                while (e < n_vis && vis[e] / KV_TILE_SZ == tile) {
                    e++;
                }
                const int m = (int) (e - a);

                // QK on the visible cells of the tile
                int j = 0;
                while (j < m) {
                    const int nc = m - j >= 8 ? 8 : (m - j >= 4 ? 4 : 1);
#if MC_FA_QSA_QK8_BUILT
                    if (qk8) {
                        const char * kr[8];
                        for (int i = 0; i < nc; ++i) {
                            kr[i] = k_base + vis[a + j + i]*k->nb[1];
                        }
                        if (nc == 8) {
                            mc_fa_qsa_qk8_kt<8>(kt, Qi, Qd, Qoff, Qs16, kr, DK, X + j*8);
                        } else if (nc == 4) {
                            mc_fa_qsa_qk8_kt<4>(kt, Qi, Qd, Qoff, Qs16, kr, DK, X + j*8);
                        } else {
                            mc_fa_qsa_qk8_kt<1>(kt, Qi, Qd, Qoff, Qs16, kr, DK, X + j*8);
                        }
                        j += nc;
                        continue;
                    }
#endif
                    for (int i = 0; i < nc; ++i) {
                        mc_fa_qsa_load_row(k->type, k_base + vis[a + j + i]*k->nb[1], Kf + i*ks, DK);
                    }
                    if (nc == 8) {
                        mc_fa_qsa_qk<8>(Qt, Kf, DK, ks, X + j*8);
                    } else if (nc == 4) {
                        mc_fa_qsa_qk<4>(Qt, Kf, DK, ks, X + j*8);
                    } else {
                        mc_fa_qsa_qk<1>(Qt, Kf, DK, ks, X + j*8);
                    }
                    j += nc;
                }

                // scale, mask, tile max
                __m256 tmax = _mm256_set1_ps(-INFINITY);
                for (j = 0; j < m; ++j) {
                    __m256 x = _mm256_mul_ps(_mm256_loadu_ps(X + j*8), vscale);
                    __asm__("" : "+x"(x));
                    x = _mm256_add_ps(x, _mm256_set1_ps(vism[a + j]));
                    _mm256_storeu_ps(X + j*8, x);
                    tmax = _mm256_max_ps(tmax, x);
                }

                // rescale the heads whose max grows
                const __m256 Mnew = _mm256_max_ps(Mv, tmax);
                const int grow = _mm256_movemask_ps(_mm256_cmp_ps(Mnew, Mv, _CMP_GT_OQ));
                if (grow) {
                    float mo[8], mn[8], arg[8], ms[8];
                    _mm256_storeu_ps(mo, Mv);
                    _mm256_storeu_ps(mn, Mnew);
                    int n_arg = 0;
                    for (int l = 0; l < 8; ++l) {
                        if ((grow >> l) & 1) {
                            arg[n_arg++] = mo[l] - mn[l];
                        }
                    }
                    float ex[8];
                    if (exact) {
                        mc_fa_expf_exact(arg, ex, n_arg);
                    } else {
                        for (int i = 0; i < n_arg; ++i) {
                            ex[i] = expf(arg[i]);
                        }
                    }
                    for (int l = 0, i = 0; l < 8; ++l) {
                        ms[l] = ((grow >> l) & 1) ? ex[i++] : 1.0f;
                    }
                    const __m256 msv = _mm256_loadu_ps(ms);
                    for (int64_t d = 0; d < DV; ++d) {
                        _mm256_storeu_ps(VKQt + d*8, _mm256_mul_ps(_mm256_loadu_ps(VKQt + d*8), msv));
                    }
                    Sv = _mm256_mul_ps(Sv, msv);
                }
                Mv = Mnew;

                // the probabilities, and the tile sum by 8 columns as ggml_vec_soft_max_f32 adds them
                for (j = 0; j < m; ++j) {
                    _mm256_storeu_ps(X + j*8, ggml_v_expf(_mm256_sub_ps(_mm256_loadu_ps(X + j*8), Mnew)));
                }
                __m256d s_lo = _mm256_setzero_pd();
                __m256d s_hi = _mm256_setzero_pd();
                for (j = 0; j < m; ) {
                    const int32_t chunk = vis[a + j] / 8;
                    __m256 E[8];
                    for (int i = 0; i < 8; ++i) {
                        E[i] = _mm256_setzero_ps();
                    }
                    for (; j < m && vis[a + j] / 8 == chunk; ++j) {
                        E[vis[a + j] & 7] = _mm256_loadu_ps(X + j*8);
                    }
                    const __m256 t = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(E[0], E[4]), _mm256_add_ps(E[2], E[6])),
                                                   _mm256_add_ps(_mm256_add_ps(E[1], E[5]), _mm256_add_ps(E[3], E[7])));
                    s_lo = _mm256_add_pd(s_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(t)));
                    s_hi = _mm256_add_pd(s_hi, _mm256_cvtps_pd(_mm256_extractf128_ps(t, 1)));
                }
                s_lo = _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(Sv)), s_lo);
                s_hi = _mm256_add_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(Sv, 1)), s_hi);
                Sv = _mm256_set_m128(_mm256_cvtpd_ps(s_hi), _mm256_cvtpd_ps(s_lo));

                // PV on the visible cells, in cell order (VB rows at a time, each element's chain goes on in VKQt)
                for (int j0 = 0; j0 < m; j0 += VB) {
                    const int nr = std::min(VB, m - j0);
                    for (int i = 0; i < nr; ++i) {
                        mc_fa_qsa_load_row(v->type, v_base + vis[a + j0 + i]*v->nb[1], Vf + i*vs, DV);
                    }
                    for (int64_t d0 = 0; d0 < DV; d0 += 8) {
                        __m256 acc[8];
                        for (int i = 0; i < 8; ++i) {
                            acc[i] = _mm256_loadu_ps(VKQt + (d0 + i)*8);
                        }
                        for (int jj = 0; jj < nr; ++jj) {
                            const __m256 p = _mm256_loadu_ps(X + (j0 + jj)*8);
                            const float * vr = Vf + jj*vs + d0;
                            for (int i = 0; i < 8; ++i) {
                                acc[i] = _mm256_fmadd_ps(p, _mm256_broadcast_ss(vr + i), acc[i]);
                            }
                        }
                        for (int i = 0; i < 8; ++i) {
                            _mm256_storeu_ps(VKQt + (d0 + i)*8, acc[i]);
                        }
                    }
                }

                a = e;
            }

            // 1/S and the output rows
            float S[8];
            _mm256_storeu_ps(S, Sv);
            for (int l = 0; l < 8; ++l) {
                const float S_inv = S[l] == 0.0f ? 0.0f : 1.0f / S[l];
                const int64_t iq2 = h0 + l;
                float * row = out ? out + iq2*DV
                                  : (float *) ((char *) dst->data + (iq3*dst->ne[2]*dst->ne[1] + iq2 + i1*dst->ne[1])*dst->nb[1]);
                for (int64_t d = 0; d < DV; ++d) {
                    row[d] = VKQt[d*8 + l] * S_inv;
                }
            }
        }
    }
}
#endif

static void ggml_compute_forward_flash_attn_ext_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int64_t DK = nek0;
    const int64_t DV = nev0;
    const int64_t N  = neq1;


    GGML_ASSERT(ne0 == DV);
    GGML_ASSERT(ne2 == N);

    GGML_ASSERT(q->type == GGML_TYPE_F32);

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbv0 == ggml_type_size(v->type));

    GGML_ASSERT(neq0 == DK);
    GGML_ASSERT(nek0 == DK);
    GGML_ASSERT(nev0 == DV);

    GGML_ASSERT(neq1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int ith = params->ith;
    const int nth = params->nth;

    // When use_ref is set, force the vec-only reference implementation (no tiling, no KV-chunking)
    const bool use_ref = params->use_ref;

    // with kv_rows the loops run over the mask columns
    const ggml_tensor * kv_rows = dst->src[5];
    const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : nek1;

    const bool kv_is_f32_or_f16 = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);
    const ggml_type k_vd_type = ggml_get_type_traits_cpu(k->type)->vec_dot_type;
    const bool kv_is_quant_ok = (ggml_get_type_traits_cpu(k->type)->vec_dot != nullptr) &&
                                (ggml_get_type_traits_cpu(k_vd_type)->from_float != nullptr) &&
                                (ggml_row_size(k_vd_type, DK) <= (size_t) (DK * sizeof(float))) &&
                                (v->type == GGML_TYPE_F32 || ggml_get_type_traits(v->type)->to_float != nullptr);
    static const int split_kv_quant_mode = []() {
        const char * e = getenv("LLAMA_MODCHIP_SPLIT_KV_QUANT");
        return e ? atoi(e) : 1;
    }();
    // llama-modchip v3.2: unlock quantized & heterogeneous (e.g. Q8_0/Q4_0) Split-KV decode parallelism
    // when query heads < threads OR uneven head-to-thread division at long context (nek1 >= 2048).
    // Set LLAMA_MODCHIP_SPLIT_KV_QUANT=0 for v3.1.1 baseline, =2 to force Split-KV across all nek1 >= 512 decode.
    const bool split_kv_types_ok = (kv_is_f32_or_f16 && k->type == v->type) ||
                                   (split_kv_quant_mode > 0 && kv_is_quant_ok);

    const int64_t rk2 = neq2 / nek2;
    const int64_t rk3 = neq3 / nek3;
    const int64_t rv2 = neq2 / nev2;
    const int64_t rv3 = neq3 / nev3;

    const bool is_mla_mqa = (DK == 512 && DV == 512 && nek2 == 1 && nev2 == 1 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && kv_rows == nullptr);
    const bool disable_chunking_numa = ggml_is_numa();

    // Default (LLAMA_MODCHIP_GQA_FA=1) enables GQA batching strictly on AVX2+FMA+F16C without AVX-512
    // so AVX-512 (including L3 NTA Window=2048 streaming & tiled prefill), ARM/SVE/NEON, RISC-V, and MSVC stay 100% untouched.
    // Set LLAMA_MODCHIP_GQA_FA=0 to disable everywhere, or =2 to opt in on non-AVX2 ISAs.
    static const bool gqa_fa_active = ggml_fa_gqa_is_active();

    // Dynamic GQA-batched decode path (neq1 == 1, or up to MODCHIP_FA_GQA_ROWS rows): shares K/V/mask across GQA heads
    // and dynamically balances KV chunks across heterogeneous (P+E) cores.
    // Preserves DeepSeek MLA AVX-512 kernel (!is_mla_mqa) and runtime SWA (!fa_runtime_swa_active()).
    static const int64_t gqa_rows_max = ggml_fa_gqa_rows();
    const bool gqa_decode_ok = gqa_fa_active && !use_ref && !is_mla_mqa && !fa_runtime_swa_active() &&
                               (neq1 == 1 || (neq1 <= gqa_rows_max && neq3 == 1)) && (q->type == GGML_TYPE_F32) &&
                               kv_is_quant_ok && (DK <= 512 && DV <= 512) &&
                               (rk2 == rv2 && rk3 == rv3) &&
                               (dst->src[6] == nullptr || mc_fa_gqa_bias_enabled());

    if (gqa_decode_ok) {
        const int64_t g_blk  = std::min<int64_t>(GGML_FA_GQA_MAX, rk2);
        const int64_t ng     = (rk2 + g_blk - 1) / g_blk;
        const int64_t n_base = neq1 * neq3 * nek2 * ng;

        int64_t n_kv_chunks = 1;
        int64_t chunk_size  = n_kv_cols;
        const bool can_kv_split = (neq3 == 1) && (nth > 1) && !disable_chunking_numa &&
                                  (n_kv_cols >= 512) && split_kv_types_ok &&
                                  (split_kv_quant_mode >= 2 || n_base < nth * 4 || n_kv_cols >= 2048);
        if (can_kv_split) {
            const int64_t target = std::min<int64_t>(nth, std::max<int64_t>(1, (nth * 4 + n_base - 1) / n_base));
            if (target > 1) {
                chunk_size  = GGML_PAD((n_kv_cols + target - 1) / target, 8);
                n_kv_chunks = (n_kv_cols + chunk_size - 1) / chunk_size;
            }
        }
        GGML_ASSERT(n_kv_chunks <= nth);

        float * partials_base = n_kv_chunks > 1
            ? (float *) params->wdata + nth * (DK + 2*DV + CACHE_LINE_SIZE_F32)
            : nullptr;

        const int64_t total_tasks = n_base * n_kv_chunks;
#if GGML_FA_USE_AVX2
        const bool head_fastest = mc_fa_dec_order_enabled();
#else
        const bool head_fastest = false;
#endif
        auto run_decode_task = [&](int64_t t) {
            int64_t chunk_idx, ig, ik2;
            if (head_fastest) {
                ig        = t % ng;          t /= ng;
                ik2       = t % nek2;        t /= nek2;
                chunk_idx = t % n_kv_chunks; t /= n_kv_chunks;
            } else {
                chunk_idx = t % n_kv_chunks; t /= n_kv_chunks;
                ig        = t % ng;          t /= ng;
                ik2       = t % nek2;        t /= nek2;
            }
            const int64_t iq1       = t % neq1;        t /= neq1;
            const int64_t iq3       = t;
            const int64_t g0        = ig * g_blk;
            const int64_t h0        = ik2 * rk2 + g0;
            const int     g_cnt     = (int) std::min<int64_t>(g_blk, rk2 - g0);
            const int64_t ic_start  = chunk_idx * chunk_size;
            const int64_t ic_end    = std::min<int64_t>(ic_start + chunk_size, n_kv_cols);
            ggml_compute_forward_flash_attn_ext_f16_gqa_chunk(
                params, dst, iq3, iq1, ik2, h0, g_cnt, ic_start, ic_end,
                partials_base, chunk_idx, n_kv_chunks);
        };

        if (disable_chunking_numa || total_tasks <= nth) {
            for (int64_t t = ith; t < total_tasks; t += nth) {
                run_decode_task(t);
            }
        } else {
            if (ith == 0) {
                ggml_threadpool_chunk_set(params->threadpool, nth);
            }
            ggml_barrier(params->threadpool);

            int current_task = ith;
            while (current_task < total_tasks) {
                run_decode_task(current_task);
                current_task = ggml_threadpool_chunk_add(params->threadpool, 1);
            }
        }

        if (n_kv_chunks > 1) {
            ggml_barrier(params->threadpool);
            ggml_flash_attn_ext_reduce_partials(params, dst, n_kv_chunks, chunk_size, n_kv_cols);
        }
        return;
    }

    const bool split_kv_shape_ok = (split_kv_quant_mode >= 2)
                                 ? (nth > 1)
                                 : (neq2 < nth || (split_kv_quant_mode > 0 && nth > 1 && nek1 >= 2048 && (neq2 % nth != 0)));
    const bool use_split_kv_path = !use_ref && !kv_rows && (neq1 == 1 && neq3 == 1) &&
                                   split_kv_types_ok && q->type == GGML_TYPE_F32 && nek1 >= 512 && split_kv_shape_ok;

    if (use_split_kv_path) {
        const int64_t chunk_size = (nek1 + nth - 1) / nth;

        // Partials buffer layout: [q_head][kv_chunk][M, S, VKQ]
        const int64_t partial_size  = 2 + DV;
        float *       partials_base = (float *) params->wdata + nth * (DK + 2*DV + CACHE_LINE_SIZE_F32);

        const int64_t ic_start = ith * chunk_size;
        const int64_t ic_end   = std::min(ic_start + chunk_size, nek1);

        const int64_t partial_stride = nth * partial_size;
        float *       chunk_partials = partials_base + ith * partial_size;

        if (ic_start < nek1) {
            for (int64_t q_head = 0; q_head < neq2; q_head++) {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(
                    params, dst, q_head, q_head + 1, ic_start, ic_end,
                    chunk_partials, partial_stride);
            }
        } else {
            for (int64_t q_head = 0; q_head < neq2; q_head++) {
                float * q_partials = chunk_partials + q_head * partial_stride;
                q_partials[0] = -INFINITY;  // M
                q_partials[1] = 0.0f;       // S
            }
        }

        ggml_barrier(params->threadpool);
        ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk_size, nek1);
        return;
    }

    static constexpr int64_t Q_TILE_SZ = ggml_fa_tile_config::Q;
    static const int tiled_kv_quant_enabled = []() {
        const char * e = getenv("LLAMA_MODCHIP_TILED_KV_QUANT");
        return e ? atoi(e) : 1;
    }();
    const auto * k_traits = ggml_get_type_traits(k->type);
    const auto * v_traits = ggml_get_type_traits(v->type);
    const bool kv_tiled_quant_ok =
        tiled_kv_quant_enabled > 0 &&
        (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16 || (k_traits->to_float != nullptr && (DK % k_traits->blck_size) == 0)) &&
        (v->type == GGML_TYPE_F32 || v->type == GGML_TYPE_F16 || (v_traits->to_float != nullptr && (DV % v_traits->blck_size) == 0));
    bool use_tiled = !use_ref && !is_mla_mqa &&
                           (q->type == GGML_TYPE_F32 &&
                            ((kv_is_f32_or_f16 && k->type == v->type) || kv_tiled_quant_ok) &&
                            neq1 >= Q_TILE_SZ);
#if defined(GGML_SIMD) && !defined(__x86_64__) && !defined(_M_X64)
#if defined(__ARM_FEATURE_SVE)
    const int64_t f32_epr = svcntw();
#else
    const int64_t f32_epr = GGML_F32_EPR;
#endif
    use_tiled &= (DV % f32_epr == 0);
#endif

#if GGML_FA_USE_AVX2
    // modchip: see mc_fa_qsa_mid_enabled
    if (gqa_fa_active && !use_ref && !is_mla_mqa && q->type == GGML_TYPE_F32 && neq1 > 1 && neq1 < Q_TILE_SZ &&
        mc_fa_qsa_mid_enabled() && mc_fa_qsa_rows_mode() == 1 && mc_fa_qsa_rows_ok(dst) &&
        mc_fa_qsa_n_visible(dst->src[3], neq1 - 1, 0, nek1)*10 <= nek1*6) {
        mc_fa_qsa_rows_run(params, dst, disable_chunking_numa);
        return;
    }
#endif

    if (use_tiled && gqa_fa_active) {
#if GGML_FA_USE_AVX2
        // modchip: the kq_mask_qsa masks one query row at a time on its visible cells (see mc_fa_qsa_rows_mode)
        const int qsa_rows = mc_fa_qsa_rows_mode() > 0 && mc_fa_qsa_rows_ok(dst) ? mc_fa_qsa_rows_mode() : 0;
        // while the last row sees more than 60% of the cells (the first 2-3k of a prompt, before the selection is a
        // small part of the context) the tiled FA is faster: its K/V conversion serves 64 rows and 4 heads
        if (qsa_rows == 1 && mc_fa_qsa_n_visible(dst->src[3], neq1 - 1, 0, nek1)*10 <= nek1*6) {
            mc_fa_qsa_rows_run(params, dst, disable_chunking_numa);
            return;
        }
#endif
        const int64_t gqa_blk_alloc = ggml_fa_gqa_blk(neq1, neq2, nek2, nev2, neq3, nek3, nev3);
        int64_t       gqa_blk       = gqa_blk_alloc;
        const int64_t n_q_tiles     = (neq1 + Q_TILE_SZ - 1) / Q_TILE_SZ;
        while (gqa_blk > 1) {
            const int64_t ng_cur    = (rk2 + gqa_blk - 1) / gqa_blk;
            const int64_t tiles_cur = n_q_tiles * neq3 * nek2 * ng_cur;
            if (tiles_cur >= nth) {
                break;
            }
            gqa_blk = std::max<int64_t>(1, gqa_blk / 2);
        }

        const int64_t n_kv_heads  = (gqa_blk > 1) ? nek2 : neq2;
        const int64_t ng          = (gqa_blk > 1) ? ((rk2 + gqa_blk - 1) / gqa_blk) : 1;
        const int64_t n_head_grps = neq3 * n_kv_heads * ng;
        const int64_t total_tiles = n_q_tiles * n_head_grps;
        const bool    rev_causal  = (dst->src[3] != nullptr) && (n_q_tiles > 1) && (total_tiles > nth);

        // modchip: the last nth head groups run as single-head tasks, so the dynamic schedule ends with small tasks
        const int64_t n_split = (gqa_blk > 1 && !disable_chunking_numa && mc_fa_tail_split_enabled()) ? std::min<int64_t>(nth, total_tiles) : 0;
        const int64_t n_big   = total_tiles - n_split;
        const int64_t n_tasks = n_big + n_split * gqa_blk;

        auto run_tiled_task = [&](int64_t t) {
            int64_t part = -1;
            if (t >= n_big) {
                part = (t - n_big) % gqa_blk;
                t    = n_big + (t - n_big) / gqa_blk;
            }
            const int64_t raw_qt  = t / n_head_grps;
            int64_t       rem     = t % n_head_grps;
            const int64_t qt      = rev_causal ? (n_q_tiles - 1 - raw_qt) : raw_qt;
            const int64_t iq1     = qt * Q_TILE_SZ;
            const int     trows   = MIN((int) Q_TILE_SZ, (int)(neq1 - iq1));
            const int64_t ig      = rem % ng;        rem /= ng;
            const int64_t ih_base = rem % n_kv_heads;
            const int64_t iq3     = rem / n_kv_heads;

            if (gqa_blk > 1) {
                const int64_t g0    = ig * gqa_blk;
                const int64_t h0    = ih_base * rk2 + g0;
                const int     g_cnt = (int) std::min<int64_t>(gqa_blk, rk2 - g0);
                if (part < 0) {
                    ggml_compute_forward_flash_attn_ext_tiled(params, dst, iq3, ih_base, ih_base, h0, g_cnt, iq1, trows, gqa_blk_alloc);
                } else if (part < g_cnt) {
                    ggml_compute_forward_flash_attn_ext_tiled(params, dst, iq3, ih_base, ih_base, h0 + part, 1, iq1, trows, gqa_blk_alloc);
                }
            } else {
                const int64_t ik2 = ih_base / rk2;
                const int64_t iv2 = ih_base / rv2;
                ggml_compute_forward_flash_attn_ext_tiled(params, dst, iq3, ik2, iv2, ih_base, 1, iq1, trows, gqa_blk_alloc);
            }
        };

        if (disable_chunking_numa || n_tasks <= nth) {
            for (int64_t t = ith; t < n_tasks; t += nth) {
                run_tiled_task(t);
            }
        } else {
            if (ith == 0) {
                ggml_threadpool_chunk_set(params->threadpool, nth);
            }
            ggml_barrier(params->threadpool);

            int current_tile = ith;
            while (current_tile < n_tasks) {
                run_tiled_task(current_tile);
                current_tile = ggml_threadpool_chunk_add(params->threadpool, 1);
            }
        }
#if GGML_FA_USE_AVX2
        if (qsa_rows == 2) {
            // the rows of this path against the output of the tiled FA, bit for bit
            static std::atomic<int64_t> n_bad_rows{0};
            static std::atomic<int64_t> n_bad_vals{0};
            static std::mutex mx_err;
            static double s_err2 = 0.0, s_ref2 = 0.0, s_maxd = 0.0, s_maxr = 0.0;
            double l_err2 = 0.0, l_ref2 = 0.0, l_maxd = 0.0, l_maxr = 0.0;
            ggml_barrier(params->threadpool);
            static thread_local std::vector<float> tl_out;
            tl_out.resize((size_t) neq2*DV);
            for (int64_t r = ith; r < neq1*neq3; r += nth) {
                const int64_t i1 = r % neq1;
                const int64_t i3 = r / neq1;
                mc_fa_qsa_row(dst, i1, i3, tl_out.data());
                for (int64_t h = 0; h < neq2; ++h) {
                    const float * ref = (const float *) ((const char *) dst->data + (i3*ne2*ne1 + h + i1*ne1)*nb1);
                    if (memcmp(ref, tl_out.data() + h*DV, DV*sizeof(float)) != 0) {
                        int64_t nv = 0;
                        for (int64_t d = 0; d < DV; ++d) {
                            nv += memcmp(ref + d, tl_out.data() + h*DV + d, sizeof(float)) != 0;
                        }
                        n_bad_rows.fetch_add(1);
                        n_bad_vals.fetch_add(nv);
                        for (int64_t d = 0; d < DV; ++d) {
                            const double e = (double) ref[d] - (double) tl_out[h*DV + d];
                            l_err2 += e*e;
                            l_maxd  = std::max(l_maxd, fabs(e));
                        }
                    }
                    for (int64_t d = 0; d < DV; ++d) {
                        l_ref2 += (double) ref[d]*ref[d];
                        l_maxr  = std::max(l_maxr, fabs((double) ref[d]));
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lock(mx_err);
                s_err2 += l_err2; s_ref2 += l_ref2; s_maxd = std::max(s_maxd, l_maxd); s_maxr = std::max(s_maxr, l_maxr);
            }
            ggml_barrier(params->threadpool);
            if (ith == 0) {
                fprintf(stderr, "[MODCHIP_FA_QSA_ROWS check] %s: q %lld rows x %lld heads, n_kv %lld: %lld head rows differ (%lld values)\n",
                        dst->name, (long long) neq1, (long long) neq2, (long long) nek1,
                        (long long) n_bad_rows.load(), (long long) n_bad_vals.load());
                if (s_err2 > 0.0) {
                    fprintf(stderr, "[MODCHIP_FA_QSA_ROWS check] %s: rel rms err %.3e, max abs diff %.3e, max abs value %.3e\n",
                            dst->name, sqrt(s_err2/std::max(s_ref2, 1e-300)), s_maxd, s_maxr);
                }
                s_err2 = s_ref2 = s_maxd = s_maxr = 0.0;
                n_bad_rows.store(0);
                n_bad_vals.store(0);
            }
        }
#endif
        return;
    }

    // Standard v3.2.3 dispatch (AVX-512 / ARM / RISC-V / MSVC default, use_ref, is_mla_mqa, or 1 < neq1 < Q_TILE_SZ)
    const int64_t nr = neq1*neq2*neq3;

    const bool disable_chunking = (neq1 == 1) || disable_chunking_numa;

    int nth_scaled = nth * 4;
    int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
    if (is_mla_mqa && neq1 > 1) {
        chunk_size = ((chunk_size + 7) / 8) * 8;
        if (chunk_size < 8) chunk_size = 8;
    }
    int64_t nchunk = (nr + chunk_size - 1) / chunk_size;

    if (nth == 1 || nchunk < nth || disable_chunking) {
        nchunk = nth;
    }

    const int64_t dr = is_mla_mqa && neq1 > 1 && nchunk > nth ? chunk_size : (nr + nchunk - 1) / nchunk;
    if (nchunk == nth) {
        const int64_t ir0 = dr * ith;
        const int64_t ir1 = MIN(ir0 + dr, nr);
        if (ir0 < ir1) {
            if (use_tiled) {
                ggml_compute_forward_flash_attn_ext_tiled_range(params, dst, ir0, ir1);
            } else {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(params, dst, ir0, ir1, 0, n_kv_cols, nullptr, 0);
            }
        }
    } else {
        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }
        ggml_barrier(params->threadpool);
        int current_chunk = ith;
        while (current_chunk < nchunk) {
            const int64_t ir0 = dr * current_chunk;
            const int64_t ir1 = MIN(ir0 + dr, nr);
            if (ir0 < ir1) {
                if (use_tiled) {
                    ggml_compute_forward_flash_attn_ext_tiled_range(params, dst, ir0, ir1);
                } else {
                    ggml_compute_forward_flash_attn_ext_f16_one_chunk(params, dst, ir0, ir1, 0, n_kv_cols, nullptr, 0);
                }
            }
            current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
        }
    }
}

void ggml_compute_forward_flash_attn_ext(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_ASSERT(!ggml_flash_attn_ext_has_bias(dst) || ggml_flash_attn_ext_bias_is_indexed(dst));
    switch (ggml_prec_get_acc(dst)) {
        case GGML_PREC_UNDEFINED:
        case GGML_PREC_F32:
        case GGML_PREC_BF16:
            {
                // uses F32 accumulators
                ggml_compute_forward_flash_attn_ext_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_flash_attn_back

static void ggml_compute_forward_flash_attn_back_f32(
        const ggml_compute_params * params,
        const bool masked,
              ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * d = dst->src[3];

    GGML_TENSOR_LOCALS(int64_t, neq, q,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbq, q,   nb)
    GGML_TENSOR_LOCALS(int64_t, nek, k,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbk, k,   nb)
    GGML_TENSOR_LOCALS(int64_t, nev, v,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbv, v,   nb)
    GGML_TENSOR_LOCALS(int64_t, ned, d,   ne)
    GGML_TENSOR_LOCALS(size_t,  nbd, d,   nb)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb,  dst, nb)

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t D = neq0;
    const int64_t N = neq1;
    const int64_t P = nek1 - N;
    const int64_t M = P + N;

    const int Mup  = ggml_up(M, GGML_SOFT_MAX_UNROLL);
    const int mxDM = MAX(D, Mup);

    // GGML_ASSERT(ne0 == D);
    // GGML_ASSERT(ne1 == N);
    GGML_ASSERT(P >= 0);

    GGML_ASSERT(nbq0 == sizeof(float));
    GGML_ASSERT(nbk0 == sizeof(float));
    GGML_ASSERT(nbv0 == sizeof(float));

    GGML_ASSERT(neq0 == D);
    GGML_ASSERT(nek0 == D);
    GGML_ASSERT(nev1 == D);
    GGML_ASSERT(ned0 == D);

    GGML_ASSERT(neq1 == N);
    GGML_ASSERT(nek1 == N + P);
    GGML_ASSERT(nev1 == D);
    GGML_ASSERT(ned1 == N);

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    if (ith == 0) {
        memset(dst->data, 0, nb0*ne0*ne1*ne2*ne3);
    }
    ggml_barrier(params->threadpool);

    const int64_t elem_q = ggml_nelements(q);
    const int64_t elem_k = ggml_nelements(k);

    ggml_type result_type = dst->type;
    GGML_ASSERT(ggml_blck_size(result_type) == 1);
    const size_t tsize = ggml_type_size(result_type);

    const size_t offs_q = 0;
    const size_t offs_k = offs_q + GGML_PAD(elem_q * tsize, GGML_MEM_ALIGN);
    const size_t offs_v = offs_k + GGML_PAD(elem_k * tsize, GGML_MEM_ALIGN);

    void * grad_q = (char *) dst->data;
    void * grad_k = (char *) dst->data + offs_k;
    void * grad_v = (char *) dst->data + offs_v;

    const size_t nbgq1 = nb0*neq0;
    const size_t nbgq2 = nb0*neq0*neq1;
    const size_t nbgq3 = nb0*neq0*neq1*neq2;

    const size_t nbgk1 = nb0*nek0;
    const size_t nbgk2 = nb0*nek0*nek1;
    const size_t nbgk3 = nb0*nek0*nek1*neq2;

    const size_t nbgv1 = nb0*nev0;
    const size_t nbgv2 = nb0*nev0*nev1;
    const size_t nbgv3 = nb0*nev0*nev1*neq2;

    // parallelize by k rows using ggml_vec_dot_f32

    // total rows in k
    const int nr = nek2*nek3;

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const float scale = 1.0f/sqrtf(D);

    //printf("P=%d N=%d D=%d ir0=%d ir1=%d scale = %f\n", P, N, D, ir0, ir1, scale);

    // how often k2 (and v2) is repeated in q2
    int nrep = neq2/nek2;

    for (int ir = ir0; ir < ir1; ++ir) {
        // q indices
        const int ik3 = ir/(nek2);
        const int ik2 = ir - ik3*nek2;

        const int iq3 = ik3;
        const int id3 = ik3;
        const int iv3 = ik3;
        const int iv2 = ik2;

        for (int irep = 0; irep < nrep; ++irep) {
            const int iq2 = ik2 + irep*nek2;
            const int id2 = iq2;

            // (ik2 + irep*nek2) % nek2 == ik2
            for (int iq1 = 0; iq1 < neq1; ++iq1) {
                const int id1 = iq1;

                // not sure about CACHE_LINE_SIZE_F32..
                // - maybe it must not be multiplied by 2 and excluded from .. in SM 1*(..) offset?
                float * S  = (float *) params->wdata + ith*2*(mxDM + CACHE_LINE_SIZE_F32) + 0*(mxDM+CACHE_LINE_SIZE_F32);
                float * SM = (float *) params->wdata + ith*2*(mxDM + CACHE_LINE_SIZE_F32) + 1*(mxDM+CACHE_LINE_SIZE_F32);

                for (int i = M; i < Mup; ++i) {
                    S[i] = -INFINITY;
                }

                const int64_t masked_begin = masked ? (P + iq1 + 1) : M;
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    // k indices
                    const int ik1 = ic;

                    // S indices
                    const int i1 = ik1;

                    ggml_vec_dot_f32(neq0,
                            S + i1, 0,
                            (float *) ((char *) k->data + (ik1*nbk1 + ik2*nbk2 + ik3*nbk3)), 0,
                            (float *) ((char *) q->data + (iq1*nbq1 + iq2*nbq2 + iq3*nbq3)), 0, 1);
                }

                // scale
                ggml_vec_scale_f32(masked_begin, S, scale);

                for (int64_t i = masked_begin; i < M; i++) {
                    S[i] = -INFINITY;
                }

                // softmax
                // exclude known -INF S[..] values from max and loop
                // dont forget to set their SM values to zero
                {
                    float max = -INFINITY;
                    ggml_vec_max_f32(masked_begin, &max, S);

                    ggml_float sum = 0.0;
                    {
#ifdef GGML_SOFT_MAX_ACCELERATE
                        max = -max;
                        vDSP_vsadd(SM, 1, &max, SM, 1, Mup);
                        vvexpf(SM, SM, &Mup);
                        ggml_vec_sum_f32(Mup, &sum, SM);
#else
                        sum = ggml_vec_soft_max_f32(Mup, SM, S, max);
#endif
                    }

                    assert(sum > 0.0);

                    sum = 1.0/sum;
                    ggml_vec_scale_f32(masked_begin, SM, sum);

                }

                // step-by-step explanation
                {
                    // forward-process                    shape      grads from backward process
                    // parallel_for ik2,ik3:
                    //  for irep:
                    //   iq2 = ik2 + irep*nek2
                    //   k[:D,:M,:,:]                     [D,M,:,:]  grad[k][:D,:M,ik2,ik3]  += grad[kcur]
                    //   q[:D,:N,:,:]                     [D,N,:,:]  grad[q][:D,iq1,iq2,iq3] += grad[qcur]
                    //   v[:M,:D,:,:]                     [M,D,:,:]  grad[v][:M,:D,iv2,iv3]  += grad[vcur]
                    //   for iq1:
                    //    kcur   = k[:D,:M,ik2,ik3]       [D,M,1,1]  grad[kcur] = grad[S1].T @ qcur
                    //    qcur   = q[:D,iq1,iq2,iq3]      [D,1,1,1]  grad[qcur] = grad[S1]   @ kcur
                    //    vcur   = v[:M,:D,iv2,iv3]       [M,D,1,1]  grad[vcur] = grad[S5].T @ S4
                    //    S0     = -Inf                   [D,1,1,1]
                    //   ~S1[i]  = dot(kcur[:D,i], qcur)
                    //    S1     = qcur @ kcur.T          [M,1,1,1]  grad[S1]   = grad[S2] * scale
                    //    S2     = S1 * scale             [M,1,1,1]  grad[S2]   = diag_mask_zero(grad[S3], P)
                    //    S3     = diag_mask_inf(S2, P)   [M,1,1,1]  grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    //    S4     = softmax(S3)            [M,1,1,1]  grad[S4]   = grad[S5] @ vcur
                    //   ~S5[i]  = dot(vcur[:,i], S4)
                    //    S5     = S4 @ vcur.T            [D,1,1,1]  grad[S5]   = d[:D,id1,id2,id3]
                    //   ~dst[i,iq1,iq2,iq3]  = S5[i]              ^
                    //    dst[:D,iq1,iq2,iq3] = S5                 | grad[dst[:D,iq1,iq2,iq3]] = d[:D,id1,id2,id3]
                    // dst                               backward-/ grad[dst]                 = d
                    //
                    // output gradients with their dependencies:
                    //
                    // grad[kcur] = grad[S1].T @ qcur
                    // grad[S1]   = diag_mask_zero(grad[S3], P) * scale
                    // grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    // grad[S4]   = grad[S5] @ vcur
                    // grad[S4]   = d[:D,id1,id2,id3] @ vcur
                    // grad[qcur] = grad[S1]   @ kcur
                    // grad[vcur] = grad[S5].T @ S4
                    // grad[vcur] = d[:D,id1,id2,id3].T @ S4
                    //
                    // in post-order:
                    //
                    // S1         = qcur @ kcur.T
                    // S2         = S1 * scale
                    // S3         = diag_mask_inf(S2, P)
                    // S4         = softmax(S3)
                    // grad[S4]   = d[:D,id1,id2,id3] @ vcur
                    // grad[S3]   = S4 * (grad[S4] - dot(S4, grad[S4]))
                    // grad[S1]   = diag_mask_zero(grad[S3], P) * scale
                    // grad[qcur] = grad[S1]   @ kcur
                    // grad[kcur] = grad[S1].T @ qcur
                    // grad[vcur] = d[:D,id1,id2,id3].T @ S4
                    //
                    // using less variables (SM=S4):
                    //
                    // S             = diag_mask_inf(qcur @ kcur.T * scale, P)
                    // SM            = softmax(S)
                    // S             = d[:D,iq1,iq2,iq3] @ vcur
                    // dot_SM_gradSM = dot(SM, S)
                    // S             = SM * (S - dot(SM, S))
                    // S             = diag_mask_zero(S, P) * scale
                    //
                    // grad[q][:D,iq1,iq2,iq3] += S   @ kcur
                    // grad[k][:D,:M,ik2,ik3]  += S.T @ qcur
                    // grad[v][:M,:D,iv2,iv3]  += d[:D,id1,id2,id3].T @ SM
                }

                // S = gradSM = d[:D,id1,id2,id3] @ vcur[:,:,iv2,iv3]
                // S = d[:D,id1,id2,id3] @ vcur[:,:,iv2,iv3]
                // for ic:
                //   S[:M] += vcur[:M,ic,iv2,iv3] * d[ic,id1,id2,id3]
                // exclude known future zero S[..] values from operation
                ggml_vec_set_f32(masked_begin, S, 0);
                for (int64_t ic = 0; ic < D; ++ic) {
                    ggml_vec_mad_f32(masked_begin,
                            S,
                             (float *) ((char *) v->data + (          ic*nbv1  + iv2*nbv2 + iv3*nbv3)),
                            *(float *) ((char *) d->data + (ic*nbd0 + id1*nbd1 + id2*nbd2 + id3*nbd3)));
                }

                // S = SM * (S - dot(SM, S))
                float dot_SM_gradSM = 0;
                ggml_vec_dot_f32 (masked_begin, &dot_SM_gradSM, 0, SM, 0, S, 0, 1);
                ggml_vec_acc1_f32(M, S, -dot_SM_gradSM);
                ggml_vec_mul_f32 (masked_begin, S, S, SM);

                // S = diag_mask_zero(S, P) * scale
                // already done by above ggml_vec_set_f32

                // exclude known zero S[..] values from operation
                ggml_vec_scale_f32(masked_begin, S, scale);

                // S    shape [M,1]
                // SM   shape [M,1]
                // kcur shape [D,M]
                // qcur shape [D,1]
                // vcur shape [M,D]

                // grad[q][:D,iq1,iq2,iq3] += S @ kcur
                // grad[q][:D,iq1,iq2,iq3] += shape[M,1] @ shape[D,M]
                // for ic:
                //  grad[q][:D,iq1,iq2,iq3] += S[ic] * kcur[:D,ic,ik2,ik3]
                // exclude known zero S[..] values from loop
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_q  + (iq1*nbgq1 + iq2*nbgq2  + iq3*nbgq3)),
                            (float *) ((char *) k->data + (ic*nbk1   + ik2*nbk2   + ik3*nbk3)),
                            S[ic]);
                }

                // grad[k][:D,:M,iq2,iq3] += S.T @ qcur
                // for ic:
                //  grad[k][:D,ic,iq2,iq3] += S.T[0,ic] * qcur[:D,0]
                //  grad[k][:D,ic,iq2,iq3] += S[ic]     * qcur[:D,0]
                // exclude known zero S[..] values from loop
                for (int64_t ic = 0; ic < masked_begin; ++ic) {
                    ggml_vec_mad_f32(D,
                            (float *) ((char *) grad_k  + (ic*nbgk1  + ik2*nbgk2  + ik3*nbgk3)),
                            (float *) ((char *) q->data + (iq1*nbq1  + iq2*nbq2   + iq3*nbq3)),
                            S[ic]);
                }

                // grad[v][:M,:D,iv2,iv3] += d[:D,id1,id2,id3].T       @ SM
                // for ic:
                //  grad[v][:M,ic,iv2,iv3] += d[:D,id1,id2,id3].T[0,ic] * SM[:M]
                //  grad[v][:M,ic,iv2,iv3] += d[ic,id1,id2,id3]         * SM[:M]
                // exclude known zero SM[..] values from mad
                for (int64_t ic = 0; ic < D; ++ic) {
                    ggml_vec_mad_f32(masked_begin,
                            (float *) ((char *) grad_v   + (          ic*nbgv1 + iv2*nbgv2 + iv3*nbgv3)),
                            SM,
                            *(float *) ((char *) d->data + (ic*nbd0 + id1*nbd1 + id2*nbd2  + id3*nbd3)));
                }
            }
        }
    }
}

void ggml_compute_forward_flash_attn_back(
        const ggml_compute_params * params,
        const bool masked,
        ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];

    switch (q->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_flash_attn_back_f32(params, masked, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_ssm_conv

template <typename T>
static void ggml_compute_forward_ssm_conv_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // conv_x
    const ggml_tensor * src1 = dst->src[1]; // conv1d.weight

    const int ith = params->ith;
    const int nth = params->nth;

    const int nc  = src1->ne[0]; // d_conv
    const int ncs = src0->ne[0]; // d_conv - 1 + n_t
    const int nr  = src0->ne[1]; // d_inner
    const int n_t =  dst->ne[1]; // tokens per sequence
    const int n_s =  dst->ne[2]; // number of sequences in the batch

    GGML_ASSERT( dst->ne[0] == nr);
    GGML_ASSERT( dst->type == src0->type);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == sizeof(T));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0]*sizeof(T));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);
    const int ir  = ir1 - ir0;

#if GGML_HC_USE_AVX2 && defined(__GNUC__) && !defined(__clang__)
    // modchip: few tokens (decode, MTP verify: d_conv - 1 + n_t <= 8). The loop below vectorizes across rows with a
    // stride of ncs floats, so every tap of every token is assembled from 8 scattered loads. Here 8 rows at a time are
    // loaded once and transposed in registers (taps 0..3 and ncs-4..ncs-1 cover the whole window), the weights likewise,
    // and every token of the window is computed from them. Each output is s0*c0 followed by FMAs of s1*c1, s2*c2, s3*c3:
    // the order GCC gives the 8- and 4-wide vector paths of the loop below (it contracts its scalar remainder the other
    // way, so the fast path is taken only when this thread's row count is a multiple of 4 and that remainder is empty).
    // Bit-identical; MODCHIP_SSM_CONV_SMALL_T=0 always uses the loop below.
    static const bool small_t = [] {
        const char * e = getenv("MODCHIP_SSM_CONV_SMALL_T");
        return !(e && atoi(e) == 0);
    }();
    if (small_t && nc == 4 && ncs == n_t + 3 && ncs <= 8 && ir > 0 && ir % 4 == 0 &&
            src1->nb[1] == 4*sizeof(float) && dst->nb[0] == sizeof(float)) {
        // rows r = 0..7 at p + r*stride + off, 4 floats each -> out[k] = element k of rows 0..7
        auto tr8x4 = [](const float * p, int stride, int off, __m256 out[4]) {
            const __m256 a0 = _mm256_set_m128(_mm_loadu_ps(p + 4*stride + off), _mm_loadu_ps(p + 0*stride + off));
            const __m256 a1 = _mm256_set_m128(_mm_loadu_ps(p + 5*stride + off), _mm_loadu_ps(p + 1*stride + off));
            const __m256 a2 = _mm256_set_m128(_mm_loadu_ps(p + 6*stride + off), _mm_loadu_ps(p + 2*stride + off));
            const __m256 a3 = _mm256_set_m128(_mm_loadu_ps(p + 7*stride + off), _mm_loadu_ps(p + 3*stride + off));
            const __m256 t0 = _mm256_unpacklo_ps(a0, a1);
            const __m256 t1 = _mm256_unpacklo_ps(a2, a3);
            const __m256 t2 = _mm256_unpackhi_ps(a0, a1);
            const __m256 t3 = _mm256_unpackhi_ps(a2, a3);
            out[0] = _mm256_shuffle_ps(t0, t1, 0x44);
            out[1] = _mm256_shuffle_ps(t0, t1, 0xEE);
            out[2] = _mm256_shuffle_ps(t2, t3, 0x44);
            out[3] = _mm256_shuffle_ps(t2, t3, 0xEE);
        };
        auto tr4x4 = [](const float * p, int stride, int off, __m128 out[4]) {
            __m128 r0 = _mm_loadu_ps(p + 0*stride + off);
            __m128 r1 = _mm_loadu_ps(p + 1*stride + off);
            __m128 r2 = _mm_loadu_ps(p + 2*stride + off);
            __m128 r3 = _mm_loadu_ps(p + 3*stride + off);
            _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
            out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
        };
        const int hi = ncs - 4; // first tap held in the second transpose
        const float * GGML_RESTRICT c = (const float *) ((const char *) src1->data + ir0*(src1->nb[1]));
        for (int i3 = 0; i3 < n_s; ++i3) {
            const float * GGML_RESTRICT s = (const float *) ((const char *) src0->data + ir0*(src0->nb[1]) + i3*(src0->nb[2]));
            char * xb = (char *) dst->data + ir0*(dst->nb[0]) + i3*(dst->nb[2]);
            int i1 = 0;
            for (; i1 + 8 <= ir; i1 += 8) {
                __m256 w[4], lo[4], up[4];
                tr8x4(c + i1*4,   4,   0,  w);
                tr8x4(s + i1*ncs, ncs, 0,  lo);
                tr8x4(s + i1*ncs, ncs, hi, up);
                for (int i2 = 0; i2 < n_t; ++i2) {
                    const __m256 v0 = i2 + 0 < 4 ? lo[i2 + 0] : up[i2 + 0 - hi];
                    const __m256 v1 = i2 + 1 < 4 ? lo[i2 + 1] : up[i2 + 1 - hi];
                    const __m256 v2 = i2 + 2 < 4 ? lo[i2 + 2] : up[i2 + 2 - hi];
                    const __m256 v3 = i2 + 3 < 4 ? lo[i2 + 3] : up[i2 + 3 - hi];
                    __m256 acc = _mm256_mul_ps(v0, w[0]);
                    acc = _mm256_fmadd_ps(v1, w[1], acc);
                    acc = _mm256_fmadd_ps(v2, w[2], acc);
                    acc = _mm256_fmadd_ps(v3, w[3], acc);
                    _mm256_storeu_ps((float *) (xb + i2*(dst->nb[1])) + i1, acc);
                }
            }
            for (; i1 < ir; i1 += 4) {
                __m128 w[4], lo[4], up[4];
                tr4x4(c + i1*4,   4,   0,  w);
                tr4x4(s + i1*ncs, ncs, 0,  lo);
                tr4x4(s + i1*ncs, ncs, hi, up);
                for (int i2 = 0; i2 < n_t; ++i2) {
                    const __m128 v0 = i2 + 0 < 4 ? lo[i2 + 0] : up[i2 + 0 - hi];
                    const __m128 v1 = i2 + 1 < 4 ? lo[i2 + 1] : up[i2 + 1 - hi];
                    const __m128 v2 = i2 + 2 < 4 ? lo[i2 + 2] : up[i2 + 2 - hi];
                    const __m128 v3 = i2 + 3 < 4 ? lo[i2 + 3] : up[i2 + 3 - hi];
                    __m128 acc = _mm_mul_ps(v0, w[0]);
                    acc = _mm_fmadd_ps(v1, w[1], acc);
                    acc = _mm_fmadd_ps(v2, w[2], acc);
                    acc = _mm_fmadd_ps(v3, w[3], acc);
                    _mm_storeu_ps((float *) (xb + i2*(dst->nb[1])) + i1, acc);
                }
            }
        }
        return;
    }
#endif

    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int i2 = 0; i2 < n_t; ++i2) {
            // {d_conv - 1 + n_t, d_inner, n_seqs}
            // sliding window
            const T * GGML_RESTRICT s = (const T *) ((const char *) src0->data + ir0*(src0->nb[1]) + i2*(src0->nb[0]) + i3*(src0->nb[2])); // {d_conv, d_inner, n_s}
            const float * GGML_RESTRICT c = (const float *) ((const char *) src1->data + ir0*(src1->nb[1])); // {d_conv, d_inner}
            T * GGML_RESTRICT x = (T *) ((char *) dst->data + ir0*(dst->nb[0]) + i2*(dst->nb[1]) + i3*(dst->nb[2])); // {d_inner, n_t, n_s}

            // TODO: transpose the output for smaller strides for big batches?
            // d_inner
            if (nc == 4) {
                for (int i1 = 0; i1 < ir; ++i1) {
                    const T * s_row = s + i1 * ncs;
                    const float * c_row = c + i1 * 4;
                    float sumf = type_conversion_table<T>::to_f32(s_row[0]) * c_row[0];
                    sumf += type_conversion_table<T>::to_f32(s_row[1]) * c_row[1];
                    sumf += type_conversion_table<T>::to_f32(s_row[2]) * c_row[2];
                    sumf += type_conversion_table<T>::to_f32(s_row[3]) * c_row[3];
                    x[i1] = type_conversion_table<T>::from_f32(sumf);
                }
            } else {
                for (int i1 = 0; i1 < ir; ++i1) {
                    // rowwise dot product
                    // NOTE: not using ggml_vec_dot_f32, because its sum is in double precision
                    float sumf = 0.0f;

                    // d_conv
                    for (int i0 = 0; i0 < nc; ++i0) {
                        sumf += type_conversion_table<T>::to_f32(s[i0 + i1*ncs]) * c[i0 + i1*nc];
                    }
                    x[i1] = type_conversion_table<T>::from_f32(sumf);
                }
            }
        }
    }
}

void ggml_compute_forward_ssm_conv(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_conv_t<float>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_ssm_conv_t<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// modchip: SSM_CONV followed by SILU (matched in ggml_cpu_try_fuse_ops): the conv writes straight into the SILU
// destination and each thread applies SILU to the rows it computed, with no barrier and no second pass over the whole
// tensor. The conv is ggml_compute_forward_ssm_conv_f32 itself (same code, same row split: its FMA order depends on how
// GCC vectorized that loop, so it is not re-implemented). SILU uses ggml_vec_silu_f32 only, on segments chosen so that
// every element takes the same path as in a full-row call (vector ggml_v_silu, lane by lane, for the first n - n % 8
// channels; scalar after them), so the result is bit-identical.
#if defined(GGML_CPU_MOE_SUM_FUSION)
static void ggml_ssm_conv_silu_range(float * x, int c0, int c1, int n_vec) {
    // [c0, cv): vector path; whole groups of 8 directly, a partial group padded to 8 (the lanes are independent)
    const int cv = MIN(c1, n_vec);
    int c = c0;
    if (cv - c >= 8) {
        const int n8 = (cv - c) & ~7;
        ggml_vec_silu_f32(n8, x + c, x + c);
        c += n8;
    }
    if (c < cv) {
        float tmp[8] = { 0.0f };
        memcpy(tmp, x + c, (cv - c)*sizeof(float));
        ggml_vec_silu_f32(8, tmp, tmp);
        memcpy(x + c, tmp, (cv - c)*sizeof(float));
        c = cv;
    }
    // [max(c0, n_vec), c1): the scalar tail of the row (fewer than 8 channels)
    c = MAX(c, c0);
    if (c < c1) {
        ggml_vec_silu_f32(c1 - c, x + c, x + c);
    }
}

void ggml_compute_forward_ssm_conv_silu_fused(
        const ggml_compute_params * params,
        const ggml_tensor * conv,
        ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_shape(conv, dst) && ggml_is_contiguous(conv) && ggml_is_contiguous(dst));

    // the rows of ggml_compute_forward_ssm_conv_f32 for this thread
    const int nr  = conv->ne[0]; // d_inner
    const int n_t = conv->ne[1];
    const int n_s = conv->ne[2];
    const int dr  = (nr + params->nth - 1)/params->nth;
    const int ir0 = dr*params->ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // channels below n_vec take the vector SILU in a full-row ggml_vec_silu_f32
    const int n_vec = nr - nr % 8;

    // modchip: with many tokens the conv output of a thread (its channels x all tokens, ~1.7 MB in prefill) is out of
    // cache by the time the SILU pass reads it back. The conv instead runs on blocks of 16 tokens (the same function on
    // views at the same addresses: the window start moves by the block's first token, ne[1] is the block length, ne[0]
    // stays d_conv - 1 + n_t), and each block gets its SILU while it is still in L2. Same code, same rows and
    // addresses per element, so the result is bit-identical. MODCHIP_CONV_SILU_TBLK=0 keeps one conv over all tokens.
#if GGML_HC_USE_AVX2
    static const bool tblk = [] {
        const char * e = getenv("MODCHIP_CONV_SILU_TBLK");
        return !(e && e[0] != '\0' && atoi(e) == 0);
    }();
#else
    static const bool tblk = false;
#endif
    const int TB = 16;
    if (tblk && n_t > TB) {
        const ggml_tensor * src0 = conv->src[0];
        for (int t0 = 0; t0 < n_t; t0 += TB) {
            const int tb = MIN(TB, n_t - t0);
            ggml_tensor src0_blk = *src0;
            src0_blk.data = (char *) src0->data + (size_t) t0*src0->nb[0];
            ggml_tensor conv_blk = *conv;
            conv_blk.src[0] = &src0_blk;
            conv_blk.ne[1]  = tb;
            conv_blk.data   = (char *) dst->data + (size_t) t0*dst->nb[1];
            ggml_compute_forward_ssm_conv_t<float>(params, &conv_blk);
            if (ir0 < ir1) {
                for (int i3 = 0; i3 < n_s; ++i3) {
                    for (int i2 = t0; i2 < t0 + tb; ++i2) {
                        float * x = (float *) ((char *) dst->data + i2*dst->nb[1] + i3*dst->nb[2]);
                        ggml_ssm_conv_silu_range(x, ir0, ir1, n_vec);
                    }
                }
            }
        }
        return;
    }

    // the conv node with the SILU destination as its output
    ggml_tensor conv_into_dst = *conv;
    conv_into_dst.data = dst->data;
    ggml_compute_forward_ssm_conv_t<float>(params, &conv_into_dst);

    if (ir0 >= ir1) {
        return;
    }

    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int i2 = 0; i2 < n_t; ++i2) {
            float * x = (float *) ((char *) dst->data + i2*dst->nb[1] + i3*dst->nb[2]);
            ggml_ssm_conv_silu_range(x, ir0, ir1, n_vec);
        }
    }
}

// modchip: CONCAT(conv state, transpose(x)) + SSM_CONV + SILU (qwen4exp delta-net conv, matched in ggml_cpu_try_fuse_ops
// when the CONCAT has no other consumer; the graph stores the conv state from x directly, MODCHIP_CONV_CONCAT_FUSE).
// The CONCAT transposed the token-major x (channels contiguous) into one time series per channel and SSM_CONV
// transposed it back, two passes over a 16.8 MB tensor in prefill with strided accesses. Here every output is computed
// from the token-major rows: out[t][c] = silu(e(t,c)*w[c][0] + e(t+1,c)*w[c][1] + e(t+2,c)*w[c][2] + e(t+3,c)*w[c][3])
// with e(tau,c) = state[c][tau] for tau < 3 and x[tau-3][c] otherwise, as s0*c0 followed by FMAs of s1*c1, s2*c2,
// s3*c3: the order GCC gives the vector paths of ggml_compute_forward_ssm_conv_f32 (and its small-n_t path). That loop
// contracts its scalar remainder the other way, so the fusion is taken only when every thread's row count in its split
// is a multiple of 4 (no remainder anywhere). SILU is ggml_ssm_conv_silu_range, as in the SSM_CONV + SILU fusion.
// Bit-identical to CONCAT + SSM_CONV + SILU.
bool ggml_concat_ssm_conv_silu_fusable(const ggml_tensor * concat, const ggml_tensor * conv, const ggml_tensor * silu, int nth) {
#if GGML_HC_USE_AVX2 && defined(__GNUC__) && !defined(__clang__)
    const ggml_tensor * a = concat->src[0]; // conv state  [3, C, S]
    const ggml_tensor * b = concat->src[1]; // transpose(x) [n_t, C, S], channels contiguous
    const ggml_tensor * w = conv->src[1];   // [4, C]
    if (a == NULL || b == NULL || w == NULL) {
        return false;
    }
    if (concat->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
            conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_get_op_params_i32(concat, 0) != 0 || w->ne[0] != 4 || a->ne[0] != 3 || concat->ne[3] != 1) {
        return false;
    }
    const int64_t C = conv->ne[0], n_t = conv->ne[1], n_s = conv->ne[2];
    if (C <= 0 || n_t <= 0 || conv->ne[3] != 1 || concat->ne[0] != 3 + n_t || concat->ne[1] != C || concat->ne[2] != n_s ||
            a->ne[1] != C || a->ne[2] != n_s || b->ne[0] != n_t || b->ne[1] != C || b->ne[2] != n_s ||
            w->ne[1] != C || a->ne[3] != 1 || b->ne[3] != 1) {
        return false;
    }
    // a: the conv state [3, C, S] or, with rs_replay, transpose(window) (any strides)
    if (b->nb[1] != sizeof(float) || w->nb[0] != sizeof(float) || w->nb[1] != 4*sizeof(float) ||
            !ggml_is_contiguous(silu) || !ggml_are_same_shape(conv, silu)) {
        return false;
    }
    // the output must not land on the inputs (read while other threads write)
    auto overlap = [](const ggml_tensor * p, const ggml_tensor * q) {
        const uintptr_t p0 = (uintptr_t) p->data, q0 = (uintptr_t) q->data;
        return p0 < q0 + ggml_nbytes(q) && q0 < p0 + ggml_nbytes(p);
    };
    if (overlap(silu, a) || overlap(silu, b) || overlap(silu, w)) {
        return false;
    }
    // every thread of the SSM_CONV split takes the vector path for all its rows
    const int64_t dr = (C + nth - 1)/nth;
    for (int ith = 0; ith < nth; ++ith) {
        const int64_t ir = MAX(0, MIN(dr, C - dr*ith));
        if (ir % 4 != 0) {
            return false;
        }
    }
    return true;
#else
    GGML_UNUSED(concat); GGML_UNUSED(conv); GGML_UNUSED(silu); GGML_UNUSED(nth);
    return false;
#endif
}

void ggml_compute_forward_concat_ssm_conv_silu_fused(
        const ggml_compute_params * params,
        const ggml_tensor * concat,
        const ggml_tensor * conv,
        ggml_tensor * dst) {
#if GGML_HC_USE_AVX2 && defined(__GNUC__) && !defined(__clang__)
    const ggml_tensor * a = concat->src[0];
    const ggml_tensor * b = concat->src[1];
    const ggml_tensor * w = conv->src[1];

    const int C   = (int) conv->ne[0];
    const int n_t = (int) conv->ne[1];
    const int n_s = (int) conv->ne[2];

    // the rows of ggml_compute_forward_ssm_conv_f32 for this thread (any split gives the same values; this one keeps
    // the work of each thread the same as before)
    const int dr  = (C + params->nth - 1)/params->nth;
    const int ir0 = dr*params->ith;
    const int ir1 = MIN(ir0 + dr, C);
    if (ir0 >= ir1) {
        return;
    }
    const int n_vec = C - C % 8;
    static const int mc_conv_silu_reg = []() {
        const char * e = getenv("MODCHIP_CONV_SILU_REG");
        return (e && atoi(e) != 0) ? 1 : 0;
    }();
    const bool silu_in_reg = mc_conv_silu_reg && (ir0 % 8 == 0);

    // channel blocks: weights and state transposed to [tap][channel], 4 token rows of the block in L1
    enum { CB = 256 };
    float wT[4][CB];
    float sT[3][CB];
    for (int c0 = ir0; c0 < ir1; c0 += CB) {
        const int cb = MIN(CB, ir1 - c0); // a multiple of 4
        for (int j = 0; j < cb; ++j) {
            const float * wr = (const float *) ((const char *) w->data + (int64_t) (c0 + j)*w->nb[1]);
            wT[0][j] = wr[0]; wT[1][j] = wr[1]; wT[2][j] = wr[2]; wT[3][j] = wr[3];
        }
        for (int i3 = 0; i3 < n_s; ++i3) {
            if (a->nb[1] == sizeof(float)) {
                // transpose(window): channels contiguous
                for (int k = 0; k < 3; ++k) {
                    memcpy(sT[k], (const char *) a->data + (int64_t) k*a->nb[0] + (int64_t) c0*sizeof(float) + (int64_t) i3*a->nb[2],
                           cb*sizeof(float));
                }
            } else {
                for (int j = 0; j < cb; ++j) {
                    const char * sr = (const char *) a->data + (int64_t) (c0 + j)*a->nb[1] + (int64_t) i3*a->nb[2];
                    sT[0][j] = *(const float *) sr;
                    sT[1][j] = *(const float *) (sr + a->nb[0]);
                    sT[2][j] = *(const float *) (sr + 2*a->nb[0]);
                }
            }
            const char * xb = (const char *) b->data + (int64_t) c0*sizeof(float) + (int64_t) i3*b->nb[2];
            for (int t = 0; t < n_t; ++t) {
                // window element k of token t: tau = t + k
                const float * e[4];
                for (int k = 0; k < 4; ++k) {
                    const int tau = t + k;
                    e[k] = tau < 3 ? sT[tau] : (const float *) (xb + (int64_t) (tau - 3)*b->nb[0]);
                }
                float * out = (float *) ((char *) dst->data + (int64_t) t*dst->nb[1] + (int64_t) i3*dst->nb[2]);
                float * o = out + c0;
                int j = 0;
                if (silu_in_reg && c0 + cb <= n_vec && (cb % 8) == 0) {
                    for (; j + 8 <= cb; j += 8) {
                        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(e[0] + j), _mm256_loadu_ps(wT[0] + j));
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(e[1] + j), _mm256_loadu_ps(wT[1] + j), acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(e[2] + j), _mm256_loadu_ps(wT[2] + j), acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(e[3] + j), _mm256_loadu_ps(wT[3] + j), acc);
                        _mm256_storeu_ps(o + j, ggml_v_silu(acc));
                    }
                } else {
                    for (; j + 8 <= cb; j += 8) {
                        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(e[0] + j), _mm256_loadu_ps(wT[0] + j));
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(e[1] + j), _mm256_loadu_ps(wT[1] + j), acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(e[2] + j), _mm256_loadu_ps(wT[2] + j), acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(e[3] + j), _mm256_loadu_ps(wT[3] + j), acc);
                        _mm256_storeu_ps(o + j, acc);
                    }
                    for (; j < cb; j += 4) {
                        __m128 acc = _mm_mul_ps(_mm_loadu_ps(e[0] + j), _mm_loadu_ps(wT[0] + j));
                        acc = _mm_fmadd_ps(_mm_loadu_ps(e[1] + j), _mm_loadu_ps(wT[1] + j), acc);
                        acc = _mm_fmadd_ps(_mm_loadu_ps(e[2] + j), _mm_loadu_ps(wT[2] + j), acc);
                        acc = _mm_fmadd_ps(_mm_loadu_ps(e[3] + j), _mm_loadu_ps(wT[3] + j), acc);
                        _mm_storeu_ps(o + j, acc);
                    }
                    ggml_ssm_conv_silu_range(out, c0, c0 + cb, n_vec);
                }
            }
        }
    }
#else
    GGML_UNUSED(params); GGML_UNUSED(concat); GGML_UNUSED(conv); GGML_UNUSED(dst);
    GGML_ABORT("concat + ssm_conv + silu fusion not built");
#endif
}

// modchip: CONT(transpose(x)) + SSM_CONV + SILU (the conv window of the rs_replay graph: x = [window | new tokens] built
// channels first, matched in ggml_cpu_try_fuse_ops when the CONT has no other consumer, MODCHIP_CONV_CONCAT_FUSE). The
// CONT transposed x into one time series per channel for SSM_CONV; here every output is computed from the token-major
// rows of x with the arithmetic and the row condition of ggml_compute_forward_concat_ssm_conv_silu_fused. Bit-identical.
bool ggml_cont_ssm_conv_silu_fusable(const ggml_tensor * cont, const ggml_tensor * conv, const ggml_tensor * silu, int nth) {
#if GGML_HC_USE_AVX2 && defined(__GNUC__) && !defined(__clang__)
    const ggml_tensor * tv = cont->src[0]; // transpose(x) [4 - 1 + n_t, C, S], channels contiguous
    const ggml_tensor * w  = conv->src[1]; // [4, C]
    if (tv == NULL || w == NULL || conv->src[0] != cont) {
        return false;
    }
    if (cont->type != GGML_TYPE_F32 || tv->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
            conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t C = conv->ne[0], n_t = conv->ne[1], n_s = conv->ne[2];
    if (C <= 0 || n_t <= 0 || conv->ne[3] != 1 || w->ne[0] != 4 || w->ne[1] != C ||
            tv->ne[0] != 3 + n_t || tv->ne[1] != C || tv->ne[2] != n_s || tv->ne[3] != 1 ||
            !ggml_are_same_shape(cont, tv) || !ggml_is_contiguous(cont)) {
        return false;
    }
    if (tv->nb[1] != sizeof(float) || w->nb[0] != sizeof(float) || w->nb[1] != 4*sizeof(float) ||
            !ggml_is_contiguous(silu) || !ggml_are_same_shape(conv, silu)) {
        return false;
    }
    auto overlap = [](const ggml_tensor * p, const ggml_tensor * q) {
        const uintptr_t p0 = (uintptr_t) p->data, q0 = (uintptr_t) q->data;
        return p0 < q0 + ggml_nbytes(q) && q0 < p0 + ggml_nbytes(p);
    };
    // tv is a strided view: bound it by its last element
    const uintptr_t t0 = (uintptr_t) tv->data;
    const uintptr_t t1 = t0 + (tv->ne[0] - 1)*tv->nb[0] + (tv->ne[1] - 1)*tv->nb[1] + (tv->ne[2] - 1)*tv->nb[2] + sizeof(float);
    const uintptr_t s0 = (uintptr_t) silu->data, s1 = s0 + ggml_nbytes(silu);
    if (overlap(silu, w)) {
        return false;
    }
    if (s0 < t1 && t0 < s1) {
        // the allocator reused the dead x for the output: in place is safe when the output starts at a column
        // boundary of x, not after it (each token writes at or below the first column still to be read)
        const intptr_t d   = (intptr_t) s0 - (intptr_t) t0;
        const intptr_t col = (intptr_t) (C*sizeof(float));
        if (tv->nb[0] != (size_t) col || tv->nb[2] != (size_t) ((3 + n_t)*col) || d > 0 || d % col != 0) {
            return false;
        }
    }
    const int64_t dr = (C + nth - 1)/nth;
    for (int ith = 0; ith < nth; ++ith) {
        const int64_t ir = MAX(0, MIN(dr, C - dr*ith));
        if (ir % 4 != 0) {
            return false;
        }
    }
    return true;
#else
    GGML_UNUSED(cont); GGML_UNUSED(conv); GGML_UNUSED(silu); GGML_UNUSED(nth);
    return false;
#endif
}

void ggml_compute_forward_cont_ssm_conv_silu_fused(
        const ggml_compute_params * params,
        const ggml_tensor * cont,
        const ggml_tensor * conv,
        ggml_tensor * dst) {
#if GGML_HC_USE_AVX2 && defined(__GNUC__) && !defined(__clang__)
    const ggml_tensor * tv = cont->src[0];
    const ggml_tensor * w  = conv->src[1];

    const int C   = (int) conv->ne[0];
    const int n_t = (int) conv->ne[1];
    const int n_s = (int) conv->ne[2];

    const int dr  = (C + params->nth - 1)/params->nth;
    const int ir0 = dr*params->ith;
    const int ir1 = MIN(ir0 + dr, C);
    if (ir0 >= ir1) {
        return;
    }
    const int n_vec = C - C % 8;
    static const int mc_conv_silu_reg = []() {
        const char * e = getenv("MODCHIP_CONV_SILU_REG");
        return (e && atoi(e) != 0) ? 1 : 0;
    }();
    const bool silu_in_reg = mc_conv_silu_reg && (ir0 % 8 == 0);

    enum { CB = 256 };
    float wT[4][CB];
    for (int c0 = ir0; c0 < ir1; c0 += CB) {
        const int cb = MIN(CB, ir1 - c0); // a multiple of 4
        for (int j = 0; j < cb; ++j) {
            const float * wr = (const float *) ((const char *) w->data + (int64_t) (c0 + j)*w->nb[1]);
            wT[0][j] = wr[0]; wT[1][j] = wr[1]; wT[2][j] = wr[2]; wT[3][j] = wr[3];
        }
        for (int i3 = 0; i3 < n_s; ++i3) {
            const char * xb = (const char *) tv->data + (int64_t) c0*sizeof(float) + (int64_t) i3*tv->nb[2];
            for (int t = 0; t < n_t; ++t) {
                // window element k of token t: column t + k of x
                const float * e[4];
                for (int k = 0; k < 4; ++k) {
                    e[k] = (const float *) (xb + (int64_t) (t + k)*tv->nb[0]);
                }
                float * out = (float *) ((char *) dst->data + (int64_t) t*dst->nb[1] + (int64_t) i3*dst->nb[2]);
                float * o = out + c0;
                int j = 0;
                if (silu_in_reg && c0 + cb <= n_vec && (cb % 8) == 0) {
                    for (; j + 8 <= cb; j += 8) {
                        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(e[0] + j), _mm256_loadu_ps(wT[0] + j));
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(e[1] + j), _mm256_loadu_ps(wT[1] + j), acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(e[2] + j), _mm256_loadu_ps(wT[2] + j), acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(e[3] + j), _mm256_loadu_ps(wT[3] + j), acc);
                        _mm256_storeu_ps(o + j, ggml_v_silu(acc));
                    }
                } else {
                    for (; j + 8 <= cb; j += 8) {
                        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(e[0] + j), _mm256_loadu_ps(wT[0] + j));
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(e[1] + j), _mm256_loadu_ps(wT[1] + j), acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(e[2] + j), _mm256_loadu_ps(wT[2] + j), acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(e[3] + j), _mm256_loadu_ps(wT[3] + j), acc);
                        _mm256_storeu_ps(o + j, acc);
                    }
                    for (; j < cb; j += 4) {
                        __m128 acc = _mm_mul_ps(_mm_loadu_ps(e[0] + j), _mm_loadu_ps(wT[0] + j));
                        acc = _mm_fmadd_ps(_mm_loadu_ps(e[1] + j), _mm_loadu_ps(wT[1] + j), acc);
                        acc = _mm_fmadd_ps(_mm_loadu_ps(e[2] + j), _mm_loadu_ps(wT[2] + j), acc);
                        acc = _mm_fmadd_ps(_mm_loadu_ps(e[3] + j), _mm_loadu_ps(wT[3] + j), acc);
                        _mm_storeu_ps(o + j, acc);
                    }
                    ggml_ssm_conv_silu_range(out, c0, c0 + cb, n_vec);
                }
            }
        }
    }
#else
    GGML_UNUSED(params); GGML_UNUSED(cont); GGML_UNUSED(conv); GGML_UNUSED(dst);
    GGML_ABORT("cont + ssm_conv + silu fusion not built");
#endif
}
#endif

// ggml_compute_forward_ssm_scan

static void ggml_compute_forward_ssm_scan_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // s  {d_state, dim, n_head, n_seqs+}
    const ggml_tensor * src1 = dst->src[1]; // x  {dim, n_head, n_seq_tokens, n_seqs}
    const ggml_tensor * src2 = dst->src[2]; // dt {n_head, n_seq_tokens, n_seqs}
    const ggml_tensor * src3 = dst->src[3]; // A  {d_state, n_head} or {1, n_head}
    const ggml_tensor * src4 = dst->src[4]; // B  {d_state, n_group, n_seq_tokens, n_seqs}
    const ggml_tensor * src5 = dst->src[5]; // C  {d_state, n_group, n_seq_tokens, n_seqs}
    const ggml_tensor * src6 = dst->src[6]; // ids {n_seqs}

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nc = src0->ne[0]; // d_state
    const int64_t nr = src0->ne[1]; // dim
    const int64_t nh = src1->ne[1]; // n_head
    const int64_t ng = src4->ne[1];
    const int64_t nt = src1->ne[2]; // number of tokens per sequence
    const int64_t ns = src1->ne[3]; // number of sequences in the batch
    const int64_t K  = ggml_get_op_params_i32(dst, 0);

    // can't use ggml_nbytes because src1 is not necessarily contiguous
    const int64_t s_off = ggml_nelements(src1) * ggml_element_size(src1);

    GGML_ASSERT(K >= 1);
    GGML_ASSERT(ggml_nelements(src1) + K*nc*nr*nh*ns == ggml_nelements(dst));
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src2->nb[0] == sizeof(float));
    GGML_ASSERT(src3->nb[0] == sizeof(float));
    GGML_ASSERT(src4->nb[0] == sizeof(float));
    GGML_ASSERT(src5->nb[0] == sizeof(float));
    GGML_ASSERT(src6->nb[0] == sizeof(int32_t));
    GGML_ASSERT(nh % ng == 0);
    GGML_ASSERT(src3->ne[0] == 1 || K == 1);

    // heads per thread
    const int dh = (nh + nth - 1)/nth;

    // head range for this thread
    const int ih0 = dh*ith;
    const int ih1 = MIN(ih0 + dh, nh);

    const int32_t * ids = (const int32_t *) src6->data;

    for (int i3 = 0; i3 < ns; ++i3) {
        const float * s0 = (const float *) ((const char *) src0->data + ids[i3]*(src0->nb[3])); // {d_state, dim, nh, ns}
              float * s  = (      float *) ((      char *) dst->data  + i3*(src0->nb[3]) + s_off); // {d_state, dim, nh, ns}

        for (int i2 = 0; i2 < nt; ++i2) {
            const float * x  = (const float *) ((const char *) src1->data + i2*(src1->nb[2]) + i3*(src1->nb[3])); // {dim, nh, nt, ns}
            const float * dt = (const float *) ((const char *) src2->data + i2*(src2->nb[1]) + i3*(src2->nb[2])); // {nh, nt, ns}
            const float * A  = (const float *) ((const char *) src3->data); // {d_state, nh} or {1, nh}
            const float * B  = (const float *) ((const char *) src4->data + i2*(src4->nb[2]) + i3*(src4->nb[3])); // {d_state, ng, nt, ns}
            const float * C  = (const float *) ((const char *) src5->data + i2*(src5->nb[2]) + i3*(src5->nb[3])); // {d_state, ng, nt, ns}
                  float * y  = (      float *) ((      char *) dst->data + i2*(nh*nr*sizeof(float)) + i3*(nt*nh*nr*sizeof(float))); // {dim, nh, nt, ns}

            if (src3->ne[0] == 1) {
                // Mamba-2 has a scalar decay factor per head; dA can be outside the state-wise loop

                // n_head
                for (int h = ih0; h < ih1; ++h) {
                    // ref: https://github.com/state-spaces/mamba/blob/62db608da60f6fc790b8ed9f4b3225e95ca15fde/mamba_ssm/ops/triton/softplus.py#L16
                    const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
                    const float dA = expf(dt_soft_plus * A[h]);
                    const int g = h / (nh / ng); // repeat_interleave

                    // dim
                    for (int i1 = 0; i1 < nr; ++i1) {
                        const int ii = i1 + h*nr;
                        const float x_dt = x[ii] * dt_soft_plus;
                        float sumf = 0.0f;
#if defined(GGML_SIMD)
    #if defined(__ARM_FEATURE_SVE)
                        const int ggml_f32_epr = svcntw();
                        const int ggml_f32_step = 1 * ggml_f32_epr;

                        const int np = (nc & ~(ggml_f32_step - 1));

                        GGML_F32_VEC sum = GGML_F32_VEC_ZERO;

                        GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
                        GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);

                        for (int i = 0; i < np; i += ggml_f32_step) {
                            // TODO: maybe unroll more?
                            for (int j = 0; j < 1; j++) {
                                GGML_F32_VEC t0 = GGML_F32_VEC_LOAD(s0 + i + j*ggml_f32_epr + ii*nc);
                                GGML_F32_VEC t1 = GGML_F32_VEC_LOAD(B + i + j*ggml_f32_epr + g*nc);
                                GGML_F32_VEC t2 = GGML_F32_VEC_LOAD(C + i + j*ggml_f32_epr + g*nc);

                                t0 = GGML_F32_VEC_MUL(t0, adA);
                                t1 = GGML_F32_VEC_MUL(t1, axdt);

                                t0 = GGML_F32_VEC_ADD(t0, t1);

                                sum = GGML_F32_VEC_FMA(sum, t0, t2);

                                GGML_F32_VEC_STORE(s + i + j*ggml_f32_epr + ii*nc, t0);
                            }
                        }

                        sumf = GGML_F32xt_REDUCE_ONE(sum);
    #elif defined(__riscv_v)
                        int64_t np = 0;
                        if (!params->use_ref) {
                            const size_t vlmax = __riscv_vsetvlmax_e32m4();
                            vfloat32m4_t sum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

                            for (int64_t i0 = 0; i0 < nc; ) {
                                const size_t vl = __riscv_vsetvl_e32m4(nc - i0);
                                vfloat32m4_t t0 = __riscv_vle32_v_f32m4(s0 + i0 + ii*nc, vl);
                                vfloat32m4_t t1 = __riscv_vle32_v_f32m4(B + i0 + g*nc, vl);
                                vfloat32m4_t t2 = __riscv_vle32_v_f32m4(C + i0 + g*nc, vl);

                                t0 = __riscv_vfmul_vf_f32m4(t0, dA, vl);
                                t1 = __riscv_vfmul_vf_f32m4(t1, x_dt, vl);
                                t0 = __riscv_vfadd_vv_f32m4(t0, t1, vl);

                                sum = __riscv_vfmacc_vv_f32m4_tu(sum, t0, t2, vl);
                                __riscv_vse32_v_f32m4(s + i0 + ii*nc, t0, vl);
                                i0 += vl;
                            }

                            vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
                            sumf = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum, zero, vlmax));
                            np = nc;
                        }
    #else
                        const int np = (nc & ~(GGML_F32_STEP - 1));

                        GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };

                        GGML_F32_VEC adA = GGML_F32_VEC_SET1(dA);
                        GGML_F32_VEC axdt = GGML_F32_VEC_SET1(x_dt);

                        GGML_F32_VEC ax[GGML_F32_ARR];
                        GGML_F32_VEC ay[GGML_F32_ARR];
                        GGML_F32_VEC az[GGML_F32_ARR];

                        for (int i = 0; i < np; i += GGML_F32_STEP) {
                            for (int j = 0; j < GGML_F32_ARR; j++) {
                                ax[j] = GGML_F32_VEC_LOAD(s0 + i + j*GGML_F32_EPR + ii*nc);
                                ay[j] = GGML_F32_VEC_LOAD(B + i + j*GGML_F32_EPR + g*nc);
                                az[j] = GGML_F32_VEC_LOAD(C + i + j*GGML_F32_EPR + g*nc);

                                ax[j] = GGML_F32_VEC_MUL(ax[j], adA);
                                ay[j] = GGML_F32_VEC_MUL(ay[j], axdt);

                                ax[j] = GGML_F32_VEC_ADD(ax[j], ay[j]);

                                sum[j] = GGML_F32_VEC_FMA(sum[j], ax[j], az[j]);

                                GGML_F32_VEC_STORE(s + i + j*GGML_F32_EPR + ii*nc, ax[j]);
                            }
                        }

                        // reduce sum0..sum3 to sum0
                        GGML_F32_VEC_REDUCE(sumf, sum);
    #endif
#else
                        const int np = 0;
#endif
                        // d_state
                        for (int i0 = np; i0 < nc; ++i0) {
                            const int i = i0 + ii*nc;
                            const int ig = i0 + g*nc;
                            // state = prev_state * dA + dB * x
                            const float state = (s0[i] * dA) + (B[ig] * x_dt);
                            // y = rowwise_dotprod(state, C)
                            sumf += state * C[ig];
                            s[i] = state;
                        }
                        y[ii] = sumf;
                    }
                }
            } else {
                // Mamba-1 has an element-wise decay factor for the states

                // n_head
                for (int h = ih0; h < ih1; ++h) {
                    // ref: https://github.com/state-spaces/mamba/blob/62db608da60f6fc790b8ed9f4b3225e95ca15fde/mamba_ssm/ops/triton/softplus.py#L16
                    const float dt_soft_plus = ggml_compute_softplus_f32(dt[h]);
                    const int g = h / (nh / ng); // repeat_interleave

                    // dim
                    for (int i1 = 0; i1 < nr; ++i1) {
                        const int ii = i1 + h*nr;
                        const float x_dt = x[ii] * dt_soft_plus;
#if defined(__ARM_FEATURE_SVE)
                        svfloat32_t vx_dt = GGML_F32_VEC_SET1(x_dt);
                        svfloat32_t vdt_soft_plus = GGML_F32_VEC_SET1(dt_soft_plus);
                        svfloat32_t r1_vector = GGML_F32_VEC_ZERO;

                        // d_state
                        // TODO: what happens when (d_state % svcntw()) != 0?
                        for (int64_t k = 0; k < nc; k += svcntw()) {
                            svfloat32_t vA = GGML_F32_VEC_LOAD(&A[h*nc + k]);
                            svfloat32_t vB = GGML_F32_VEC_LOAD(&B[k + g*nc]);
                            svfloat32_t vC = GGML_F32_VEC_LOAD(&C[k + g*nc]);
                            svfloat32_t vs0 = GGML_F32_VEC_LOAD(&s0[ii*nc + k]);

                            svfloat32_t t1 = GGML_F32_VEC_MUL(vdt_soft_plus, vA);
                            t1 = exp_ps_sve(svptrue_b32(), t1);
                            svfloat32_t t2 = GGML_F32_VEC_MUL(vx_dt, vB);

                            vs0 = GGML_F32_VEC_FMA(t2, vs0, t1);
                            r1_vector = GGML_F32_VEC_ADD(GGML_F32_VEC_MUL(vs0, vC), r1_vector);

                            GGML_F32_VEC_STORE(&s[ii*nc + k], vs0);
                        }
                        y[ii] = GGML_F32xt_REDUCE_ONE(r1_vector);
#else
                        float sumf = 0.0f;
                        // NOTE: can't really use GGML_SIMD here because d_state is usually 16
                        //       and also because expf is used within the loop.
                        // d_state
                        for (int i0 = 0; i0 < nc; ++i0) {
                            const int i = i0 + ii*nc;
                            const int ig = i0 + g*nc;
                            // state = prev_state * dA + dB * x
                            const float state = (s0[i] * expf(dt_soft_plus * A[i0 + h*nc])) + (B[ig] * x_dt);
                            // y = rowwise_dotprod(state, C)
                            sumf += state * C[ig];
                            s[i] = state;
                        }
                        y[ii] = sumf;
#endif
                    }
                }
            }
            const int64_t slot = nt - 1 - i2;
            if (K > 1 && slot > 0 && slot < K) {
                float * s_snapshot = (float *) ((char *) dst->data + s_off + (slot*ns + i3)*(src0->nb[3]));
                for (int h = ih0; h < ih1; ++h) {
                    memcpy((char *) s_snapshot + h*src0->nb[2], (char *) s + h*src0->nb[2], src0->nb[2]);
                }
            }
            // use the output as the source when it's not the first token-wise iteration
            s0 = s;
        }
    }
}

void ggml_compute_forward_ssm_scan(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_ssm_scan_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_win_part

static void ggml_compute_forward_win_part_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)

    const int32_t nep0 = ((const int32_t *)(dst->op_params))[0];
    const int32_t nep1 = ((const int32_t *)(dst->op_params))[1];
    const int32_t w    = ((const int32_t *)(dst->op_params))[2];

    assert(ne00 == ne0);
    assert(ne3  == nep0*nep1);

    // TODO: optimize / multi-thread
    for (int py = 0; py < nep1; ++py) {
        for (int px = 0; px < nep0; ++px) {
            const int64_t i3 = py*nep0 + px;
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                for (int64_t i1 = 0; i1 < ne1; ++i1) {
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        const int64_t i02 = py*w + i2;
                        const int64_t i01 = px*w + i1;
                        const int64_t i00 = i0;

                        const int64_t i = i3*ne2*ne1*ne0 + i2*ne1*ne0    + i1*ne0   + i0;
                        const int64_t j =                  i02*ne01*ne00 + i01*ne00 + i00;

                        if (py*w + i2 >= ne02 || px*w + i1 >= ne01) {
                            ((float *) dst->data)[i] = 0.0f;
                        } else {
                            ((float *) dst->data)[i] = ((float *) src0->data)[j];
                        }
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_win_part(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_win_part_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_win_unpart

static void ggml_compute_forward_win_unpart_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne)
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne)

    const int32_t w = ((const int32_t *)(dst->op_params))[0];

    // padding
    const int px = (w - ne1%w)%w;
    //const int py = (w - ne2%w)%w;

    const int npx = (px + ne1)/w;
    //const int npy = (py + ne2)/w;

    assert(ne0 == ne00);

    // TODO: optimize / multi-thread
    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const int ip2 = i2/w;
                const int ip1 = i1/w;

                const int64_t i02 = i2%w;
                const int64_t i01 = i1%w;
                const int64_t i00 = i0;

                const int64_t i = (ip2*npx + ip1)*ne02*ne01*ne00 + i02*ne01*ne00 + i01*ne00 + i00;
                const int64_t j =                                  i2*ne1*ne0    + i1*ne0   + i0;

                ((float *) dst->data)[j] = ((float *) src0->data)[i];
            }
        }
    }
}

void ggml_compute_forward_win_unpart(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_win_unpart_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

//ggml_compute_forward_unary

void ggml_compute_forward_unary(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_unary_op op = ggml_get_unary_op(dst);

    switch (op) {
        case GGML_UNARY_OP_ABS:
            {
                ggml_compute_forward_abs(params, dst);
            } break;
        case GGML_UNARY_OP_SGN:
            {
                ggml_compute_forward_sgn(params, dst);
            } break;
        case GGML_UNARY_OP_NEG:
            {
                ggml_compute_forward_neg(params, dst);
            } break;
        case GGML_UNARY_OP_STEP:
            {
                ggml_compute_forward_step(params, dst);
            } break;
        case GGML_UNARY_OP_TANH:
            {
                ggml_compute_forward_tanh(params, dst);
            } break;
        case GGML_UNARY_OP_ELU:
            {
                ggml_compute_forward_elu(params, dst);
            } break;
        case GGML_UNARY_OP_RELU:
            {
                ggml_compute_forward_relu(params, dst);
            } break;
        case GGML_UNARY_OP_SIGMOID:
            {
                ggml_compute_forward_sigmoid(params, dst);
            } break;
        case GGML_UNARY_OP_GELU:
            {
                ggml_compute_forward_gelu(params, dst);
            } break;
        case GGML_UNARY_OP_GELU_ERF:
            {
                ggml_compute_forward_gelu_erf(params, dst);
            } break;
        case GGML_UNARY_OP_GELU_QUICK:
            {
                ggml_compute_forward_gelu_quick(params, dst);
            } break;
        case GGML_UNARY_OP_SILU:
            {
                ggml_compute_forward_silu(params, dst);
            } break;
        case GGML_UNARY_OP_HARDSWISH:
            {
                ggml_compute_forward_hardswish(params, dst);
            } break;
        case GGML_UNARY_OP_HARDSIGMOID:
            {
                ggml_compute_forward_hardsigmoid(params, dst);
            } break;
        case GGML_UNARY_OP_EXP:
            {
                ggml_compute_forward_exp(params, dst);
            } break;
        case GGML_UNARY_OP_FLOOR:
            {
                ggml_compute_forward_floor(params, dst);
            } break;
        case GGML_UNARY_OP_CEIL:
            {
                ggml_compute_forward_ceil(params, dst);
            } break;
        case GGML_UNARY_OP_ROUND:
            {
                ggml_compute_forward_round(params, dst);
            } break;
        case GGML_UNARY_OP_TRUNC:
            {
                ggml_compute_forward_trunc(params, dst);
            } break;
        case GGML_UNARY_OP_XIELU:
            {
                ggml_compute_forward_xielu(params, dst);
            } break;
        case GGML_UNARY_OP_EXPM1:
            {
                ggml_compute_forward_expm1(params, dst);
            } break;
        case GGML_UNARY_OP_SOFTPLUS:
            {
                ggml_compute_forward_softplus(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

//ggml_compute_forward_glu

void ggml_compute_forward_glu(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_glu_op op = ggml_get_glu_op(dst);

    switch (op) {
        case GGML_GLU_OP_REGLU:
            {
                ggml_compute_forward_reglu(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU:
            {
                ggml_compute_forward_geglu(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU:
            {
                ggml_compute_forward_swiglu(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU_OAI:
            {
                ggml_compute_forward_swiglu_oai(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU_ERF:
            {
                ggml_compute_forward_geglu_erf(params, dst);
            } break;
        case GGML_GLU_OP_GEGLU_QUICK:
            {
                ggml_compute_forward_geglu_quick(params, dst);
            } break;
        case GGML_GLU_OP_SWIGLU_CLAMP:
            {
                ggml_compute_forward_swiglu_clamp(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_get_rel_pos

static void ggml_compute_forward_get_rel_pos_f16(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    GGML_UNUSED(params);

    const ggml_tensor * src0 = dst->src[0];

    // ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/image_encoder.py#L292-L322

    GGML_TENSOR_UNARY_OP_LOCALS

    const int64_t w = ne1;

    ggml_fp16_t * src0_data = (ggml_fp16_t *) src0->data;
    ggml_fp16_t * dst_data  = (ggml_fp16_t *) dst->data;

    for (int64_t i2 = 0; i2 < ne2; ++i2) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            const int64_t pos = (w - i1 - 1) + i2;
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                dst_data[i2*ne1*ne0 + i1*ne0 + i0] = src0_data[pos*ne00 + i0];
            }
        }
    }
}

void ggml_compute_forward_get_rel_pos(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_get_rel_pos_f16(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_add_rel_pos

static void ggml_compute_forward_add_rel_pos_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * src2 = dst->src[2];

    const bool inplace = (bool) ((int32_t *) dst->op_params)[0];
    if (!inplace) {
        if (params->ith == 0) {
            memcpy((char *) dst->data, (char *) src0->data, ggml_nbytes(dst));
        }
        ggml_barrier(params->threadpool);
    }
    // ref: https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/modeling/image_encoder.py#L357-L359

    float * src1_data = (float *) src1->data;
    float * src2_data = (float *) src2->data;
    float * dst_data  = (float *) dst->data;

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    const int ith = params->ith;
    const int nth = params->nth;

    // total patches in dst
    const int np = ne13;

    // patches per thread
    const int dp = (np + nth - 1)/nth;

    // patch range for this thread
    const int ip0 = dp*ith;
    const int ip1 = MIN(ip0 + dp, np);

    for (int64_t i13 = ip0; i13 < ip1; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t i11 = 0; i11 < ne11; ++i11) {
                const int64_t jp1 = i13*ne12*ne11*ne10 + i12*ne11*ne10 + i11*ne10;
                for (int64_t i10 = 0; i10 < ne10; ++i10) {
                    const int64_t jp0  = jp1 + i10;
                    const float src1_e = src1_data[jp0];
                    const float src2_e = src2_data[jp0];

                    const int64_t jdh = jp0 * ne10;
                    const int64_t jdw = jdh - (ne10 - 1) * i10;

                    for (int64_t j = 0; j < ne10; ++j) {
                        dst_data[jdh + j     ] += src2_e;
                        dst_data[jdw + j*ne10] += src1_e;
                    }
                }
            }
        }
    }
}

void ggml_compute_forward_add_rel_pos(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_add_rel_pos_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_rwkv_wkv6

static void ggml_compute_forward_rwkv_wkv6_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[5]->ne[1];
    const int64_t head_size = C / HEADS;

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * k =          (float *) dst->src[0]->data;
    float * v =          (float *) dst->src[1]->data;
    float * r =          (float *) dst->src[2]->data;
    float * time_faaaa = (float *) dst->src[3]->data;
    float * time_decay = (float *) dst->src[4]->data;

    size_t t_stride = HEADS * head_size; // Same to C

    size_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    size_t h_stride_2d = head_size * head_size;

    if (ith == 0) {
        memset(dst_data, 0, T * C * sizeof(float));
    }
    ggml_barrier(params->threadpool);


    #if defined(__AVX__) && !defined(__AVX512F__)
        #define GGML_F32X GGML_F32x8
        #define GGML_F32X_SET1 GGML_F32x8_SET1
        #define GGML_F32X_LOAD GGML_F32x8_LOAD
        #define GGML_F32X_STORE GGML_F32x8_STORE
        #define GGML_F32X_MUL GGML_F32x8_MUL
        #define GGML_F32X_FMA GGML_F32x8_FMA
        #define WKV_VECTOR_SIZE 8
    #elif defined(__AVX512F__)
        #define GGML_F32X GGML_F32x16
        #define GGML_F32X_SET1 GGML_F32x16_SET1
        #define GGML_F32X_LOAD GGML_F32x16_LOAD
        #define GGML_F32X_STORE GGML_F32x16_STORE
        #define GGML_F32X_MUL GGML_F32x16_MUL
        #define GGML_F32X_FMA GGML_F32x16_FMA
        #define WKV_VECTOR_SIZE 16
    #elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
        #define GGML_F32X GGML_F32xt
        #define GGML_F32X_SET1 GGML_F32xt_SET1
        #define GGML_F32X_LOAD GGML_F32xt_LOAD
        #define GGML_F32X_STORE GGML_F32xt_STORE
        #define GGML_F32X_MUL GGML_F32xt_MUL
        #define GGML_F32X_FMA GGML_F32xt_FMA
        #define WKV_VECTOR_SIZE 8
    #elif defined(__ARM_NEON) && defined(__aarch64__)
        #define GGML_F32X GGML_F32x4
        #define GGML_F32X_SET1 GGML_F32x4_SET1
        #define GGML_F32X_LOAD GGML_F32x4_LOAD
        #define GGML_F32X_STORE GGML_F32x4_STORE
        #define GGML_F32X_MUL GGML_F32x4_MUL
        #define GGML_F32X_FMA GGML_F32x4_FMA
        #define WKV_VECTOR_SIZE 4
    #endif

    #ifdef WKV_VECTOR_SIZE
        int wkv_vector_size;
        #if defined(__ARM_FEATURE_SVE)
            wkv_vector_size = svcntw();
        #else
            wkv_vector_size = WKV_VECTOR_SIZE;
        #endif
        const int64_t vec_count = head_size / wkv_vector_size;

        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[5]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_i_offset = h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float r_val = r[t_h_i_offset];
                    float time_faaaa_val = time_faaaa[h_i_offset];
                    float time_decay_val = time_decay[t_h_i_offset];

                    // Broadcast scalar values to vectors
                    GGML_F32X k_vec = GGML_F32X_SET1(k_val);
                    GGML_F32X r_vec = GGML_F32X_SET1(r_val);
                    GGML_F32X time_faaaa_vec = GGML_F32X_SET1(time_faaaa_val);
                    GGML_F32X time_decay_vec = GGML_F32X_SET1(time_decay_val);

                    for (int64_t j = 0; j < vec_count; j++) {
                        size_t base_j = j * wkv_vector_size;
                        size_t t_h_j_offset = t_h_offset + base_j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + base_j;

                        // Load x elements at once
                        GGML_F32X v_vec = GGML_F32X_LOAD(&v[t_h_j_offset]);
                        GGML_F32X prev_state_vec = GGML_F32X_LOAD(&state_prev[h_2d_i_j_offset]);
                        GGML_F32X dst_vec = GGML_F32X_LOAD(&dst_data[t_h_j_offset]);

                        // Compute kv = v * k
                        GGML_F32X kv_vec = GGML_F32X_MUL(v_vec, k_vec);

                        // Compute temp = kv * time_faaaa + prev_state
                        GGML_F32X temp_vec = GGML_F32X_FMA(prev_state_vec, kv_vec, time_faaaa_vec);

                        // Update dst: dst += temp * r
                        dst_vec = GGML_F32X_FMA(dst_vec, temp_vec, r_vec);
                        GGML_F32X_STORE(&dst_data[t_h_j_offset], dst_vec);

                        // Update state: state = prev_state * time_decay + kv
                        GGML_F32X new_state_vec = GGML_F32X_FMA(kv_vec, prev_state_vec, time_decay_vec);
                        GGML_F32X_STORE(&state_cur[h_2d_i_j_offset], new_state_vec);
                    }

                    // Handle remaining elements, this will not be used.
                    for (int64_t j = vec_count * wkv_vector_size; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;
                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val * time_faaaa_val + prev_state_val;
                        dst_data[t_h_j_offset] += temp_val * r_val;
                        state_cur[h_2d_i_j_offset] = prev_state_val * time_decay_val + kv_val;
                    }
                }
            }
        }

    #else
        // basically fused operations:
        // dst = r @ (time_faaaa * (k @ v) + state),
        // state = time_decay * state + (k @ v),
        // recursive through each token
        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[5]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_i_offset = h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float r_val = r[t_h_i_offset];
                    float time_faaaa_val = time_faaaa[h_i_offset];
                    // RWKV v6: different time_decay for each token.
                    float time_decay_val = time_decay[t_h_i_offset];

                    for (int64_t j = 0; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val * time_faaaa_val + prev_state_val;
                        dst_data[t_h_j_offset] += temp_val * r_val;
                        state_cur[h_2d_i_j_offset] = prev_state_val * time_decay_val + kv_val;
                    }
                }
            }
        }
    #endif
}


void ggml_compute_forward_rwkv_wkv6(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rwkv_wkv6_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_gla

static void ggml_compute_forward_gla_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[4]->ne[1];
    const int64_t head_size = C / HEADS;
    const float scale = ggml_get_op_params_f32(dst, 0);

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * k = (float *) dst->src[0]->data;
    float * v = (float *) dst->src[1]->data;
    float * q = (float *) dst->src[2]->data;
    float * g = (float *) dst->src[3]->data;

    size_t t_stride = HEADS * head_size; // Same to C

    size_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    size_t h_stride_2d = head_size * head_size;

    if (ith == 0) {
        memset(dst_data, 0, T * C * sizeof(float));
    }
    ggml_barrier(params->threadpool);


    #if defined(__AVX__) && !defined(__AVX512F__)
        #define GGML_F32X GGML_F32x8
        #define GGML_F32X_SET1 GGML_F32x8_SET1
        #define GGML_F32X_LOAD GGML_F32x8_LOAD
        #define GGML_F32X_STORE GGML_F32x8_STORE
        #define GGML_F32X_MUL GGML_F32x8_MUL
        #define GGML_F32X_FMA GGML_F32x8_FMA
        #define GLA_VECTOR_SIZE 8
    #elif defined(__AVX512F__)
        #define GGML_F32X GGML_F32x16
        #define GGML_F32X_SET1 GGML_F32x16_SET1
        #define GGML_F32X_LOAD GGML_F32x16_LOAD
        #define GGML_F32X_STORE GGML_F32x16_STORE
        #define GGML_F32X_MUL GGML_F32x16_MUL
        #define GGML_F32X_FMA GGML_F32x16_FMA
        #define GLA_VECTOR_SIZE 16
    #elif defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
        #define GGML_F32X GGML_F32xt
        #define GGML_F32X_SET1 GGML_F32xt_SET1
        #define GGML_F32X_LOAD GGML_F32xt_LOAD
        #define GGML_F32X_STORE GGML_F32xt_STORE
        #define GGML_F32X_MUL GGML_F32xt_MUL
        #define GGML_F32X_FMA GGML_F32xt_FMA
        #define GLA_VECTOR_SIZE 8
    #elif defined(__ARM_NEON) && defined(__aarch64__)
        #define GGML_F32X GGML_F32x4
        #define GGML_F32X_SET1 GGML_F32x4_SET1
        #define GGML_F32X_LOAD GGML_F32x4_LOAD
        #define GGML_F32X_STORE GGML_F32x4_STORE
        #define GGML_F32X_MUL GGML_F32x4_MUL
        #define GGML_F32X_FMA GGML_F32x4_FMA
        #define GLA_VECTOR_SIZE 4
    #endif

    #ifdef GLA_VECTOR_SIZE
        int gla_vector_size;
        #if defined(__ARM_FEATURE_SVE)
            gla_vector_size = svcntw();
        #else
            gla_vector_size = GLA_VECTOR_SIZE;
        #endif
        const int64_t vec_count = head_size / gla_vector_size;

        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[4]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float q_val = q[t_h_i_offset] * scale;
                    float g_val = g[t_h_i_offset];

                    // Broadcast scalar values to vectors
                    GGML_F32X k_vec = GGML_F32X_SET1(k_val);
                    GGML_F32X q_vec = GGML_F32X_SET1(q_val);
                    GGML_F32X g_vec = GGML_F32X_SET1(g_val);

                    for (int64_t j = 0; j < vec_count; j++) {
                        size_t base_j = j * gla_vector_size;
                        size_t t_h_j_offset = t_h_offset + base_j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + base_j;

                        // Load x elements at once
                        GGML_F32X v_vec = GGML_F32X_LOAD(&v[t_h_j_offset]);
                        GGML_F32X prev_state_vec = GGML_F32X_LOAD(&state_prev[h_2d_i_j_offset]);
                        GGML_F32X dst_vec = GGML_F32X_LOAD(&dst_data[t_h_j_offset]);

                        // Compute kv = v * k
                        GGML_F32X kv_vec = GGML_F32X_MUL(v_vec, k_vec);

                        // Compute temp = prev_state * g + kv
                        GGML_F32X temp_vec = GGML_F32X_FMA(kv_vec, prev_state_vec, g_vec);

                        // Update dst: dst += temp * q
                        dst_vec = GGML_F32X_FMA(dst_vec, temp_vec, q_vec);
                        GGML_F32X_STORE(&dst_data[t_h_j_offset], dst_vec);

                        // Update state
                        GGML_F32X_STORE(&state_cur[h_2d_i_j_offset], temp_vec);
                    }

                    // Handle remaining elements, this will not be used.
                    for (int64_t j = vec_count * gla_vector_size; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;
                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = kv_val + prev_state_val * g_val;
                        dst_data[t_h_j_offset] += temp_val * q_val;
                        state_cur[h_2d_i_j_offset] = temp_val;
                    }
                }
            }
        }

    #else
        for (int64_t t = 0; t < T; t++) {
            size_t t_offset = t * t_stride;
            size_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[4]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                size_t h_offset = h * h_stride;
                size_t t_h_offset = t_offset + h_offset;
                size_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    size_t t_h_i_offset = t_h_offset + i;
                    size_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float k_val = k[t_h_i_offset];
                    float q_val = q[t_h_i_offset] * scale;
                    float g_val = g[t_h_i_offset];

                    for (int64_t j = 0; j < head_size; j++) {
                        size_t t_h_j_offset = t_h_offset + j;
                        size_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float v_val = v[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        float temp_val = prev_state_val * g_val + kv_val;
                        dst_data[t_h_j_offset] += temp_val * q_val;
                        state_cur[h_2d_i_j_offset] = temp_val;
                    }
                }
            }
        }
    #endif
}


void ggml_compute_forward_gla(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gla_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_solve_tri_f32(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // A (lower triangular)
    const struct ggml_tensor * src1 = dst->src[1];  // B (RHS)

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne00 == ne01); // A must be square
    GGML_ASSERT(ne0  == ne10); // solution cols == B cols
    GGML_ASSERT(ne1  == ne11); // solution rows == B rows

    GGML_ASSERT(ne02 == ne12 && ne12 == ne2);
    GGML_ASSERT(ne03 == ne13 && ne13 == ne3);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t k = ne10;   // number of RHS columns
    const int64_t n = ne11;   // A is n×n
    const int64_t nr = ne02 * ne03 * k; // we're parallelizing on columns here, so seq x token x column will be the unit

    // chunks per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // chunk range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const float * A = (const float *) src0->data;  // [n, n, B1, B2]
    const float * B = (const float *) src1->data;  // [n, k, B1, B2]
          float * X = (      float *) dst->data;   // [n, k, B1, B2]

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*k);
        const int64_t i02 = (ir - i03*ne02*k)/k;
        const int64_t i01 = (ir - i03*ne02*k - i02*k);

        const float * A_batch = A + i02 * nb02 / sizeof(float) + i03 * nb03 / sizeof(float);
        const float * B_batch = B + i02 * nb12 / sizeof(float) + i03 * nb13 / sizeof(float);

        float * X_batch = X + i02 * nb2 / sizeof(float) + i03 * nb3 / sizeof(float);

        for (int64_t i00 = 0; i00 < n; ++i00) {
            float sum = 0.0f;
            for (int64_t t = 0; t < i00; ++t) {
                sum += A_batch[i00 * n + t] * X_batch[t * k + i01];
            }

            const float diag = A_batch[i00 * n + i00];
            assert(diag != 0.0f && "Zero diagonal in triangular matrix");

            X_batch[i00 * k + i01] = (B_batch[i00 * k + i01] - sum) / diag;
        }
    }
}

void ggml_compute_forward_solve_tri(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        ggml_compute_forward_solve_tri_f32(params, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

// ggml_compute_forward_gated_delta_net
// modchip: n floats of committed state rows into the recurrent cache (GDN + CPY fusion). Nothing reads them again in
// this graph, so with AVX2 (no AVX-512) and a 32-byte aligned destination they are written with streaming stores (no
// read-for-ownership, the cache keeps the weights). MODCHIP_GDN_NT=0 uses memcpy.
static bool ggml_gdn_copy_state_rows(float * dst, const float * src, int64_t n) {
#if GGML_HC_USE_AVX2
    static const bool nt = [] {
        const char * e = getenv("MODCHIP_GDN_NT");
        return !(e && e[0] != '\0' && atoi(e) == 0);
    }();
    if (nt && (((uintptr_t) dst) & 31) == 0 && n % 32 == 0) {
        for (int64_t i = 0; i < n; i += 32) {
            _mm256_stream_ps(dst + i +  0, _mm256_loadu_ps(src + i +  0));
            _mm256_stream_ps(dst + i +  8, _mm256_loadu_ps(src + i +  8));
            _mm256_stream_ps(dst + i + 16, _mm256_loadu_ps(src + i + 16));
            _mm256_stream_ps(dst + i + 24, _mm256_loadu_ps(src + i + 24));
        }
        return true;
    }
#endif
    memcpy(dst, src, n * sizeof(float));
    return false;
}

#if GGML_HC_USE_AVX2
// modchip: a gate below 2^-100 decays the GDN state into denormals (microcode assist per mul/FMA: ~28 ns P-core, ~200 ns
// E-core); those tokens use float arithmetic through double, same results, no assists. MODCHIP_GDN_DENORM=0 off.
static bool ggml_gdn_dn_is_active() {
    static const bool active = [] {
        const char * e = getenv("MODCHIP_GDN_DENORM");
        return !(e && e[0] != '\0' && atoi(e) == 0);
    }();
    return active;
}
// any lane of the log gate in (-104, -69): exp(g) nonzero and below ~2^-100
static inline bool mc_gdn_dn_risk_log(const float * g, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        if (g[i] < -69.0f && g[i] > -104.0f) {
            return true;
        }
    }
    return false;
}
static inline __m256d mc_dn_lo(__m256 x) { return _mm256_cvtps_pd(_mm256_castps256_ps128(x)); }
static inline __m256d mc_dn_hi(__m256 x) { return _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1)); }
static inline __m256  mc_dn_join(__m256d lo, __m256d hi) { return _mm256_set_m128(_mm256_cvtpd_ps(hi), _mm256_cvtpd_ps(lo)); }
// a * b: exact in double, one rounding to float
static inline __m256 mc_dn_mul(__m256 a, __m256 b) {
    return mc_dn_join(_mm256_mul_pd(mc_dn_lo(a), mc_dn_lo(b)), _mm256_mul_pd(mc_dn_hi(a), mc_dn_hi(b)));
}
// a + b: the rounding to double first is innocuous for a sum of two floats (53 >= 2 * 24 + 2)
static inline __m256 mc_dn_add(__m256 a, __m256 b) {
    return mc_dn_join(_mm256_add_pd(mc_dn_lo(a), mc_dn_lo(b)), _mm256_add_pd(mc_dn_hi(a), mc_dn_hi(b)));
}
// a * b + c rounded to odd in double (a * b exact, TwoSum for the error), so the rounding to float is the FMA's own
static inline __m256d mc_dn_fma_pd(__m256d a, __m256d b, __m256d c) {
    const __m256d p  = _mm256_mul_pd(a, b);
    const __m256d s  = _mm256_add_pd(p, c);
    const __m256d bb = _mm256_sub_pd(s, p);
    const __m256d e  = _mm256_add_pd(_mm256_sub_pd(p, _mm256_sub_pd(s, bb)), _mm256_sub_pd(c, bb));
    const __m256i si  = _mm256_castpd_si256(s);
    const __m256i one = _mm256_set1_epi64x(1);
    // inexact and even: one ulp towards e (+1 on the magnitude when e has the sign of s, -1 otherwise)
    const __m256i fix  = _mm256_andnot_si256(_mm256_cmpeq_epi64(_mm256_and_si256(si, one), one),
                                             _mm256_castpd_si256(_mm256_cmp_pd(e, _mm256_setzero_pd(), _CMP_NEQ_OQ)));
    const __m256i step = _mm256_or_si256(_mm256_cmpgt_epi64(_mm256_setzero_si256(), _mm256_xor_si256(si, _mm256_castpd_si256(e))), one);
    return _mm256_castsi256_pd(_mm256_add_epi64(si, _mm256_and_si256(step, fix)));
}
static inline __m256 mc_dn_fma(__m256 a, __m256 b, __m256 c) {
    return mc_dn_join(mc_dn_fma_pd(mc_dn_lo(a), mc_dn_lo(b), mc_dn_lo(c)), mc_dn_fma_pd(mc_dn_hi(a), mc_dn_hi(b), mc_dn_hi(c)));
}
static inline __m128 mc_dn_add4(__m128 a, __m128 b) {
    return _mm256_cvtpd_ps(_mm256_add_pd(_mm256_cvtps_pd(a), _mm256_cvtps_pd(b)));
}
// hsum256_ps of the GDN kernel, same order of the sums
static inline float mc_dn_hsum(__m256 v) {
    __m128 s4 = mc_dn_add4(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s4 = mc_dn_add4(s4, _mm_movehl_ps(s4, s4));
    const __m128d d = _mm_add_sd(_mm_cvtps_pd(s4), _mm_cvtps_pd(_mm_movehdup_ps(s4)));
    return _mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(), d));
}
// (v - s) * b, two float roundings
static inline float mc_dn_submul(float v, float s, float b) {
    const __m128d vd = _mm_cvtss_sd(_mm_setzero_pd(), _mm_set_ss(v));
    const __m128d sd = _mm_cvtss_sd(_mm_setzero_pd(), _mm_set_ss(s));
    const __m128  t  = _mm_cvtsd_ss(_mm_setzero_ps(), _mm_sub_sd(vd, sd));
    const __m128d r  = _mm_mul_sd(_mm_cvtss_sd(_mm_setzero_pd(), t), _mm_cvtss_sd(_mm_setzero_pd(), _mm_set_ss(b)));
    return _mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(), r));
}
#endif

#if GGML_HC_USE_AVX2
// float a + b through double, exact
static inline float mc_dn_add1(float a, float b) {
    return _mm_cvtss_f32(_mm_cvtsd_ss(_mm_setzero_ps(), _mm_add_sd(_mm_cvtss_sd(_mm_setzero_pd(), _mm_set_ss(a)),
                                                                  _mm_cvtss_sd(_mm_setzero_pd(), _mm_set_ss(b)))));
}
#endif

// modchip: one pending token replayed on rows [j0, j1) of one head, with the arithmetic of the generic replay (decay,
// then ggml_vec_dot_f32 and ggml_vec_mad_f32 per row): rows are independent, so the row blocks of the split match it.
// gl: S_v floats of scratch for the KDA gates.
static void ggml_gdn_replay_token(float * s, const float * k, const float * v, const float * g, float beta, bool kda,
        float * gl, int64_t j0, int64_t j1, int64_t S_v) {
    float eg = 1.0f;
    if (kda) {
        for (int64_t i = 0; i < S_v; ++i) {
            gl[i] = expf(g[i]);
        }
    } else {
        eg = expf(g[0]);
    }
#if GGML_HC_USE_AVX2
    if ((S_v % 32) == 0 && ggml_gdn_dn_is_active() && mc_gdn_dn_risk_log(g, kda ? S_v : 1)) {
        // gate in the denormal range: the same operations through double (the dot keeps the 4 accumulators and the
        // reduction order of ggml_vec_dot_f32)
        const __m256 vg = _mm256_set1_ps(eg);
        for (int64_t j = j0; j < j1; ++j) {
            float * row = s + j * S_v;
            __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
            for (int64_t i = 0; i < S_v; i += 32) {
                for (int u = 0; u < 4; ++u) {
                    const __m256 m = mc_dn_mul(_mm256_loadu_ps(row + i + 8*u), kda ? _mm256_loadu_ps(gl + i + 8*u) : vg);
                    _mm256_storeu_ps(row + i + 8*u, m);
                    acc[u] = mc_dn_fma(m, _mm256_loadu_ps(k + i + 8*u), acc[u]);
                }
            }
            const __m256 a = mc_dn_add(mc_dn_add(acc[0], acc[2]), mc_dn_add(acc[1], acc[3]));
            float t[4];
            _mm_storeu_ps(t, mc_dn_add4(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1)));
            const float sum = mc_dn_add1(mc_dn_add1(t[0], t[1]), mc_dn_add1(t[2], t[3]));
            const __m256 vdj = _mm256_set1_ps(mc_dn_submul(v[j], sum, beta));
            for (int64_t i = 0; i < S_v; i += 8) {
                _mm256_storeu_ps(row + i, mc_dn_fma(_mm256_loadu_ps(k + i), vdj, _mm256_loadu_ps(row + i)));
            }
        }
        return;
    }
#endif
    for (int64_t j = j0; j < j1; ++j) {
        float * row = s + j * S_v;
        if (kda) {
            ggml_vec_mul_f32(S_v, row, row, gl);
        } else {
            ggml_vec_scale_f32(S_v, row, eg);
        }
        float sum = 0.0f;
        ggml_vec_dot_f32(S_v, &sum, 0, row, 0, k, 0, 1);
        ggml_vec_mad_f32(S_v, row, k, (v[j] - sum) * beta);
    }
}

#if GGML_HC_USE_AVX2
// modchip: recurrent GDN rows (AVX2, S_v multiple of 16): one sweep over a state row does the second pass of
// token t (S += dj k, attention . q) and the first pass of token t+1 (S *= g, . k) instead of two separate sweeps per
// token with a store and reload in between. Every element goes through the same operations in the same order (the
// value multiplied by the next gate is the one the separate pass stored and reloaded; the accumulators take the same
// chunks), so the results are bit-identical; the row's dj for t+1 is needed only at the next token, so no sweep waits
// for its own horizontal sum. Tokens whose state is snapshotted (last K of the ubatch) keep the separate passes.
// MODCHIP_GDN_FUSE=0 keeps the per token passes.
static bool ggml_gdn_fuse_is_active() {
    static const bool active = [] {
        const char * e = getenv("MODCHIP_GDN_FUSE");
        return !(e && e[0] != '\0' && atoi(e) == 0);
    }();
    return active;
}

static bool ggml_gdn_split_is_active() {
    static const bool active = [] {
        const char * e = getenv("MODCHIP_GDN_SPLIT");
        return !(e && atoi(e) == 0);
    }();
    return active;
}
#endif

static void ggml_compute_forward_gated_delta_net_one_chunk(
    const ggml_compute_params * params,
    ggml_tensor * dst,
    int64_t ir0,
    int64_t ir1,
    int64_t j0 = 0,
    int64_t j1 = -1,
    float * state_dst = nullptr) {

    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    GGML_ASSERT(src_g->ne[0] == 1 || src_g->ne[0] == S_v);
    GGML_ASSERT(src_beta->ne[0] == 1);

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(int64_t, neg, src_g, ne);
    GGML_TENSOR_LOCALS(size_t,  nbg, src_g, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const bool kda = (neg0 == S_v);

    // state rows [j0, j1) only (rows are independent across all tokens); default = all rows
    if (j1 < 0) {
        j1 = S_v;
    }

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int64_t K = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(K >= 1);
    // per-seq stride in floats (seq s starts at state + s * seq_stride)
    const int64_t state_seq_stride = src_state->nb[3] / sizeof(float);

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    const ggml_tensor * src_pk    = dst->src[6];
    const ggml_tensor * src_pv    = dst->src[7];
    const ggml_tensor * src_pgb   = dst->src[8];
    const ggml_tensor * src_n_rep = dst->src[9];
    const int64_t n_pend = src_pk ? ggml_get_op_params_i32(dst, 1) : 0;
    const bool    keep   = src_pk && ggml_get_op_params_i32(dst, 2) != 0;
    // work in the per-thread scratch state: snapshots, or a replay that keeps the new tokens pending
    const bool use_work = K > 1 || keep;

    const int64_t per_thread = GGML_PAD(S_v + (use_work ? S_v * S_v : 0), 16);
    const int ith = params->ith;
    GGML_ASSERT(params->wsize >= (params->nth * per_thread + CACHE_LINE_SIZE_F32) * sizeof(float));

    float * delta       = (float *)params->wdata + ith * per_thread + CACHE_LINE_SIZE_F32;
    float * state_work  = use_work ? (delta + S_v) : nullptr;

    // output layout: [attn_scores | new_states]
    // attn_scores: S_v * H * n_tokens * n_seqs    floats
    // new_states:  S_v * S_v * H * n_seqs * K     floats  (K snapshot slots; last min(n_tokens, K))
    const int64_t attn_score_elems    = S_v * H * n_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H * n_seqs;
    float * attn_out_base  = (float *)dst->data;
    // modchip: state_dst (GDN + CPY fusion, one seq, K == 1): the state goes straight into the cache row, which may
    // be the state input; every row block reads its own rows before writing them, so the update can run in place
    float * state_out_base = state_dst ? state_dst : (float *)dst->data + attn_score_elems;
    bool nt_used = false;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.

    const float * state_in_base = (const float *)src_state->data;

  //const int64_t rq1 = nev1 / neq1;
  //const int64_t rk1 = nev1 / nek1;
    const int64_t rq3 = nev3 / neq3;
    const int64_t rk3 = nev3 / nek3;

    const float scale = 1.0f / sqrtf((float) S_v);

#if defined(__AVX2__) || defined(__AVX512F__)
    auto hsum256_ps = [](__m256 v) -> float {
        __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v), hi);
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_movehdup_ps(s4));
        return _mm_cvtss_f32(s4);
    };
#endif
#if defined(__AVX512F__)
    auto hsum512_ps = [&](__m512 v) -> float {
        return hsum256_ps(_mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1)));
    };
#endif

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iv1 = ir % H; // head_index
        const int64_t iv3 = ir / H; // sequence

        const int64_t iq1 = iv1 % neq1;
        const int64_t ik1 = iv1 % nek1;

        const int64_t iq3 = iv3 / rq3;
        const int64_t ik3 = iv3 / rk3;

        // snapshot slot s of this (head, seq)
        auto slot_out = [&](int64_t slot) -> float * {
            return state_out_base + slot * state_size_per_snap + (iv3 * H + iv1) * S_v * S_v;
        };

        // For K=1, write directly to the single output slot to avoid an extra memcpy at the end.
        // For K>1 (and a kept replay), work in scratch and copy out per-token when the slot is in range.
        float * s_out = use_work ? state_work : slot_out(0);

        // state layout [S_v, S_v, H, n_seqs]: seq iv3 starts at iv3 * state_seq_stride.
        const float * s_in = state_in_base + iv3 * state_seq_stride + iv1 * S_v * S_v;
        bool state_loaded = false;
        if (src_pk) {
            if (s_out != s_in) {
                memcpy(s_out + j0 * S_v, s_in + j0 * S_v, (j1 - j0) * S_v * sizeof(float));
            }
            state_loaded = true;
            const int64_t n_r = ((const int32_t *) src_n_rep->data)[iv3];
            GGML_ASSERT(n_r >= 0 && n_r <= n_pend);

            const char * pk  = (const char *) src_pk->data  + iv3*src_pk->nb[3]  + ik1*src_pk->nb[1];
            const char * pv  = (const char *) src_pv->data  + iv3*src_pv->nb[3]  + iv1*src_pv->nb[1];
            const char * pgb = (const char *) src_pgb->data + iv3*src_pgb->nb[3] + iv1*src_pgb->nb[1];

            for (int64_t t = 0; t < n_r; t++) {
                const float * k_d    = (const float *) (pk  + t*src_pk->nb[2]);
                const float * v_d    = (const float *) (pv  + t*src_pv->nb[2]);
                const float * g_d    = (const float *) (pgb + t*src_pgb->nb[2]);
                const float beta_val = *(const float *) (pgb + (n_pend + t)*src_pgb->nb[2]);
                ggml_gdn_replay_token(s_out, k_d, v_d, g_d, beta_val, kda, delta, j0, j1, S_v);
            }

            // the committed state, the new tokens go on in the scratch
            if (keep) {
                if (state_dst) {
                    nt_used |= ggml_gdn_copy_state_rows(slot_out(0) + j0 * S_v, s_out + j0 * S_v, (j1 - j0) * S_v);
                } else {
                    memcpy(slot_out(0) + j0 * S_v, s_out + j0 * S_v, (j1 - j0) * S_v * sizeof(float));
                }
            }
        }
        if (n_tokens == 0) {
            if (K == 1 && !keep && !state_loaded && s_out != s_in) {
                memcpy(s_out + j0 * S_v, s_in + j0 * S_v, (j1 - j0) * S_v * sizeof(float));
            }
            continue;
        }

        // attn output pointer for first token of this (head, seq)
        float * attn_data = attn_out_base + (iv3 * n_tokens * H + iv1) * S_v;

#if GGML_HC_USE_AVX2
        if ((S_v % 16) == 0 && S_v <= 256 && ggml_gdn_fuse_is_active()) {
            auto q_at = [&](int64_t t) { return (const float *)((const char *)src_q->data + iq3 * nbq3 + t * nbq2 + iq1 * nbq1); };
            auto k_at = [&](int64_t t) { return (const float *)((const char *)src_k->data + ik3 * nbk3 + t * nbk2 + ik1 * nbk1); };
            auto v_at = [&](int64_t t) { return (const float *)((const char *)src_v->data + iv3 * nbv3 + t * nbv2 + iv1 * nbv1); };
            auto beta_at = [&](int64_t t) { return *(const float *)((const char *)src_beta->data + iv3 * nbb3 + t * nbb2 + iv1 * nbb1); };
            float gbuf[2][256];
            float djb[256];
            // gate of token t: scalar exp (returned) or per lane exps in gbuf[t & 1]
            auto gate_at = [&](int64_t t) -> float {
                const float * g_d = (const float *)((const char *)src_g->data + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);
                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) {
                        gbuf[t & 1][i] = expf(g_d[i]);
                    }
                    return 1.0f;
                }
                return expf(g_d[0]);
            };
            // first pass of token t: src rows * g -> s_out, dj
            auto pass1 = [&](int64_t t, const float * src) {
                const float * k_d = k_at(t);
                const float * v_d = v_at(t);
                const float beta_val = beta_at(t);
                const float eg = gate_at(t);
                const float * gl = gbuf[t & 1];
                const __m256 vg0 = _mm256_set1_ps(eg);
                for (int64_t j = j0; j < j1; ++j) {
                    const float * s_row = src + j * S_v;
                    float * d_row = s_out + j * S_v;
                    __m256 ak0 = _mm256_setzero_ps();
                    __m256 ak1 = _mm256_setzero_ps();
                    for (int64_t i = 0; i < S_v; i += 16) {
                        const __m256 g_a = kda ? _mm256_loadu_ps(gl + i + 0) : vg0;
                        const __m256 g_b = kda ? _mm256_loadu_ps(gl + i + 8) : vg0;
                        const __m256 m_a = _mm256_mul_ps(_mm256_loadu_ps(s_row + i + 0), g_a);
                        const __m256 m_b = _mm256_mul_ps(_mm256_loadu_ps(s_row + i + 8), g_b);
                        _mm256_storeu_ps(d_row + i + 0, m_a);
                        _mm256_storeu_ps(d_row + i + 8, m_b);
                        ak0 = _mm256_fmadd_ps(m_a, _mm256_loadu_ps(k_d + i + 0), ak0);
                        ak1 = _mm256_fmadd_ps(m_b, _mm256_loadu_ps(k_d + i + 8), ak1);
                    }
                    djb[j - j0] = (v_d[j] - hsum256_ps(_mm256_add_ps(ak0, ak1))) * beta_val;
                }
            };
            // second pass of token t alone: s_out += dj k, attention
            auto pass2 = [&](int64_t t, float * attn) {
                const float * q_d = q_at(t);
                const float * k_d = k_at(t);
                for (int64_t j = j0; j < j1; ++j) {
                    float * d_row = s_out + j * S_v;
                    const __m256 vdj = _mm256_set1_ps(djb[j - j0]);
                    __m256 aq0 = _mm256_setzero_ps();
                    __m256 aq1 = _mm256_setzero_ps();
                    for (int64_t i = 0; i < S_v; i += 16) {
                        const __m256 m_a = _mm256_fmadd_ps(vdj, _mm256_loadu_ps(k_d + i + 0), _mm256_loadu_ps(d_row + i + 0));
                        const __m256 m_b = _mm256_fmadd_ps(vdj, _mm256_loadu_ps(k_d + i + 8), _mm256_loadu_ps(d_row + i + 8));
                        _mm256_storeu_ps(d_row + i + 0, m_a);
                        _mm256_storeu_ps(d_row + i + 8, m_b);
                        aq0 = _mm256_fmadd_ps(m_a, _mm256_loadu_ps(q_d + i + 0), aq0);
                        aq1 = _mm256_fmadd_ps(m_b, _mm256_loadu_ps(q_d + i + 8), aq1);
                    }
                    attn[j] = hsum256_ps(_mm256_add_ps(aq0, aq1)) * scale;
                }
            };
            // modchip: the same two passes with float arithmetic through double, for tokens whose gate puts the
            // decayed state in the denormal range (aq stays on the float FMA: the updated rows are normal)
            const bool dn_on = ggml_gdn_dn_is_active();
            auto risk_at = [&](int64_t t) -> bool {
                const float * g_d = (const float *)((const char *)src_g->data + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);
                return dn_on && mc_gdn_dn_risk_log(g_d, kda ? S_v : 1);
            };
            auto pass1_dn = [&](int64_t t, const float * src) {
                const float * k_d = k_at(t);
                const float * v_d = v_at(t);
                const float beta_val = beta_at(t);
                const float eg = gate_at(t);
                const float * gl = gbuf[t & 1];
                const __m256 vg0 = _mm256_set1_ps(eg);
                for (int64_t j = j0; j < j1; ++j) {
                    const float * s_row = src + j * S_v;
                    float * d_row = s_out + j * S_v;
                    __m256 ak0 = _mm256_setzero_ps();
                    __m256 ak1 = _mm256_setzero_ps();
                    for (int64_t i = 0; i < S_v; i += 16) {
                        const __m256 g_a = kda ? _mm256_loadu_ps(gl + i + 0) : vg0;
                        const __m256 g_b = kda ? _mm256_loadu_ps(gl + i + 8) : vg0;
                        const __m256 m_a = mc_dn_mul(_mm256_loadu_ps(s_row + i + 0), g_a);
                        const __m256 m_b = mc_dn_mul(_mm256_loadu_ps(s_row + i + 8), g_b);
                        _mm256_storeu_ps(d_row + i + 0, m_a);
                        _mm256_storeu_ps(d_row + i + 8, m_b);
                        ak0 = mc_dn_fma(m_a, _mm256_loadu_ps(k_d + i + 0), ak0);
                        ak1 = mc_dn_fma(m_b, _mm256_loadu_ps(k_d + i + 8), ak1);
                    }
                    djb[j - j0] = mc_dn_submul(v_d[j], mc_dn_hsum(mc_dn_add(ak0, ak1)), beta_val);
                }
            };
            auto pass2_dn = [&](int64_t t, float * attn) {
                const float * q_d = q_at(t);
                const float * k_d = k_at(t);
                for (int64_t j = j0; j < j1; ++j) {
                    float * d_row = s_out + j * S_v;
                    const __m256 vdj = _mm256_set1_ps(djb[j - j0]);
                    __m256 aq0 = _mm256_setzero_ps();
                    __m256 aq1 = _mm256_setzero_ps();
                    for (int64_t i = 0; i < S_v; i += 16) {
                        const __m256 m_a = mc_dn_fma(vdj, _mm256_loadu_ps(k_d + i + 0), _mm256_loadu_ps(d_row + i + 0));
                        const __m256 m_b = mc_dn_fma(vdj, _mm256_loadu_ps(k_d + i + 8), _mm256_loadu_ps(d_row + i + 8));
                        _mm256_storeu_ps(d_row + i + 0, m_a);
                        _mm256_storeu_ps(d_row + i + 8, m_b);
                        aq0 = _mm256_fmadd_ps(m_a, _mm256_loadu_ps(q_d + i + 0), aq0);
                        aq1 = _mm256_fmadd_ps(m_b, _mm256_loadu_ps(q_d + i + 8), aq1);
                    }
                    attn[j] = hsum256_ps(_mm256_add_ps(aq0, aq1)) * scale;
                }
            };
            // second pass of token t and first pass of token t+1 in one sweep
            auto pass21 = [&](int64_t t, float * attn) {
                const float * q_d = q_at(t);
                const float * k_d = k_at(t);
                const float * k_n = k_at(t + 1);
                const float * v_n = v_at(t + 1);
                const float beta_n = beta_at(t + 1);
                const float eg = gate_at(t + 1);
                const float * gl = gbuf[(t + 1) & 1];
                const __m256 vg0 = _mm256_set1_ps(eg);
                for (int64_t j = j0; j < j1; ++j) {
                    float * d_row = s_out + j * S_v;
                    const __m256 vdj = _mm256_set1_ps(djb[j - j0]);
                    __m256 aq0 = _mm256_setzero_ps();
                    __m256 aq1 = _mm256_setzero_ps();
                    __m256 ak0 = _mm256_setzero_ps();
                    __m256 ak1 = _mm256_setzero_ps();
                    for (int64_t i = 0; i < S_v; i += 16) {
                        const __m256 m_a = _mm256_fmadd_ps(vdj, _mm256_loadu_ps(k_d + i + 0), _mm256_loadu_ps(d_row + i + 0));
                        const __m256 m_b = _mm256_fmadd_ps(vdj, _mm256_loadu_ps(k_d + i + 8), _mm256_loadu_ps(d_row + i + 8));
                        aq0 = _mm256_fmadd_ps(m_a, _mm256_loadu_ps(q_d + i + 0), aq0);
                        aq1 = _mm256_fmadd_ps(m_b, _mm256_loadu_ps(q_d + i + 8), aq1);
                        const __m256 g_a = kda ? _mm256_loadu_ps(gl + i + 0) : vg0;
                        const __m256 g_b = kda ? _mm256_loadu_ps(gl + i + 8) : vg0;
                        const __m256 n_a = _mm256_mul_ps(m_a, g_a);
                        const __m256 n_b = _mm256_mul_ps(m_b, g_b);
                        _mm256_storeu_ps(d_row + i + 0, n_a);
                        _mm256_storeu_ps(d_row + i + 8, n_b);
                        ak0 = _mm256_fmadd_ps(n_a, _mm256_loadu_ps(k_n + i + 0), ak0);
                        ak1 = _mm256_fmadd_ps(n_b, _mm256_loadu_ps(k_n + i + 8), ak1);
                    }
                    attn[j] = hsum256_ps(_mm256_add_ps(aq0, aq1)) * scale;
                    djb[j - j0] = (v_n[j] - hsum256_ps(_mm256_add_ps(ak0, ak1))) * beta_n;
                }
            };
            const float * s_first = state_loaded ? s_out : s_in;
            bool r_cur = risk_at(0);
            if (r_cur) { pass1_dn(0, s_first); } else { pass1(0, s_first); }
            for (int64_t t = 0; t < n_tokens; t++) {
                float * attn_t = attn_data + t * S_v * H;
                const int64_t target_slot = n_tokens - 1 - t;
                const bool snap = K > 1 && target_slot < K;
                const bool r_next = t + 1 < n_tokens && risk_at(t + 1);
                if (t + 1 < n_tokens && !snap) {
                    if (!r_cur && !r_next) {
                        pass21(t, attn_t);
                    } else {
                        // the fused sweep equals pass 2 of t then pass 1 of t+1
                        if (r_cur)  { pass2_dn(t, attn_t); }    else { pass2(t, attn_t); }
                        if (r_next) { pass1_dn(t + 1, s_out); } else { pass1(t + 1, s_out); }
                    }
                    r_cur = r_next;
                    continue;
                }
                if (r_cur) { pass2_dn(t, attn_t); } else { pass2(t, attn_t); }
                if (snap) {
                    memcpy(slot_out(target_slot) + j0 * S_v, s_out + j0 * S_v, (j1 - j0) * S_v * sizeof(float));
                }
                if (t + 1 < n_tokens) {
                    if (r_next) { pass1_dn(t + 1, s_out); } else { pass1(t + 1, s_out); }
                }
                r_cur = r_next;
            }
            continue;
        }
#endif

        for (int64_t t = 0; t < n_tokens; t++) {
            const float * GGML_RESTRICT q_d = (const float *)((const char *)src_q->data + iq3 * nbq3 + t * nbq2 + iq1 * nbq1);
            const float * GGML_RESTRICT k_d = (const float *)((const char *)src_k->data + ik3 * nbk3 + t * nbk2 + ik1 * nbk1);
            const float * GGML_RESTRICT v_d = (const float *)((const char *)src_v->data + iv3 * nbv3 + t * nbv2 + iv1 * nbv1);

            const float beta_val = *(const float *)((const char *)src_beta->data + iv3 * nbb3 + t * nbb2 + iv1 * nbb1);
            const float * GGML_RESTRICT g_d = (const float *)((const char *)src_g->data + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);

            // Fuse t == 0 state load with decay + delta + outer-product + query projection:
            // each row j of s_out (s_out[j*S_v + i] = S[i][j]) is 100% independent within token t!
            const float * s_src_mat = (t == 0 && !state_loaded) ? s_in : s_out;
            float exp_g0 = 1.0f;
            if (kda) {
                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
            } else {
                exp_g0 = expf(g_d[0]);
            }


#if defined(__AVX512F__)
            if (S_v == 128) {
                const __m512 k0 = _mm512_loadu_ps(k_d +   0), k1 = _mm512_loadu_ps(k_d +  16);
                const __m512 k2 = _mm512_loadu_ps(k_d +  32), k3 = _mm512_loadu_ps(k_d +  48);
                const __m512 k4 = _mm512_loadu_ps(k_d +  64), k5 = _mm512_loadu_ps(k_d +  80);
                const __m512 k6 = _mm512_loadu_ps(k_d +  96), k7 = _mm512_loadu_ps(k_d + 112);

                const __m512 q0 = _mm512_loadu_ps(q_d +   0), q1 = _mm512_loadu_ps(q_d +  16);
                const __m512 q2 = _mm512_loadu_ps(q_d +  32), q3 = _mm512_loadu_ps(q_d +  48);
                const __m512 q4 = _mm512_loadu_ps(q_d +  64), q5 = _mm512_loadu_ps(q_d +  80);
                const __m512 q6 = _mm512_loadu_ps(q_d +  96), q7 = _mm512_loadu_ps(q_d + 112);

                const __m512 g0 = kda ? _mm512_loadu_ps(delta +   0) : _mm512_set1_ps(exp_g0);
                const __m512 g1 = kda ? _mm512_loadu_ps(delta +  16) : g0;
                const __m512 g2 = kda ? _mm512_loadu_ps(delta +  32) : g0;
                const __m512 g3 = kda ? _mm512_loadu_ps(delta +  48) : g0;
                const __m512 g4 = kda ? _mm512_loadu_ps(delta +  64) : g0;
                const __m512 g5 = kda ? _mm512_loadu_ps(delta +  80) : g0;
                const __m512 g6 = kda ? _mm512_loadu_ps(delta +  96) : g0;
                const __m512 g7 = kda ? _mm512_loadu_ps(delta + 112) : g0;

                for (int64_t j = j0; j < j1; ++j) {
                    const float * s_row = s_src_mat + j * 128;
                    float       * d_row = s_out     + j * 128;

                    __m512 m0 = _mm512_mul_ps(_mm512_loadu_ps(s_row +   0), g0);
                    __m512 m1 = _mm512_mul_ps(_mm512_loadu_ps(s_row +  16), g1);
                    __m512 m2 = _mm512_mul_ps(_mm512_loadu_ps(s_row +  32), g2);
                    __m512 m3 = _mm512_mul_ps(_mm512_loadu_ps(s_row +  48), g3);
                    __m512 m4 = _mm512_mul_ps(_mm512_loadu_ps(s_row +  64), g4);
                    __m512 m5 = _mm512_mul_ps(_mm512_loadu_ps(s_row +  80), g5);
                    __m512 m6 = _mm512_mul_ps(_mm512_loadu_ps(s_row +  96), g6);
                    __m512 m7 = _mm512_mul_ps(_mm512_loadu_ps(s_row + 112), g7);

                    __m512 ak0 = _mm512_mul_ps(m0, k0);
                    __m512 ak1 = _mm512_mul_ps(m1, k1);
                    ak0 = _mm512_fmadd_ps(m2, k2, ak0);
                    ak1 = _mm512_fmadd_ps(m3, k3, ak1);
                    ak0 = _mm512_fmadd_ps(m4, k4, ak0);
                    ak1 = _mm512_fmadd_ps(m5, k5, ak1);
                    ak0 = _mm512_fmadd_ps(m6, k6, ak0);
                    ak1 = _mm512_fmadd_ps(m7, k7, ak1);

                    const float sum_k = hsum512_ps(_mm512_add_ps(ak0, ak1));
                    const __m512 vdj  = _mm512_set1_ps((v_d[j] - sum_k) * beta_val);

                    m0 = _mm512_fmadd_ps(vdj, k0, m0); _mm512_storeu_ps(d_row +   0, m0);
                    m1 = _mm512_fmadd_ps(vdj, k1, m1); _mm512_storeu_ps(d_row +  16, m1);
                    m2 = _mm512_fmadd_ps(vdj, k2, m2); _mm512_storeu_ps(d_row +  32, m2);
                    m3 = _mm512_fmadd_ps(vdj, k3, m3); _mm512_storeu_ps(d_row +  48, m3);
                    m4 = _mm512_fmadd_ps(vdj, k4, m4); _mm512_storeu_ps(d_row +  64, m4);
                    m5 = _mm512_fmadd_ps(vdj, k5, m5); _mm512_storeu_ps(d_row +  80, m5);
                    m6 = _mm512_fmadd_ps(vdj, k6, m6); _mm512_storeu_ps(d_row +  96, m6);
                    m7 = _mm512_fmadd_ps(vdj, k7, m7); _mm512_storeu_ps(d_row + 112, m7);

                    __m512 aq0 = _mm512_mul_ps(m0, q0);
                    __m512 aq1 = _mm512_mul_ps(m1, q1);
                    aq0 = _mm512_fmadd_ps(m2, q2, aq0);
                    aq1 = _mm512_fmadd_ps(m3, q3, aq1);
                    aq0 = _mm512_fmadd_ps(m4, q4, aq0);
                    aq1 = _mm512_fmadd_ps(m5, q5, aq1);
                    aq0 = _mm512_fmadd_ps(m6, q6, aq0);
                    aq1 = _mm512_fmadd_ps(m7, q7, aq1);

                    attn_data[j] = hsum512_ps(_mm512_add_ps(aq0, aq1)) * scale;
                }
            } else
#endif
#if GGML_HC_USE_AVX2
            if ((S_v % 16) == 0 && ggml_gdn_dn_is_active() && mc_gdn_dn_risk_log(g_d, kda ? S_v : 1)) {
                // modchip: gate in the denormal range: the rows below with float arithmetic through double
                const __m256 vg0 = _mm256_set1_ps(exp_g0);
                for (int64_t j = j0; j < j1; ++j) {
                    const float * s_row = s_src_mat + j * S_v;
                    float       * d_row = s_out     + j * S_v;
                    __m256 ak0 = _mm256_setzero_ps();
                    __m256 ak1 = _mm256_setzero_ps();
                    for (int64_t i = 0; i < S_v; i += 16) {
                        const __m256 g_a = kda ? _mm256_loadu_ps(delta + i + 0) : vg0;
                        const __m256 g_b = kda ? _mm256_loadu_ps(delta + i + 8) : vg0;
                        const __m256 m_a = mc_dn_mul(_mm256_loadu_ps(s_row + i + 0), g_a);
                        const __m256 m_b = mc_dn_mul(_mm256_loadu_ps(s_row + i + 8), g_b);
                        _mm256_storeu_ps(d_row + i + 0, m_a);
                        _mm256_storeu_ps(d_row + i + 8, m_b);
                        ak0 = mc_dn_fma(m_a, _mm256_loadu_ps(k_d + i + 0), ak0);
                        ak1 = mc_dn_fma(m_b, _mm256_loadu_ps(k_d + i + 8), ak1);
                    }
                    const float dj = mc_dn_submul(v_d[j], mc_dn_hsum(mc_dn_add(ak0, ak1)), beta_val);
                    const __m256 vdj = _mm256_set1_ps(dj);
                    __m256 aq0 = _mm256_setzero_ps();
                    __m256 aq1 = _mm256_setzero_ps();
                    for (int64_t i = 0; i < S_v; i += 16) {
                        const __m256 m_a = mc_dn_fma(vdj, _mm256_loadu_ps(k_d + i + 0), _mm256_loadu_ps(d_row + i + 0));
                        const __m256 m_b = mc_dn_fma(vdj, _mm256_loadu_ps(k_d + i + 8), _mm256_loadu_ps(d_row + i + 8));
                        _mm256_storeu_ps(d_row + i + 0, m_a);
                        _mm256_storeu_ps(d_row + i + 8, m_b);
                        aq0 = _mm256_fmadd_ps(m_a, _mm256_loadu_ps(q_d + i + 0), aq0);
                        aq1 = _mm256_fmadd_ps(m_b, _mm256_loadu_ps(q_d + i + 8), aq1);
                    }
                    attn_data[j] = hsum256_ps(_mm256_add_ps(aq0, aq1)) * scale;
                }
            } else
#endif
            {
                for (int64_t j = j0; j < j1; ++j) {
                    const float * s_row = s_src_mat + j * S_v;
                    float       * d_row = s_out     + j * S_v;
                    int64_t i = 0;
                    float sum_k = 0.0f;
#if defined(__AVX512F__)
                    __m512 ak = _mm512_setzero_ps();
                    const __m512 vg0 = _mm512_set1_ps(exp_g0);
                    for (; i + 16 <= S_v; i += 16) {
                        const __m512 g = kda ? _mm512_loadu_ps(delta + i) : vg0;
                        const __m512 m = _mm512_mul_ps(_mm512_loadu_ps(s_row + i), g);
                        _mm512_storeu_ps(d_row + i, m);
                        ak = _mm512_fmadd_ps(m, _mm512_loadu_ps(k_d + i), ak);
                    }
                    sum_k = hsum512_ps(ak);
#elif defined(__AVX2__) && defined(__FMA__)
                    __m256 ak0 = _mm256_setzero_ps();
                    __m256 ak1 = _mm256_setzero_ps();
                    const __m256 vg0 = _mm256_set1_ps(exp_g0);
                    for (; i + 16 <= S_v; i += 16) {
                        const __m256 g_a = kda ? _mm256_loadu_ps(delta + i + 0) : vg0;
                        const __m256 g_b = kda ? _mm256_loadu_ps(delta + i + 8) : vg0;
                        const __m256 m_a = _mm256_mul_ps(_mm256_loadu_ps(s_row + i + 0), g_a);
                        const __m256 m_b = _mm256_mul_ps(_mm256_loadu_ps(s_row + i + 8), g_b);
                        _mm256_storeu_ps(d_row + i + 0, m_a);
                        _mm256_storeu_ps(d_row + i + 8, m_b);
                        ak0 = _mm256_fmadd_ps(m_a, _mm256_loadu_ps(k_d + i + 0), ak0);
                        ak1 = _mm256_fmadd_ps(m_b, _mm256_loadu_ps(k_d + i + 8), ak1);
                    }
                    for (; i + 8 <= S_v; i += 8) {
                        const __m256 g_a = kda ? _mm256_loadu_ps(delta + i) : vg0;
                        const __m256 m_a = _mm256_mul_ps(_mm256_loadu_ps(s_row + i), g_a);
                        _mm256_storeu_ps(d_row + i, m_a);
                        ak0 = _mm256_fmadd_ps(m_a, _mm256_loadu_ps(k_d + i), ak0);
                    }
                    sum_k = hsum256_ps(_mm256_add_ps(ak0, ak1));
#endif
                    for (; i < S_v; ++i) {
                        const float m = s_row[i] * (kda ? delta[i] : exp_g0);
                        d_row[i] = m;
                        sum_k += m * k_d[i];
                    }

                    const float dj = (v_d[j] - sum_k) * beta_val;
                    i = 0;
                    float sum_q = 0.0f;
#if defined(__AVX512F__)
                    __m512 aq = _mm512_setzero_ps();
                    const __m512 vdj = _mm512_set1_ps(dj);
                    for (; i + 16 <= S_v; i += 16) {
                        const __m512 m = _mm512_fmadd_ps(vdj, _mm512_loadu_ps(k_d + i), _mm512_loadu_ps(d_row + i));
                        _mm512_storeu_ps(d_row + i, m);
                        aq = _mm512_fmadd_ps(m, _mm512_loadu_ps(q_d + i), aq);
                    }
                    sum_q = hsum512_ps(aq);
#elif defined(__AVX2__) && defined(__FMA__)
                    __m256 aq0 = _mm256_setzero_ps();
                    __m256 aq1 = _mm256_setzero_ps();
                    const __m256 vdj = _mm256_set1_ps(dj);
                    for (; i + 16 <= S_v; i += 16) {
                        const __m256 m_a = _mm256_fmadd_ps(vdj, _mm256_loadu_ps(k_d + i + 0), _mm256_loadu_ps(d_row + i + 0));
                        const __m256 m_b = _mm256_fmadd_ps(vdj, _mm256_loadu_ps(k_d + i + 8), _mm256_loadu_ps(d_row + i + 8));
                        _mm256_storeu_ps(d_row + i + 0, m_a);
                        _mm256_storeu_ps(d_row + i + 8, m_b);
                        aq0 = _mm256_fmadd_ps(m_a, _mm256_loadu_ps(q_d + i + 0), aq0);
                        aq1 = _mm256_fmadd_ps(m_b, _mm256_loadu_ps(q_d + i + 8), aq1);
                    }
                    for (; i + 8 <= S_v; i += 8) {
                        const __m256 m_a = _mm256_fmadd_ps(vdj, _mm256_loadu_ps(k_d + i), _mm256_loadu_ps(d_row + i));
                        _mm256_storeu_ps(d_row + i, m_a);
                        aq0 = _mm256_fmadd_ps(m_a, _mm256_loadu_ps(q_d + i), aq0);
                    }
                    sum_q = hsum256_ps(_mm256_add_ps(aq0, aq1));
#endif
                    for (; i < S_v; ++i) {
                        const float m = d_row[i] + dj * k_d[i];
                        d_row[i] = m;
                        sum_q += m * q_d[i];
                    }
                    attn_data[j] = sum_q * scale;
                }
            }

            attn_data += S_v * H; // advance to next token

            if (K > 1) {
                const int64_t target_slot = n_tokens - 1 - t;
                if (target_slot >= 0 && target_slot < K) {
                    memcpy(slot_out(target_slot) + j0 * S_v, s_out + j0 * S_v, (j1 - j0) * S_v * sizeof(float));
                }
            }
        }
    }
#if GGML_HC_USE_AVX2
    if (nt_used) {
        // order the streaming stores before the end of the op
        _mm_sfence();
    }
#else
    GGML_UNUSED(nt_used);
#endif
}


#if GGML_HC_USE_AVX2
// modchip: take the GDN blocks dynamically also for few tokens (decode): P-cores, their hyperthreads and E-cores
// do not run at the same speed. MODCHIP_GDN_DYN_DECODE=0 keeps the static split below 16 tokens.
static int mc_gdn_dyn_min_t(void) {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("MODCHIP_GDN_DYN_DECODE");
        v = (e && e[0] != '\0' && atoi(e) == 0) ? 16 : 1;
    }
    return v;
}
#endif

// ggml_compute_forward_gated_delta_net, upstream kernel (llama.cpp f35cbcac): modchip runs it for q, k and v that are not
// F32 (BF16), the F32 inputs take ggml_compute_forward_gated_delta_net_f32 below
// T: type of q, k and v
template <typename T>
static void ggml_compute_forward_gated_delta_net_ref_one_chunk(
    const ggml_compute_params * params,
    ggml_tensor * dst,
    int64_t ir0,
    int64_t ir1) {

    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    GGML_ASSERT(src_g->ne[0] == 1 || src_g->ne[0] == S_v);
    GGML_ASSERT(src_beta->ne[0] == 1);

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(int64_t, neg, src_g, ne);
    GGML_TENSOR_LOCALS(size_t,  nbg, src_g, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const bool kda = (neg0 == S_v);

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int64_t K = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(K >= 1);
    // per-seq stride in floats (seq s starts at state + s * seq_stride)
    const int64_t state_seq_stride = src_state->nb[3] / sizeof(float);

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    const ggml_tensor * src_pk    = dst->src[6];
    const ggml_tensor * src_pv    = dst->src[7];
    const ggml_tensor * src_pgb   = dst->src[8];
    const ggml_tensor * src_n_rep = dst->src[9];
    const int64_t n_pend = src_pk ? ggml_get_op_params_i32(dst, 1) : 0;
    const bool    keep   = src_pk && ggml_get_op_params_i32(dst, 2) != 0;

    // q, k and v rows that are not F32 are converted to F32 rows in the work buffer
    constexpr bool convert_qkv = !std::is_same_v<T, float>;

    const int64_t per_thread = S_v + (K > 1 || keep ? S_v * S_v : 0) + (convert_qkv ? 3 * S_v : 0);
    const int ith = params->ith;
    GGML_ASSERT(params->wsize >= (params->nth * per_thread + CACHE_LINE_SIZE_F32) * sizeof(float));

    float * delta       = (float *)params->wdata + ith * per_thread + CACHE_LINE_SIZE_F32;
    float * state_work  = K > 1 || keep ? (delta + S_v) : nullptr;
    float * qkv_rows    = convert_qkv ? (delta + S_v + (state_work ? S_v * S_v : 0)) : nullptr;

    // output layout: [attn_scores | new_states]
    // attn_scores: S_v * H * n_tokens * n_seqs    floats
    // new_states:  S_v * S_v * H * n_seqs * K     floats  (K snapshot slots; last min(n_tokens, K))
    const int64_t attn_score_elems    = S_v * H * n_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H * n_seqs;
    float * attn_out_base  = (float *)dst->data;
    float * state_out_base = (float *)dst->data + attn_score_elems;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.

    const float * state_in_base = (const float *)src_state->data;

  //const int64_t rq1 = nev1 / neq1;
  //const int64_t rk1 = nev1 / nek1;
    const int64_t rq3 = nev3 / neq3;
    const int64_t rk3 = nev3 / nek3;

    const float scale = 1.0f / sqrtf((float) S_v);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iv1 = ir % H; // head_index
        const int64_t iv3 = ir / H; // sequence

        const int64_t iq1 = iv1 % neq1;
        const int64_t ik1 = iv1 % nek1;

        const int64_t iq3 = iv3 / rq3;
        const int64_t ik3 = iv3 / rk3;

        // For K=1, write directly to the single output slot to avoid an extra memcpy at the end.
        // For K>1, work in scratch and copy out per-token when the slot is in range.
        float * s_out = (K > 1 || keep)
            ? state_work
            : state_out_base + (iv3 * H + iv1) * S_v * S_v;

        // copy input state into the working buffer and operate in-place
        // state layout [S_v, S_v, H, n_seqs]: seq iv3 starts at iv3 * state_seq_stride.
        const float * s_in = state_in_base + iv3 * state_seq_stride + iv1 * S_v * S_v;
        memcpy(s_out, s_in, S_v * S_v * sizeof(float));

        if (src_pk) {
            const int64_t n_r = ((const int32_t *) src_n_rep->data)[iv3];
            GGML_ASSERT(n_r >= 0 && n_r <= n_pend);

            const char * pk  = (const char *) src_pk->data  + iv3*src_pk->nb[3]  + ik1*src_pk->nb[1];
            const char * pv  = (const char *) src_pv->data  + iv3*src_pv->nb[3]  + iv1*src_pv->nb[1];
            const char * pgb = (const char *) src_pgb->data + iv3*src_pgb->nb[3] + iv1*src_pgb->nb[1];

            for (int64_t t = 0; t < n_r; t++) {
                const float * k_d    = (const float *) (pk  + t*src_pk->nb[2]);
                const float * v_d    = (const float *) (pv  + t*src_pv->nb[2]);
                const float * g_d    = (const float *) (pgb + t*src_pgb->nb[2]);
                const float beta_val = *(const float *) (pgb + (n_pend + t)*src_pgb->nb[2]);

                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) {
                        delta[i] = expf(g_d[i]);
                    }
                    for (int64_t j = 0; j < S_v; ++j) {
                        ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                    }
                } else {
                    ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                    delta[j] = (v_d[j] - sum) * beta_val;
                }

                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
                }
            }

            // the committed state, the new tokens go on in the scratch
            if (keep) {
                memcpy(state_out_base + (iv3 * H + iv1) * S_v * S_v, s_out, S_v * S_v * sizeof(float));
            }
        }

        // attn output pointer for first token of this (head, seq)
        float * attn_data = attn_out_base + (iv3 * n_tokens * H + iv1) * S_v;

        for (int64_t t = 0; t < n_tokens; t++) {
            const T * q_t = (const T *)((const char *)src_q->data + iq3 * nbq3 + t * nbq2 + iq1 * nbq1);
            const T * k_t = (const T *)((const char *)src_k->data + ik3 * nbk3 + t * nbk2 + ik1 * nbk1);
            const T * v_t = (const T *)((const char *)src_v->data + iv3 * nbv3 + t * nbv2 + iv1 * nbv1);

            const float * q_d;
            const float * k_d;
            const float * v_d;
            if constexpr (convert_qkv) {
                for (int64_t i = 0; i < S_v; ++i) {
                    qkv_rows[i]           = type_conversion_table<T>::to_f32(q_t[i]);
                    qkv_rows[S_v + i]     = type_conversion_table<T>::to_f32(k_t[i]);
                    qkv_rows[2 * S_v + i] = type_conversion_table<T>::to_f32(v_t[i]);
                }
                q_d = qkv_rows;
                k_d = qkv_rows + S_v;
                v_d = qkv_rows + 2 * S_v;
            } else {
                q_d = q_t;
                k_d = k_t;
                v_d = v_t;
            }

            const float beta_val = *(const float *)((const char *)src_beta->data + iv3 * nbb3 + t * nbb2 + iv1 * nbb1);
            const float * g_d    =  (const float *)((const char *)src_g->data    + iv3 * nbg3 + t * nbg2 + iv1 * nbg1);

            // state is stored transposed: s_out[j*S_v + i] = S[i][j]
            // so row j of s_out = column j of S (contiguous access)

            if (kda) {
                // precompute exp(g) into delta scratch (reused below)
                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
                // S[i][:] *= exp(g[i]) => for each row j of M: M[j][i] *= exp(g[i])
                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                }
            } else {
                ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
            }

            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                delta[j] = (v_d[j] - sum) * beta_val;
            }

            // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]
            for (int64_t j = 0; j < S_v; ++j) {
                ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
            }

            // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                attn_data[j] = sum * scale;
            }

            attn_data += S_v * H; // advance to next token

            if (K > 1) {
                const int64_t target_slot = n_tokens - 1 - t;
                if (target_slot >= 0 && target_slot < K) {
                    float * curr_state_o = state_out_base + target_slot * state_size_per_snap +
                                     (iv3 * H + iv1) * S_v * S_v;
                    memcpy(curr_state_o, s_out, S_v * S_v * sizeof(float));
                }
            }
        }
    }
}


template <typename T>
static void ggml_compute_forward_gated_delta_net_ref(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    ggml_tensor * V = dst->src[2];
    int64_t nr = V->ne[1] * V->ne[3];

    // disable for NUMA
    const bool disable_chunking = ggml_is_numa();

    int nth = params->nth;
    int ith = params->ith;

    // 4x chunks per thread
    int nth_scaled = nth * 4;
    int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
    int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

    if (nth == 1 || nchunk < nth || disable_chunking) {
      nchunk = nth;
    }

    if (ith == 0) {
      ggml_threadpool_chunk_set(params->threadpool, nth);
    }

    ggml_barrier(params->threadpool);

    const int64_t dr = (nr + nchunk - 1) / nchunk;

    int current_chunk = ith;

    while (current_chunk < nchunk) {
        const int64_t ir0 = dr * current_chunk;
        const int64_t ir1 = MIN(ir0 + dr, nr);

        ggml_compute_forward_gated_delta_net_ref_one_chunk<T>(params, dst, ir0, ir1);
        current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}

static void ggml_compute_forward_gated_delta_net_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        float * state_dst = nullptr) {

    ggml_tensor * V = dst->src[2];
    const int64_t nr  = V->ne[1] * V->ne[3];
    const int     nth = params->nth;
    const int     ith = params->ith;

#if GGML_HC_USE_AVX2
    // modchip: split each head into 32-row blocks of the state (rows are independent across all tokens).
    // All threads get work (32 heads on 10 threads left 2 idle), the 16 KB block stays in L1 across the
    // ubatch, and prefill takes blocks dynamically so P and E cores balance. Same per-row arithmetic.
    // MODCHIP_GDN_SPLIT=0 keeps the per-head split below.
    if (ggml_gdn_split_is_active() && V->ne[0] % 32 == 0) {
        const int64_t S_v    = V->ne[0];
        const int64_t nb     = S_v / 32;
        const int64_t nitems = nr * nb;
        // the planner sizes the per-thread scratch for MIN(n_threads, nr) threads
        const int nt = (int) MIN((int64_t) nth, nr);
        if (V->ne[2] >= mc_gdn_dyn_min_t()) {
            if (ith == 0) {
                ggml_threadpool_chunk_set(params->threadpool, nt);
            }
            ggml_barrier(params->threadpool);
            if (ith >= nt) {
                return;
            }
            for (int64_t it = ith; it < nitems; it = ggml_threadpool_chunk_add(params->threadpool, 1)) {
                const int64_t jb = (it % nb) * 32;
                ggml_compute_forward_gated_delta_net_one_chunk(params, dst, it / nb, it / nb + 1, jb, jb + 32, state_dst);
            }
        } else {
            if (ith >= nt) {
                return;
            }
            const int64_t di  = (nitems + nt - 1) / nt;
            const int64_t it1 = MIN(di * (ith + 1), nitems);
            for (int64_t it = di * ith; it < it1; ++it) {
                const int64_t jb = (it % nb) * 32;
                ggml_compute_forward_gated_delta_net_one_chunk(params, dst, it / nb, it / nb + 1, jb, jb + 32, state_dst);
            }
        }
        return;
    }
#endif

    // Static Dual-CCD L3 head partitioning with zero extra barrier / atomic overhead:
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);
    if (ir0 < ir1) {
        ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1, 0, -1, state_dst);
    }
}

void ggml_compute_forward_gated_delta_net_state_to(
        const ggml_compute_params * params,
        ggml_tensor * dst,
        float * state_dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    ggml_compute_forward_gated_delta_net_f32(params, dst, state_dst);
}

void ggml_compute_forward_gated_delta_net(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_gated_delta_net_f32(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_gated_delta_net_ref<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}


// ggml_compute_forward_dsv4_hc_comb

static void ggml_dsv4_hc_comb_norm_cols(float * comb, float eps) {
    constexpr int64_t hc = 4;

    for (int64_t idst = 0; idst < hc; ++idst) {
        float sum = eps;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += comb[idst + hc*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            comb[idst + hc*isrc] *= inv_sum;
        }
    }
}

static void ggml_dsv4_hc_comb_norm_rows(float * comb, float eps) {
    constexpr int64_t hc = 4;

    for (int64_t isrc = 0; isrc < hc; ++isrc) {
        float sum = eps;
        for (int64_t idst = 0; idst < hc; ++idst) {
            sum += comb[idst + hc*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int64_t idst = 0; idst < hc; ++idst) {
            comb[idst + hc*isrc] *= inv_sum;
        }
    }
}

static void ggml_compute_forward_dsv4_hc_comb_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc = 4;
    constexpr int64_t comb_offset = 2*hc;
    constexpr int64_t hc_mix_dim = (2 + hc)*hc;

    const int64_t n_tokens = mixes->ne[1];

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == hc);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);
    GGML_ASSERT(n_iter > 0);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t dr  = (n_tokens + nth - 1) / nth;
    const int64_t it0 = dr * ith;
    const int64_t it1 = MIN(it0 + dr, n_tokens);

    const float scale_comb = *(const float *) ((const char *) scale->data + 2*nbs0);

    for (int64_t it = it0; it < it1; ++it) {
        float comb[hc*hc];

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            float max = -INFINITY;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float xv = *(const float *) ((const char *) mixes->data + (comb_offset + idx)*nbm0 + it*nbm1);
                const float bv = *(const float *) ((const char *) base->data  + (comb_offset + idx)*nbb0);
                const float v = xv * scale_comb + bv;
                comb[idx] = v;
                max = MAX(max, v);
            }

            float sum = 0.0f;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                const float v = expf(comb[idx] - max);
                comb[idx] = v;
                sum += v;
            }

            const float inv_sum = 1.0f / sum;
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                comb[idx] = comb[idx] * inv_sum + eps;
            }
        }

        ggml_dsv4_hc_comb_norm_cols(comb, eps);
        for (int32_t i = 1; i < n_iter; ++i) {
            ggml_dsv4_hc_comb_norm_rows(comb, eps);
            ggml_dsv4_hc_comb_norm_cols(comb, eps);
        }

        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            for (int64_t idst = 0; idst < hc; ++idst) {
                const int64_t idx = idst + hc*isrc;
                *(float *) ((char *) dst->data + idst*nbd0 + isrc*nbd1 + it*nbd2) = comb[idx];
            }
        }
    }
}

void ggml_compute_forward_dsv4_hc_comb(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_comb_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// modchip: AVX2 paths of the qwen4exp hyper-connection ops, built only without AVX-512.
// MODCHIP_HC_AVX2=0 falls back to the generic loops.
#if GGML_HC_USE_AVX2
static bool ggml_hc_avx2_is_active() {
    static const bool active = [] {
        const char * e = getenv("MODCHIP_HC_AVX2");
        return !(e && atoi(e) == 0);
    }();
    return active;
}
#endif

// ggml_compute_forward_dsv4_hc_pre

template <typename T>
static void ggml_compute_forward_dsv4_hc_pre_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == n_tokens);
    if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int ith = params->ith;
    const int nth = params->nth;

    if (!gated && hc == 4 && nbx0 == sizeof(float) && nbd0 == sizeof(float)) {
        const bool by_tok = (n_tokens >= nth);
        const int64_t dr  = by_tok ? 0 : (n_embd + nth - 1) / nth;
        const int64_t i00 = by_tok ? 0 : dr * ith;
        const int64_t i01 = by_tok ? n_embd : MIN(i00 + dr, n_embd);
        static const int mc_hc_post_dyn = []() {
            const char * e = getenv("MODCHIP_HC_DYN");
            return (e && atoi(e) != 0) ? 1 : 0;
        }();
        const bool hc_dyn = mc_hc_post_dyn && by_tok && nth > 1 && n_tokens >= nth * 4;
        if (hc_dyn) {
            if (ith == 0) ggml_threadpool_chunk_set(params->threadpool, nth);
            ggml_barrier(params->threadpool);
        } else if (i00 >= i01) {
            return;
        }
        for (int64_t it = by_tok ? ith : 0; it < n_tokens; it = hc_dyn ? ggml_threadpool_chunk_add(params->threadpool, 1) : (it + (by_tok ? nth : 1))) {
            const float w0 = scale * (*(const float *) ((const char *) weights->data + 0*nbw0 + it*nbw1));
            const float w1 = scale * (*(const float *) ((const char *) weights->data + 1*nbw0 + it*nbw1));
            const float w2 = scale * (*(const float *) ((const char *) weights->data + 2*nbw0 + it*nbw1));
            const float w3 = scale * (*(const float *) ((const char *) weights->data + 3*nbw0 + it*nbw1));
            const float * GGML_RESTRICT x0 = (const float *) ((const char *) x->data + 0*nbx1 + it*nbx2);
            const float * GGML_RESTRICT x1 = (const float *) ((const char *) x->data + 1*nbx1 + it*nbx2);
            const float * GGML_RESTRICT x2 = (const float *) ((const char *) x->data + 2*nbx1 + it*nbx2);
            const float * GGML_RESTRICT x3 = (const float *) ((const char *) x->data + 3*nbx1 + it*nbx2);
            float * GGML_RESTRICT d0 = (float *) ((char *) dst->data + it*nbd1);
            int64_t i0 = i00;
#if defined(__AVX512F__)
            const __m512 vw0 = _mm512_set1_ps(w0);
            const __m512 vw1 = _mm512_set1_ps(w1);
            const __m512 vw2 = _mm512_set1_ps(w2);
            const __m512 vw3 = _mm512_set1_ps(w3);
            for (; i0 + 16 <= i01; i0 += 16) {
                __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(x0 + i0), vw0);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + i0), vw1, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + i0), vw2, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + i0), vw3, acc);
                _mm512_storeu_ps(d0 + i0, acc);
            }
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256 vw0 = _mm256_set1_ps(w0);
            const __m256 vw1 = _mm256_set1_ps(w1);
            const __m256 vw2 = _mm256_set1_ps(w2);
            const __m256 vw3 = _mm256_set1_ps(w3);
            for (; i0 + 8 <= i01; i0 += 8) {
                __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(x0 + i0), vw0);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i0), vw1, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + i0), vw2, acc);
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + i0), vw3, acc);
                _mm256_storeu_ps(d0 + i0, acc);
            }
#endif
            for (; i0 < i01; ++i0) {
                d0[i0] = x0[i0]*w0 + x1[i0]*w1 + x2[i0]*w2 + x3[i0]*w3;
            }
        }
        return;
    }

#if GGML_HC_USE_AVX2
    // modchip: gated hc == 4 (qwen4exp) with a vector sigmoid; the generic loop below calls expf per element.
    // MODCHIP_HC_AVX2=0 keeps the generic loop.
    if (gated && hc == 4 && nbx0 == sizeof(float) && nbw0 == sizeof(float) && nbd0 == sizeof(float) && ggml_hc_avx2_is_active()) {
        const bool by_tok = (n_tokens >= nth);
        const int64_t dr  = by_tok ? 0 : (((n_embd + nth - 1) / nth + 7) & ~(int64_t) 7);
        const int64_t i00 = by_tok ? 0 : dr * ith;
        const int64_t i01 = by_tok ? n_embd : MIN(i00 + dr, n_embd);
        static const int mc_hc_dyn = []() {
            const char * e = getenv("MODCHIP_HC_DYN");
            return (e && atoi(e) != 0) ? 1 : 0;
        }();
        const bool hc_dyn = mc_hc_dyn && by_tok && nth > 1 && n_tokens >= nth * 4;
        if (hc_dyn) {
            if (ith == 0) ggml_threadpool_chunk_set(params->threadpool, nth);
            ggml_barrier(params->threadpool);
        } else if (i00 >= i01) {
            return;
        }
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 vs  = _mm256_set1_ps(scale);
        for (int64_t it = by_tok ? ith : 0; it < n_tokens; it = hc_dyn ? ggml_threadpool_chunk_add(params->threadpool, 1) : (it + (by_tok ? nth : 1))) {
            const float * xp[4];
            const float * gp[4];
            for (int ih = 0; ih < 4; ++ih) {
                xp[ih] = (const float *) ((const char *) x->data       + ih*nbx1 + it*nbx2);
                gp[ih] = (const float *) ((const char *) weights->data + ih*nbw1 + it*nbw2);
            }
            float * GGML_RESTRICT d0 = (float *) ((char *) dst->data + it*nbd1);
            int64_t i0 = i00;
            for (; i0 + 8 <= i01; i0 += 8) {
                __m256 acc = _mm256_setzero_ps();
                for (int ih = 0; ih < 4; ++ih) {
                    const __m256 g = _mm256_loadu_ps(gp[ih] + i0);
                    const __m256 w = _mm256_div_ps(one, _mm256_add_ps(one, ggml_v_expf(_mm256_sub_ps(_mm256_setzero_ps(), g))));
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(xp[ih] + i0), w, acc);
                }
                _mm256_storeu_ps(d0 + i0, _mm256_mul_ps(vs, acc));
            }
            for (; i0 < i01; ++i0) {
                float sum = 0.0f;
                for (int ih = 0; ih < 4; ++ih) {
                    sum += xp[ih][i0] * (1.0f / (1.0f + expf(-gp[ih][i0])));
                }
                d0[i0] = scale * sum;
            }
        }
        return;
    }
#endif

    const int64_t nr  = n_embd * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

#if defined(__AVX512F__)
    static const bool use_fast_hc = []() {
        const char * e = std::getenv("MODCHIP_FAST_HC");
        return !(e && e[0] != '\0' && std::atoi(e) == 0);
    }();
    if (use_fast_hc && gated && hc == 4 &&
        nbx0 == sizeof(float) && nbw0 == sizeof(float) && nbd0 == sizeof(float)) {
        auto fast_sigmoid_avx512 = [](__m512 v) -> __m512 {
            const __m512 neg_v = _mm512_sub_ps(_mm512_setzero_ps(), v);
            const __m512 x = _mm512_min_ps(_mm512_max_ps(neg_v, _mm512_set1_ps(-88.0f)), _mm512_set1_ps(88.0f));
            const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
            const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
            const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
            __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m512 r = _mm512_fnmadd_ps(k, ln2_hi, x);
            r = _mm512_fnmadd_ps(k, ln2_lo, r);
            __m512 p = _mm512_set1_ps(1.9875691500e-4f);
            p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
            p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
            p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
            p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
            p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
            p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
            __m512i ki = _mm512_cvtps_epi32(k);
            __m512i pow2i = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
            __m512 ex = _mm512_mul_ps(p, _mm512_castsi512_ps(pow2i));
            return _mm512_div_ps(_mm512_set1_ps(1.0f), _mm512_add_ps(_mm512_set1_ps(1.0f), ex));
        };
        const __m512 vscale = _mm512_set1_ps(scale);
        int64_t ir = ir0;
        while (ir < ir1) {
            const int64_t it = ir / n_embd;
            const int64_t i0_start = ir - it * n_embd;
            const int64_t i0_end = MIN(n_embd, i0_start + (ir1 - ir));
            const float * x0 = (const float *) ((const char *) x->data + 0*nbx1 + it*nbx2);
            const float * x1 = (const float *) ((const char *) x->data + 1*nbx1 + it*nbx2);
            const float * x2 = (const float *) ((const char *) x->data + 2*nbx1 + it*nbx2);
            const float * x3 = (const float *) ((const char *) x->data + 3*nbx1 + it*nbx2);
            const float * w0 = (const float *) ((const char *) weights->data + 0*nbw1 + it*nbw2);
            const float * w1 = (const float *) ((const char *) weights->data + 1*nbw1 + it*nbw2);
            const float * w2 = (const float *) ((const char *) weights->data + 2*nbw1 + it*nbw2);
            const float * w3 = (const float *) ((const char *) weights->data + 3*nbw1 + it*nbw2);
            float * d_row = (float *) ((char *) dst->data + it*nbd1);
            int64_t i0 = i0_start;
            for (; i0 + 16 <= i0_end; i0 += 16) {
                __m512 s = _mm512_mul_ps(_mm512_loadu_ps(x0 + i0), fast_sigmoid_avx512(_mm512_loadu_ps(w0 + i0)));
                s = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + i0), fast_sigmoid_avx512(_mm512_loadu_ps(w1 + i0)), s);
                s = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + i0), fast_sigmoid_avx512(_mm512_loadu_ps(w2 + i0)), s);
                s = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + i0), fast_sigmoid_avx512(_mm512_loadu_ps(w3 + i0)), s);
                _mm512_storeu_ps(d_row + i0, _mm512_mul_ps(vscale, s));
            }
            for (; i0 < i0_end; ++i0) {
                float s = x0[i0] / (1.0f + expf(-w0[i0]))
                        + x1[i0] / (1.0f + expf(-w1[i0]))
                        + x2[i0] / (1.0f + expf(-w2[i0]))
                        + x3[i0] / (1.0f + expf(-w3[i0]));
                d_row[i0] = scale * s;
            }
            ir += (i0_end - i0_start);
        }
        return;
    }
#endif

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0 = ir % n_embd;
        const int64_t it = ir / n_embd;

        float sum = 0.0f;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float xv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) x->data + i0*nbx0 + ih*nbx1 + it*nbx2));
            float wv;
            if (gated) {
                const float gv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) weights->data + i0*nbw0 + ih*nbw1 + it*nbw2));
                wv = 1.0f / (1.0f + expf(-gv));
            } else {
                wv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) weights->data + ih*nbw0 + it*nbw1));
            }
            sum += xv * wv;
        }

        *(T *) ((char *) dst->data + i0*nbd0 + it*nbd1) = type_conversion_table<T>::from_f32(scale * sum);
    }
}

void ggml_compute_forward_dsv4_hc_pre(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_pre_t<float>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_dsv4_hc_pre_t<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_dsv4_hc_post

template <typename T>
static void ggml_compute_forward_dsv4_hc_post_t(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    GGML_ASSERT(dst->ne[0] == n_embd);
    GGML_ASSERT(dst->ne[1] == hc);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(residual->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[2] == n_tokens);
    GGML_ASSERT(post->ne[0] == hc);
    GGML_ASSERT(post->ne[1] == n_tokens);

    // comb == NULL: identity mixing, each stream keeps its own residual
    size_t nbc0 = 0;
    size_t nbc1 = 0;
    size_t nbc2 = 0;
    if (comb) {
        GGML_ASSERT(comb->type == dst->type);
        GGML_ASSERT(comb->ne[0] == hc);
        GGML_ASSERT(comb->ne[1] == hc);
        GGML_ASSERT(comb->ne[2] == n_tokens);
        nbc0 = comb->nb[0];
        nbc1 = comb->nb[1];
        nbc2 = comb->nb[2];
    }

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const int ith = params->ith;
    const int nth = params->nth;

    static const bool use_fast_hc_post = []() {
        const char * e = std::getenv("MODCHIP_FAST_HC");
        return !(e && e[0] != '\0' && std::atoi(e) == 0);
    }();

    if (use_fast_hc_post && hc == 4 && nbx0 == sizeof(float) && nbr0 == sizeof(float) && nbd0 == sizeof(float)) {
        const bool by_tok = (n_tokens >= nth);
        const int64_t dr  = by_tok ? 0 : (n_embd + nth - 1) / nth;
        const int64_t i00 = by_tok ? 0 : dr * ith;
        const int64_t i01 = by_tok ? n_embd : MIN(i00 + dr, n_embd);
        static const int mc_hc_post_dyn = []() {
            const char * e = getenv("MODCHIP_HC_DYN");
            return (e && atoi(e) != 0) ? 1 : 0;
        }();
        const bool hc_dyn = mc_hc_post_dyn && by_tok && nth > 1 && n_tokens >= nth * 4;
        if (hc_dyn) {
            if (ith == 0) ggml_threadpool_chunk_set(params->threadpool, nth);
            ggml_barrier(params->threadpool);
        } else if (i00 >= i01) {
            return;
        }
        for (int64_t it = by_tok ? ith : 0; it < n_tokens; it = hc_dyn ? ggml_threadpool_chunk_add(params->threadpool, 1) : (it + (by_tok ? nth : 1))) {
            const float p0 = *(const float *) ((const char *) post->data + 0*nbp0 + it*nbp1);
            const float p1 = *(const float *) ((const char *) post->data + 1*nbp0 + it*nbp1);
            const float p2 = *(const float *) ((const char *) post->data + 2*nbp0 + it*nbp1);
            const float p3 = *(const float *) ((const char *) post->data + 3*nbp0 + it*nbp1);

            const float * GGML_RESTRICT xt = (const float *) ((const char *) x->data        + it*nbx1);
            const float * GGML_RESTRICT r0 = (const float *) ((const char *) residual->data + 0*nbr1 + it*nbr2);
            const float * GGML_RESTRICT r1 = (const float *) ((const char *) residual->data + 1*nbr1 + it*nbr2);
            const float * GGML_RESTRICT r2 = (const float *) ((const char *) residual->data + 2*nbr1 + it*nbr2);
            const float * GGML_RESTRICT r3 = (const float *) ((const char *) residual->data + 3*nbr1 + it*nbr2);

            float * GGML_RESTRICT d0 = (float *) ((char *) dst->data + 0*nbd1 + it*nbd2);
            float * GGML_RESTRICT d1 = (float *) ((char *) dst->data + 1*nbd1 + it*nbd2);
            float * GGML_RESTRICT d2 = (float *) ((char *) dst->data + 2*nbd1 + it*nbd2);
            float * GGML_RESTRICT d3 = (float *) ((char *) dst->data + 3*nbd1 + it*nbd2);

            if (comb) {
                const float c00 = *(const float *) ((const char *) comb->data + 0*nbc0 + 0*nbc1 + it*nbc2);
                const float c01 = *(const float *) ((const char *) comb->data + 0*nbc0 + 1*nbc1 + it*nbc2);
                const float c02 = *(const float *) ((const char *) comb->data + 0*nbc0 + 2*nbc1 + it*nbc2);
                const float c03 = *(const float *) ((const char *) comb->data + 0*nbc0 + 3*nbc1 + it*nbc2);

                const float c10 = *(const float *) ((const char *) comb->data + 1*nbc0 + 0*nbc1 + it*nbc2);
                const float c11 = *(const float *) ((const char *) comb->data + 1*nbc0 + 1*nbc1 + it*nbc2);
                const float c12 = *(const float *) ((const char *) comb->data + 1*nbc0 + 2*nbc1 + it*nbc2);
                const float c13 = *(const float *) ((const char *) comb->data + 1*nbc0 + 3*nbc1 + it*nbc2);

                const float c20 = *(const float *) ((const char *) comb->data + 2*nbc0 + 0*nbc1 + it*nbc2);
                const float c21 = *(const float *) ((const char *) comb->data + 2*nbc0 + 1*nbc1 + it*nbc2);
                const float c22 = *(const float *) ((const char *) comb->data + 2*nbc0 + 2*nbc1 + it*nbc2);
                const float c23 = *(const float *) ((const char *) comb->data + 2*nbc0 + 3*nbc1 + it*nbc2);

                const float c30 = *(const float *) ((const char *) comb->data + 3*nbc0 + 0*nbc1 + it*nbc2);
                const float c31 = *(const float *) ((const char *) comb->data + 3*nbc0 + 1*nbc1 + it*nbc2);
                const float c32 = *(const float *) ((const char *) comb->data + 3*nbc0 + 2*nbc1 + it*nbc2);
                const float c33 = *(const float *) ((const char *) comb->data + 3*nbc0 + 3*nbc1 + it*nbc2);

                int64_t i0 = i00;
#if defined(__AVX512F__)
                const __m512 vp0 = _mm512_set1_ps(p0), vp1 = _mm512_set1_ps(p1), vp2 = _mm512_set1_ps(p2), vp3 = _mm512_set1_ps(p3);
                const __m512 vc00 = _mm512_set1_ps(c00), vc01 = _mm512_set1_ps(c01), vc02 = _mm512_set1_ps(c02), vc03 = _mm512_set1_ps(c03);
                const __m512 vc10 = _mm512_set1_ps(c10), vc11 = _mm512_set1_ps(c11), vc12 = _mm512_set1_ps(c12), vc13 = _mm512_set1_ps(c13);
                const __m512 vc20 = _mm512_set1_ps(c20), vc21 = _mm512_set1_ps(c21), vc22 = _mm512_set1_ps(c22), vc23 = _mm512_set1_ps(c23);
                const __m512 vc30 = _mm512_set1_ps(c30), vc31 = _mm512_set1_ps(c31), vc32 = _mm512_set1_ps(c32), vc33 = _mm512_set1_ps(c33);
                for (; i0 + 16 <= i01; i0 += 16) {
                    const __m512 vxv = _mm512_loadu_ps(xt + i0);
                    const __m512 vr0 = _mm512_loadu_ps(r0 + i0);
                    const __m512 vr1 = _mm512_loadu_ps(r1 + i0);
                    const __m512 vr2 = _mm512_loadu_ps(r2 + i0);
                    const __m512 vr3 = _mm512_loadu_ps(r3 + i0);
                    __m512 o0 = _mm512_mul_ps(vxv, vp0);
                    __m512 o1 = _mm512_mul_ps(vxv, vp1);
                    __m512 o2 = _mm512_mul_ps(vxv, vp2);
                    __m512 o3 = _mm512_mul_ps(vxv, vp3);
                    o0 = _mm512_fmadd_ps(vr0, vc00, o0); o0 = _mm512_fmadd_ps(vr1, vc01, o0); o0 = _mm512_fmadd_ps(vr2, vc02, o0); o0 = _mm512_fmadd_ps(vr3, vc03, o0);
                    o1 = _mm512_fmadd_ps(vr0, vc10, o1); o1 = _mm512_fmadd_ps(vr1, vc11, o1); o1 = _mm512_fmadd_ps(vr2, vc12, o1); o1 = _mm512_fmadd_ps(vr3, vc13, o1);
                    o2 = _mm512_fmadd_ps(vr0, vc20, o2); o2 = _mm512_fmadd_ps(vr1, vc21, o2); o2 = _mm512_fmadd_ps(vr2, vc22, o2); o2 = _mm512_fmadd_ps(vr3, vc23, o2);
                    o3 = _mm512_fmadd_ps(vr0, vc30, o3); o3 = _mm512_fmadd_ps(vr1, vc31, o3); o3 = _mm512_fmadd_ps(vr2, vc32, o3); o3 = _mm512_fmadd_ps(vr3, vc33, o3);
                    _mm512_storeu_ps(d0 + i0, o0);
                    _mm512_storeu_ps(d1 + i0, o1);
                    _mm512_storeu_ps(d2 + i0, o2);
                    _mm512_storeu_ps(d3 + i0, o3);
                }
#elif defined(__AVX2__) && defined(__FMA__)
                const __m256 vp0 = _mm256_set1_ps(p0), vp1 = _mm256_set1_ps(p1), vp2 = _mm256_set1_ps(p2), vp3 = _mm256_set1_ps(p3);
                for (; i0 + 8 <= i01; i0 += 8) {
                    const __m256 vxv = _mm256_loadu_ps(xt + i0);
                    const __m256 vr0 = _mm256_loadu_ps(r0 + i0);
                    const __m256 vr1 = _mm256_loadu_ps(r1 + i0);
                    const __m256 vr2 = _mm256_loadu_ps(r2 + i0);
                    const __m256 vr3 = _mm256_loadu_ps(r3 + i0);
                    __m256 o0 = _mm256_mul_ps(vxv, vp0);
                    __m256 o1 = _mm256_mul_ps(vxv, vp1);
                    __m256 o2 = _mm256_mul_ps(vxv, vp2);
                    __m256 o3 = _mm256_mul_ps(vxv, vp3);
                    o0 = _mm256_fmadd_ps(vr0, _mm256_set1_ps(c00), o0); o0 = _mm256_fmadd_ps(vr1, _mm256_set1_ps(c01), o0); o0 = _mm256_fmadd_ps(vr2, _mm256_set1_ps(c02), o0); o0 = _mm256_fmadd_ps(vr3, _mm256_set1_ps(c03), o0);
                    o1 = _mm256_fmadd_ps(vr0, _mm256_set1_ps(c10), o1); o1 = _mm256_fmadd_ps(vr1, _mm256_set1_ps(c11), o1); o1 = _mm256_fmadd_ps(vr2, _mm256_set1_ps(c12), o1); o1 = _mm256_fmadd_ps(vr3, _mm256_set1_ps(c13), o1);
                    o2 = _mm256_fmadd_ps(vr0, _mm256_set1_ps(c20), o2); o2 = _mm256_fmadd_ps(vr1, _mm256_set1_ps(c21), o2); o2 = _mm256_fmadd_ps(vr2, _mm256_set1_ps(c22), o2); o2 = _mm256_fmadd_ps(vr3, _mm256_set1_ps(c23), o2);
                    o3 = _mm256_fmadd_ps(vr0, _mm256_set1_ps(c30), o3); o3 = _mm256_fmadd_ps(vr1, _mm256_set1_ps(c31), o3); o3 = _mm256_fmadd_ps(vr2, _mm256_set1_ps(c32), o3); o3 = _mm256_fmadd_ps(vr3, _mm256_set1_ps(c33), o3);
                    _mm256_storeu_ps(d0 + i0, o0);
                    _mm256_storeu_ps(d1 + i0, o1);
                    _mm256_storeu_ps(d2 + i0, o2);
                    _mm256_storeu_ps(d3 + i0, o3);
                }
#endif
                for (; i0 < i01; ++i0) {
                    const float xv  = xt[i0];
                    const float rv0 = r0[i0];
                    const float rv1 = r1[i0];
                    const float rv2 = r2[i0];
                    const float rv3 = r3[i0];
                    d0[i0] = xv * p0 + rv0 * c00 + rv1 * c01 + rv2 * c02 + rv3 * c03;
                    d1[i0] = xv * p1 + rv0 * c10 + rv1 * c11 + rv2 * c12 + rv3 * c13;
                    d2[i0] = xv * p2 + rv0 * c20 + rv1 * c21 + rv2 * c22 + rv3 * c23;
                    d3[i0] = xv * p3 + rv0 * c30 + rv1 * c31 + rv2 * c32 + rv3 * c33;
                }
            } else {
                int64_t i0 = i00;
#if defined(__AVX512F__)
                const __m512 vp0 = _mm512_set1_ps(p0), vp1 = _mm512_set1_ps(p1), vp2 = _mm512_set1_ps(p2), vp3 = _mm512_set1_ps(p3);
                for (; i0 + 16 <= i01; i0 += 16) {
                    const __m512 vxv = _mm512_loadu_ps(xt + i0);
                    _mm512_storeu_ps(d0 + i0, _mm512_fmadd_ps(vxv, vp0, _mm512_loadu_ps(r0 + i0)));
                    _mm512_storeu_ps(d1 + i0, _mm512_fmadd_ps(vxv, vp1, _mm512_loadu_ps(r1 + i0)));
                    _mm512_storeu_ps(d2 + i0, _mm512_fmadd_ps(vxv, vp2, _mm512_loadu_ps(r2 + i0)));
                    _mm512_storeu_ps(d3 + i0, _mm512_fmadd_ps(vxv, vp3, _mm512_loadu_ps(r3 + i0)));
                }
#elif defined(__AVX2__) && defined(__FMA__)
                const __m256 vp0 = _mm256_set1_ps(p0), vp1 = _mm256_set1_ps(p1), vp2 = _mm256_set1_ps(p2), vp3 = _mm256_set1_ps(p3);
                for (; i0 + 8 <= i01; i0 += 8) {
                    const __m256 vxv = _mm256_loadu_ps(xt + i0);
                    _mm256_storeu_ps(d0 + i0, _mm256_fmadd_ps(vxv, vp0, _mm256_loadu_ps(r0 + i0)));
                    _mm256_storeu_ps(d1 + i0, _mm256_fmadd_ps(vxv, vp1, _mm256_loadu_ps(r1 + i0)));
                    _mm256_storeu_ps(d2 + i0, _mm256_fmadd_ps(vxv, vp2, _mm256_loadu_ps(r2 + i0)));
                    _mm256_storeu_ps(d3 + i0, _mm256_fmadd_ps(vxv, vp3, _mm256_loadu_ps(r3 + i0)));
                }
#endif
                for (; i0 < i01; ++i0) {
                    const float xv = xt[i0];
                    d0[i0] = xv * p0 + r0[i0];
                    d1[i0] = xv * p1 + r1[i0];
                    d2[i0] = xv * p2 + r2[i0];
                    d3[i0] = xv * p3 + r3[i0];
                }
            }
        }
        return;
    }

    const int64_t nr  = n_embd * hc * n_tokens;
    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

#if defined(__AVX512F__)
    if (use_fast_hc_post && comb == nullptr &&
        nbx0 == sizeof(float) && nbr0 == sizeof(float) && nbd0 == sizeof(float)) {
        int64_t ir = ir0;
        while (ir < ir1) {
            const int64_t it = ir / (n_embd * hc);
            const int64_t rem = ir - it * (n_embd * hc);
            const int64_t idst = rem / n_embd;
            const int64_t i0_start = rem - idst * n_embd;
            const int64_t i0_end = MIN(n_embd, i0_start + (ir1 - ir));
            const float pv = *(const float *) ((const char *) post->data + idst*nbp0 + it*nbp1);
            const float * x_row = (const float *) ((const char *) x->data + it*nbx1);
            const float * r_row = (const float *) ((const char *) residual->data + idst*nbr1 + it*nbr2);
            float * d_row = (float *) ((char *) dst->data + idst*nbd1 + it*nbd2);
            int64_t i0 = i0_start;
            const __m512 vpv = _mm512_set1_ps(pv);
            for (; i0 + 16 <= i0_end; i0 += 16) {
                __m512 vx = _mm512_loadu_ps(x_row + i0);
                __m512 vr = _mm512_loadu_ps(r_row + i0);
                _mm512_storeu_ps(d_row + i0, _mm512_fmadd_ps(vx, vpv, vr));
            }
            for (; i0 < i0_end; ++i0) {
                d_row[i0] = r_row[i0] + x_row[i0] * pv;
            }
            ir += (i0_end - i0_start);
        }
        return;
    }
#endif

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i0     = ir % n_embd;
        const int64_t idst   = (ir / n_embd) % hc;
        const int64_t it     = ir / (n_embd * hc);

        const float xv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) x->data    + i0*nbx0 + it*nbx1));
        const float pv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) post->data + idst*nbp0 + it*nbp1));

        float sum = xv * pv;
        if (comb) {
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const float rv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) residual->data + i0*nbr0 + isrc*nbr1 + it*nbr2));
                const float cv = type_conversion_table<T>::to_f32(*(const T *) ((const char *) comb->data     + idst*nbc0 + isrc*nbc1 + it*nbc2));
                sum += rv * cv;
            }
        } else {
            sum += type_conversion_table<T>::to_f32(*(const T *) ((const char *) residual->data + i0*nbr0 + idst*nbr1 + it*nbr2));
        }

        *(T *) ((char *) dst->data + i0*nbd0 + idst*nbd1 + it*nbd2) = type_conversion_table<T>::from_f32(sum);
    }
}

#if defined(GGML_CPU_MOE_SUM_FUSION)
// modchip: y + x * g[row], a MUL by a [1, T] gate then an ADD (qwen4exp: the gated shared expert added to the MoE
// output), in one vector pass. The product is rounded before the add (no FMA), so the result is bit-identical.
bool ggml_mul_scalar_add_fusable(const ggml_tensor * mul, const ggml_tensor * add) {
    const ggml_tensor * x = mul->src[0];
    const ggml_tensor * g = mul->src[1];
    const ggml_tensor * y = add->src[0] == mul ? add->src[1] : add->src[0];
    if (x == NULL || g == NULL || y == NULL) {
        return false;
    }
    for (const ggml_tensor * t : { x, g, y, mul, add }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return false;
        }
    }
    if (g->ne[0] != 1 || g->ne[1] != x->ne[1] || g->ne[2] != x->ne[2] || g->ne[3] != x->ne[3] ||
            !ggml_are_same_shape(x, mul) || !ggml_are_same_shape(mul, add) || !ggml_are_same_shape(y, add)) {
        return false;
    }
    // other threads still read x and y: the output may only alias them exactly
    auto overlap = [](const ggml_tensor * p, const ggml_tensor * q) {
        const uintptr_t p0 = (uintptr_t) p->data, q0 = (uintptr_t) q->data;
        return p0 < q0 + ggml_nbytes(q) && q0 < p0 + ggml_nbytes(p);
    };
    auto alias = [](const ggml_tensor * p, const ggml_tensor * q) {
        return p->data == q->data && p->nb[1] == q->nb[1] && p->nb[2] == q->nb[2] && p->nb[3] == q->nb[3];
    };
    if ((overlap(add, x) && !alias(add, x)) || (overlap(add, y) && !alias(add, y)) || overlap(add, g)) {
        return false;
    }
    return true;
}

void ggml_compute_forward_mul_scalar_add_fused(
        const ggml_compute_params * params,
        const ggml_tensor * mul,
        ggml_tensor * add) {
    const ggml_tensor * x = mul->src[0];
    const ggml_tensor * g = mul->src[1];
    const ggml_tensor * y = add->src[0] == mul ? add->src[1] : add->src[0];
    const int64_t ne0  = x->ne[0];
    const int64_t ne1  = x->ne[1];
    const int64_t ne2  = x->ne[2];
    const int64_t n_rows = ne1 * ne2 * x->ne[3];

    // work items: (row, chunk of columns), so that a few rows still spread over the threads
    constexpr int64_t CH = 512;
    const int64_t n_ch    = (ne0 + CH - 1)/CH;
    const int64_t n_items = n_rows*n_ch;
    const int64_t i0 = (n_items*params->ith)/params->nth;
    const int64_t i1 = (n_items*(params->ith + 1))/params->nth;

    for (int64_t it = i0; it < i1; ++it) {
        const int64_t ir = it / n_ch;
        const int64_t c0 = (it % n_ch)*CH;
        const int64_t c1 = MIN(ne0, c0 + CH);
        const int64_t i01 = ir % ne1;
        const int64_t i02 = (ir / ne1) % ne2;
        const int64_t i03 = ir / (ne1 * ne2);

        const float * xr = (const float *) ((const char *) x->data + i01*x->nb[1] + i02*x->nb[2] + i03*x->nb[3]);
        const float * yr = (const float *) ((const char *) y->data + i01*y->nb[1] + i02*y->nb[2] + i03*y->nb[3]);
        float * dr = (float *) ((char *) add->data + i01*add->nb[1] + i02*add->nb[2] + i03*add->nb[3]);
        const float gs = *(const float *) ((const char *) g->data + i01*g->nb[1] + i02*g->nb[2] + i03*g->nb[3]);

        int64_t i = c0;
        const __m256 vg = _mm256_set1_ps(gs);
        for (; i + 8 <= c1; i += 8) {
            __m256 p = _mm256_mul_ps(_mm256_loadu_ps(xr + i), vg);
            __asm__("" : "+x"(p));
            _mm256_storeu_ps(dr + i, _mm256_add_ps(_mm256_loadu_ps(yr + i), p));
        }
        for (; i < c1; ++i) {
            float p = xr[i]*gs;
            __asm__("" : "+x"(p));
            dr[i] = yr[i] + p;
        }
    }
}
#endif

#if defined(GGML_CPU_MOE_SUM_FUSION)
// modchip: DSV4_HC_POST followed by RMS_NORM + MUL of its output (qwen4exp: the residual streams after a block and the
// norm of the next hc mix; matched in ggml_cpu_try_fuse_ops). The norm reread the 16 MB of streams from L3/DRAM; here
// each thread takes its tokens as HC_POST splits them (one token per step when n_tokens >= nth) and, right after the 4
// stream rows of a token are written, runs the RMS_NORM + MUL rows of that token while they are in L1. Both steps call
// the original kernels on one-token views at the same addresses (HC_POST with one token takes the same per token
// path; the norm is per row), so the results are bit-identical.
bool ggml_dsv4_hc_post_rms_norm_mul_fusable(const ggml_tensor * hp, const ggml_tensor * rms, const ggml_tensor * mul, int nth) {
    const ggml_tensor * x        = hp->src[0];
    const ggml_tensor * residual = hp->src[1];
    const ggml_tensor * post     = hp->src[2];
    const ggml_tensor * comb     = hp->src[3];
    const ggml_tensor * w        = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    if (hp->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
            rms->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || w == NULL || w->type != GGML_TYPE_F32 ||
            (comb && comb->type != GGML_TYPE_F32)) {
        return false;
    }
    const int64_t n_tokens = x->ne[1];
    if (residual->ne[1] != 4 || hp->ne[3] != 1 || hp->ne[2] != n_tokens || n_tokens < nth || x->nb[0] != sizeof(float) ||
            residual->nb[0] != sizeof(float) || hp->nb[0] != sizeof(float)) {
        return false;
    }
    if (!ggml_are_same_shape(hp, rms) || !ggml_are_same_shape(rms, mul) || rms->src[0] != hp || w->ne[0] != hp->ne[0] ||
            w->nb[0] != sizeof(float) || w->ne[2] != 1 || w->ne[3] != 1 || mul->nb[0] != sizeof(float)) {
        return false;
    }
    // the MUL rows of a token are written while other threads still read the HC_POST inputs of their tokens: the MUL
    // output may only coincide with the residual exactly (same addresses and strides: token t only overwrites token t,
    // already consumed by the same thread)
    auto overlap = [](const ggml_tensor * p, const ggml_tensor * q) {
        const uintptr_t p0 = (uintptr_t) p->data, q0 = (uintptr_t) q->data;
        return p0 < q0 + ggml_nbytes(q) && q0 < p0 + ggml_nbytes(p);
    };
    const bool res_alias = mul->data == residual->data && mul->nb[1] == residual->nb[1] && mul->nb[2] == residual->nb[2];
    if ((overlap(mul, residual) && !res_alias) || overlap(mul, x) || overlap(mul, post) || (comb && overlap(mul, comb)) ||
            overlap(mul, hp) || overlap(mul, w)) {
        return false;
    }
    return true;
}

void ggml_compute_forward_dsv4_hc_post_rms_norm_mul_fused(
        const ggml_compute_params * params,
        const ggml_tensor * hp,
        const ggml_tensor * rms,
        ggml_tensor * mul) {
    const ggml_tensor * x        = hp->src[0];
    const ggml_tensor * residual = hp->src[1];
    const ggml_tensor * post     = hp->src[2];
    const ggml_tensor * comb     = hp->src[3];
    const int64_t n_tokens = x->ne[1];

    ggml_compute_params p1 = *params;
    p1.ith = 0;
    p1.nth = 1;

    for (int64_t it = params->ith; it < n_tokens; it += params->nth) {
        ggml_tensor x_t = *x;
        x_t.ne[1] = 1;
        x_t.data  = (char *) x->data + it*x->nb[1];
        ggml_tensor r_t = *residual;
        r_t.ne[2] = 1;
        r_t.data  = (char *) residual->data + it*residual->nb[2];
        ggml_tensor p_t = *post;
        p_t.ne[1] = 1;
        p_t.data  = (char *) post->data + it*post->nb[1];
        ggml_tensor c_t;
        if (comb) {
            c_t = *comb;
            c_t.ne[2] = 1;
            c_t.data  = (char *) comb->data + it*comb->nb[2];
        }
        ggml_tensor h_t = *hp;
        h_t.ne[2]  = 1;
        h_t.data   = (char *) hp->data + it*hp->nb[2];
        h_t.src[0] = &x_t;
        h_t.src[1] = &r_t;
        h_t.src[2] = &p_t;
        h_t.src[3] = comb ? &c_t : NULL;
        ggml_compute_forward_dsv4_hc_post_t<float>(&p1, &h_t);

        ggml_tensor n_t = *rms;
        n_t.ne[2]  = 1;
        n_t.data   = (char *) rms->data + it*rms->nb[2];
        n_t.src[0] = &h_t;
        ggml_tensor m_t = *mul;
        m_t.ne[2] = 1;
        m_t.data  = (char *) mul->data + it*mul->nb[2];
        if (mul->src[0] == rms) {
            m_t.src[0] = &n_t;
        } else {
            m_t.src[1] = &n_t;
        }
        ggml_compute_forward_rms_norm_f32<GGML_RMS_NORM_FUSE_OP_MUL>(&p1, &n_t, &m_t);
    }
}
#endif

void ggml_compute_forward_dsv4_hc_post(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_dsv4_hc_post_t<float>(params, dst);
            } break;
        case GGML_TYPE_BF16:
            {
                ggml_compute_forward_dsv4_hc_post_t<ggml_bf16_t>(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_top_k_mask

void ggml_compute_forward_top_k_mask(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    GGML_ASSERT(dst->type == mask->type);
    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    const int64_t n_kv    = mask->ne[0];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t n_rows  = ggml_nrows(dst);
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    const size_t ts = ggml_type_size(dst->type);

    const int ith = params->ith;
    const int nth = params->nth;

    for (int64_t ir = ith; ir < n_rows; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1*ne2);

        const char * mask_row = (const char *) mask->data
            + (i1 % mask->ne[1])*mask->nb[1] + (i2 % mask->ne[2])*mask->nb[2] + (i3 % mask->ne[3])*mask->nb[3];
        char * dst_row = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];

        if (dst->type == GGML_TYPE_F16) {
            const ggml_fp16_t ninf = GGML_CPU_FP32_TO_FP16(-INFINITY);
            for (int64_t c = 0; c < n_kv; ++c) {
                ((ggml_fp16_t *) dst_row)[c] = ninf;
            }
        } else {
            for (int64_t c = 0; c < n_kv; ++c) {
                ((float *) dst_row)[c] = -INFINITY;
            }
        }

        auto keep = [&](int32_t c) {
            if (c >= 0 && c < n_kv) {
                memcpy(dst_row + c*ts, mask_row + c*ts, ts);
            }
        };

        const char * top_k_row = (const char *) top_k->data + i1*top_k->nb[1] + i2*top_k->nb[2] + i3*top_k->nb[3];

        for (int64_t j = 0; j < n_top; ++j) {
            const int32_t p = *(const int32_t *) (top_k_row + j*top_k->nb[0]);
            if (p < 0 || p >= n_pick) {
                continue;
            }
            if (score) {
                const float s = *(const float *) ((const char *) score->data
                    + p*score->nb[0] + i1*score->nb[1] + i2*score->nb[2] + i3*score->nb[3]);
                if (!(s > -INFINITY)) {
                    continue;
                }
            }
            if (!blocks) {
                keep(p);
                continue;
            }
            for (int64_t k = 0; k < n_blk; ++k) {
                keep(*(const int32_t *) ((const char *) blocks->data + k*blocks->nb[0] + p*blocks->nb[1]));
            }
        }

        if (extra) {
            const char * extra_row = (const char *) extra->data + i1*extra->nb[1] + i2*extra->nb[2] + i3*extra->nb[3];
            for (int64_t j = 0; j < n_extra; ++j) {
                keep(*(const int32_t *) (extra_row + j*extra->nb[0]));
            }
        }
    }
}

#if defined(GGML_CPU_MOE_SUM_FUSION)
// modchip: TOP_K whose only user is a TOP_K_MASK over the same scores (qwen4exp indexer). The mask depends only on the
// set of ids TOP_K returns, not on their order, and skips the ids whose score is -inf or NaN. Each row selects: every
// id when k >= n (TOP_K returns them all); else, with t the k-th largest score, the ids with score >= t when there are
// exactly k of them, or every id above -inf when t is -inf; otherwise (a tie at t, or a NaN) the ids of the original
// TOP_K code. The mask is bit-identical, without the sort of the whole row that TOP_K does when k >= n.
bool ggml_top_k_mask_fusable(const ggml_tensor * tk, const ggml_tensor * tkm) {
    const ggml_tensor * score = tk->src[0];
    const ggml_tensor * mask  = tkm->src[0];
    if (score == NULL || mask == NULL || tkm->src[1] != tk || tkm->src[2] != score) {
        return false;
    }
    if (score->type != GGML_TYPE_F32 || tk->type != GGML_TYPE_I32 || tk->ne[0] < 1 ||
            (tkm->type != GGML_TYPE_F16 && tkm->type != GGML_TYPE_F32) || mask->type != tkm->type ||
            !ggml_is_contiguous(score) || !ggml_is_contiguous(tk)) {
        return false;
    }
    if (tk->ne[1] != tkm->ne[1] || tk->ne[2] != tkm->ne[2] || tk->ne[3] != tkm->ne[3]) {
        return false;
    }
    auto overlap = [](const ggml_tensor * p, const ggml_tensor * q) {
        if (q == NULL) {
            return false;
        }
        const uintptr_t p0 = (uintptr_t) p->data, q0 = (uintptr_t) q->data;
        return p0 < q0 + ggml_nbytes(q) && q0 < p0 + ggml_nbytes(p);
    };
    return !overlap(tkm, score) && !overlap(tkm, mask) && !overlap(tkm, tkm->src[3]) && !overlap(tkm, tkm->src[4]);
}

#if GGML_HC_USE_AVX2
// modchip: MODCHIP_TOPK_SEL=0 finds the threshold of the fused top-k mask with std::nth_element over the whole row;
// unset or 1: through a sample on hosts without AVX-512; 2: on every AVX2 host. The k-th largest value of a row is
// unique, so the threshold, the mode and the mask are the same.
static bool mc_top_k_sel_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_TOPK_SEL");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
#if defined(__AVX512F__)
        return v == 2;
#else
        return v >= 1;
#endif
    }();
    return en;
}

// the k-th largest value of x (4k <= n) in *t: b is the (k/4)-th largest of every 8th value, so about 2k values are
// >= b; when at least k are, the k largest of x are among them and the k-th largest of those is the k-th largest of
// x. Returns 1 with *t set, 0 when the caller must use the whole row (fewer than k values >= b, or b == -inf), -1 when
// x holds a NaN. buf holds n floats.
static int mc_top_k_threshold(const float * x, int64_t n, int k, float * buf, float * t) {
    const int64_t ns = n/8;
    const int64_t r  = MAX(1, k/4);
    bool nan = false;
    for (int64_t i = 0; i < ns; ++i) {
        const float v = x[8*i];
        nan |= v != v;
        buf[i] = v;
    }
    if (nan) {
        return -1;
    }
    std::nth_element(buf, buf + (r - 1), buf + ns, [](float u, float v) { return u > v; });
    const float b = buf[r - 1];
    if (b == -INFINITY) {
        return 0;
    }
    const __m256 bv = _mm256_set1_ps(b);
    __m256 unord = _mm256_setzero_ps();
    int64_t c = 0;
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) {
        const __m256 v = _mm256_loadu_ps(x + j);
        unord = _mm256_or_ps(unord, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        int m = _mm256_movemask_ps(_mm256_cmp_ps(v, bv, _CMP_GE_OQ));
        while (m) {
            buf[c++] = x[j + __builtin_ctz(m)];
            m &= m - 1;
        }
    }
    for (; j < n; ++j) {
        nan |= x[j] != x[j];
        if (x[j] >= b) {
            buf[c++] = x[j];
        }
    }
    if (nan || _mm256_movemask_ps(unord) != 0) {
        return -1;
    }
    if (c < k) {
        return 0;
    }
    std::nth_element(buf, buf + (k - 1), buf + c, [](float u, float v) { return u > v; });
    *t = buf[k - 1];
    return 1;
}

// how many values of x are >= t (no NaN in x)
static int64_t mc_count_ge(const float * x, int64_t n, float t) {
    const __m256 tv = _mm256_set1_ps(t);
    int64_t ge = 0;
    int64_t j = 0;
    for (; j + 8 <= n; j += 8) {
        ge += __builtin_popcount(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + j), tv, _CMP_GE_OQ)));
    }
    for (; j < n; ++j) {
        ge += x[j] >= t;
    }
    return ge;
}
#endif

void ggml_compute_forward_top_k_mask_fused(
        const ggml_compute_params * params,
        const ggml_tensor * tk,
        ggml_tensor * dst) {
    const ggml_tensor * score  = tk->src[0];
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n       = score->ne[0];
    const int     k       = (int) tk->ne[0];
    const int64_t n_kv    = mask->ne[0];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t n_rows  = ggml_nrows(dst);
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : n;
    const int64_t n_scan  = MIN(n, n_pick);
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    const bool    f16     = dst->type == GGML_TYPE_F16;

    const int ith = params->ith;
    const int nth = params->nth;

    // the work buffer of the TOP_K node: n int32 per thread, used as floats for the threshold or as ids
    int32_t * tmp = (int32_t *) params->wdata + (n + CACHE_LINE_SIZE_F32) * ith;
#if GGML_HC_USE_AVX2
    const bool use_fast = k < 32 && n >= 4096 && ggml_top_k_fast_is_active();
    const bool use_sel  = k >= 32 && n >= 4096 && 4*(int64_t) k <= n && mc_top_k_sel_enabled();
#endif

    for (int64_t ir = ith; ir < n_rows; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1*ne2);

        const float * x = (const float *) ((const char *) score->data + ir*score->nb[1]);
        const char * mask_row = (const char *) mask->data
            + (i1 % mask->ne[1])*mask->nb[1] + (i2 % mask->ne[2])*mask->nb[2] + (i3 % mask->ne[3])*mask->nb[3];
        char * dst_row = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];

        if (f16) {
            const ggml_fp16_t ninf = GGML_CPU_FP32_TO_FP16(-INFINITY);
            for (int64_t c = 0; c < n_kv; ++c) {
                ((ggml_fp16_t *) dst_row)[c] = ninf;
            }
        } else {
            for (int64_t c = 0; c < n_kv; ++c) {
                ((float *) dst_row)[c] = -INFINITY;
            }
        }

        auto keep = [&](int32_t c) {
            if (c >= 0 && c < n_kv) {
                if (f16) {
                    ((ggml_fp16_t *) dst_row)[c] = ((const ggml_fp16_t *) mask_row)[c];
                } else {
                    ((float *) dst_row)[c] = ((const float *) mask_row)[c];
                }
            }
        };
        auto keep_pick = [&](int64_t p) {
            if (!blocks) {
                keep((int32_t) p);
                return;
            }
            for (int64_t b = 0; b < n_blk; ++b) {
                keep(*(const int32_t *) ((const char *) blocks->data + b*blocks->nb[0] + p*blocks->nb[1]));
            }
        };

        // 0: every id above -inf, 1: the ids with score >= t, 2: the ids of the original TOP_K
        int   mode = 0;
        float t    = -INFINITY;
        if (k < n) {
            float * buf = (float *) tmp;
            bool nan   = false;
            bool have  = false;
#if GGML_HC_USE_AVX2
            if (use_sel) {
                const int rc = mc_top_k_threshold(x, n, k, buf, &t);
                nan  = rc < 0;
                have = rc > 0;
            }
#endif
            if (!have && !nan) {
                for (int64_t j = 0; j < n; ++j) {
                    buf[j] = x[j];
                    nan |= x[j] != x[j];
                }
                if (!nan) {
                    std::nth_element(buf, buf + (k - 1), buf + n, [](float a, float b) { return a > b; });
                    t = buf[k - 1];
                }
            }
            mode = 2;
            if (!nan) {
                if (t == -INFINITY) {
                    mode = 0;
                } else {
                    int64_t ge = 0;
#if GGML_HC_USE_AVX2
                    ge = mc_count_ge(x, n, t);
#else
                    for (int64_t j = 0; j < n; ++j) {
                        ge += x[j] >= t;
                    }
#endif
                    mode = ge == k ? 1 : 2;
                }
            }
        }

        if (mode == 0) {
            for (int64_t p = 0; p < n_scan; ++p) {
                if (x[p] > -INFINITY) {
                    keep_pick(p);
                }
            }
        } else if (mode == 1) {
            int64_t p = 0;
#if GGML_HC_USE_AVX2
            if (use_sel) {
                const __m256 tv = _mm256_set1_ps(t);
                for (; p + 8 <= n_scan; p += 8) {
                    int m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + p), tv, _CMP_GE_OQ));
                    while (m) {
                        keep_pick(p + __builtin_ctz(m));
                        m &= m - 1;
                    }
                }
            }
#endif
            for (; p < n_scan; ++p) {
                if (x[p] >= t) {
                    keep_pick(p);
                }
            }
        } else {
            // the ids ggml_compute_forward_top_k_f32 returns for this row
            const int32_t * sel = tmp;
            bool done = false;
#if GGML_HC_USE_AVX2
            int32_t small[32];
            if (use_fast && ggml_top_k_f32_fast(x, n, k, small)) {
                sel  = small;
                done = true;
            }
#endif
            if (!done) {
                for (int64_t j = 0; j < n; ++j) {
                    tmp[j] = j;
                }
                if (k >= 32 && k < n) {
                    std::nth_element(tmp, tmp + k, tmp + n, cmp_top_k{x});
                } else {
                    std::partial_sort(tmp, tmp + k, tmp + n, cmp_top_k{x});
                }
            }
            for (int j = 0; j < k; ++j) {
                const int32_t p = sel[j];
                if (p < 0 || p >= n_pick || !(x[p] > -INFINITY)) {
                    continue;
                }
                keep_pick(p);
            }
        }

        if (extra) {
            const char * extra_row = (const char *) extra->data + i1*extra->nb[1] + i2*extra->nb[2] + i3*extra->nb[3];
            for (int64_t j = 0; j < n_extra; ++j) {
                keep(*(const int32_t *) (extra_row + j*extra->nb[0]));
            }
        }
    }
}
#endif

// ggml_compute_forward_top_k_rows

// one list per group of n_group rows: the picks live in any row of the group, then the extra cells of each row
// the rows past ne1 that complete the last group have no picks and no extra cells
static void ggml_compute_forward_top_k_rows_grouped(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int64_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_top   = top_k->ne[0];
    const int64_t ne1     = top_k->ne[1];
    const int64_t ne2     = top_k->ne[2];
    const int64_t ne3     = top_k->ne[3];
    const int64_t n_grp1  = (ne1 + n_group - 1)/n_group;
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    const bool    is_list = dst->type == GGML_TYPE_I32;

    // bit j: the pick is live in row j of the group
    std::vector<uint32_t> rows_of(n_pick);

    auto store = [&](int64_t i1, int64_t i2, int64_t i3, int64_t e, int32_t c, bool keep) {
        char * dst_row = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];
        switch (dst->type) {
            case GGML_TYPE_I32: ((int32_t     *) dst_row)[e] = c; break;
            case GGML_TYPE_F16: ((ggml_fp16_t *) dst_row)[e] = GGML_CPU_FP32_TO_FP16(keep ? 0.0f : -INFINITY); break;
            case GGML_TYPE_F32: ((float       *) dst_row)[e] = keep ? 0.0f : -INFINITY; break;
            default: GGML_ABORT("unsupported type");
        }
    };

    const int64_t n_groups = n_grp1*ne2*ne3;
    for (int64_t ig = params->ith; ig < n_groups; ig += params->nth) {
        const int64_t g  = ig % n_grp1;
        const int64_t i2 = (ig / n_grp1) % ne2;
        const int64_t i3 = ig / (n_grp1*ne2);

        std::fill(rows_of.begin(), rows_of.end(), 0);
        for (int64_t j = 0; j < n_group && g*n_group + j < ne1; ++j) {
            const int64_t i1 = g*n_group + j;
            const char * top_k_row = (const char *) top_k->data + i1*top_k->nb[1] + i2*top_k->nb[2] + i3*top_k->nb[3];
            for (int64_t k = 0; k < n_top; ++k) {
                const int32_t p = *(const int32_t *) (top_k_row + k*top_k->nb[0]);
                if (p < 0 || p >= n_pick) {
                    continue;
                }
                if (score) {
                    const float s = *(const float *) ((const char *) score->data
                        + p*score->nb[0] + i1*score->nb[1] + i2*score->nb[2] + i3*score->nb[3]);
                    if (!(s > -INFINITY)) {
                        continue;
                    }
                }
                rows_of[p] |= 1u << j;
            }
        }

        // the list stores the cell once, the mask stores each row's visibility of it
        auto emit = [&](int64_t e, int32_t c, uint32_t rows) {
            c = c >= 0 && c < n_kv ? c : -1;
            if (is_list) {
                store(g, i2, i3, e, c, false);
                return;
            }
            for (int64_t j = 0; j < n_group; ++j) {
                store(g*n_group + j, i2, i3, e, c, c >= 0 && ((rows >> j) & 1));
            }
        };

        int64_t e = 0;
        for (int64_t p = 0; p < n_pick; ++p) {
            if (rows_of[p] == 0) {
                continue;
            }
            for (int64_t i = 0; i < n_blk; ++i) {
                const int32_t c = blocks ? *(const int32_t *) ((const char *) blocks->data + i*blocks->nb[0] + p*blocks->nb[1]) : (int32_t) p;
                emit(e++, c, rows_of[p]);
            }
        }
        for (int64_t j = 0; j < n_group; ++j) {
            const int64_t i1 = g*n_group + j;
            for (int64_t i = 0; i < n_extra; ++i) {
                const int32_t c = i1 < ne1 ? *(const int32_t *) ((const char *) extra->data
                    + i*extra->nb[0] + i1*extra->nb[1] + i2*extra->nb[2] + i3*extra->nb[3]) : -1;
                emit(e++, c, 1u << j);
            }
        }
        GGML_ASSERT(e <= n_res);
        for (; e < n_res; ++e) {
            emit(e, -1, 0);
        }
    }
}

static void ggml_compute_forward_top_k_rows(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    GGML_ASSERT(dst->nb[0] == ggml_type_size(dst->type));

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        ggml_compute_forward_top_k_rows_grouped(params, dst);
        return;
    }

    const int64_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res   = dst->ne[0];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t n_rows  = ggml_nrows(dst);
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    const int ith = params->ith;
    const int nth = params->nth;

    // the picks are listed in pick order, as in the grouped path: the order of top_k is unspecified
    std::vector<int32_t> picks(n_top);

    for (int64_t ir = ith; ir < n_rows; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1*ne2);

        char * dst_row = (char *) dst->data + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];

        const char * top_k_row = (const char *) top_k->data + i1*top_k->nb[1] + i2*top_k->nb[2] + i3*top_k->nb[3];
        for (int64_t k = 0; k < n_top; ++k) {
            picks[k] = *(const int32_t *) (top_k_row + k*top_k->nb[0]);
        }
        std::sort(picks.begin(), picks.end());
        const char * extra_row = extra ? (const char *) extra->data + i1*extra->nb[1] + i2*extra->nb[2] + i3*extra->nb[3] : nullptr;

        for (int64_t e = 0; e < n_res; ++e) {
            int32_t c = -1;
            if (e < n_top*n_blk) {
                const int32_t p = picks[e / n_blk];
                bool live = p >= 0 && p < n_pick;
                if (live && score) {
                    const float s = *(const float *) ((const char *) score->data
                        + p*score->nb[0] + i1*score->nb[1] + i2*score->nb[2] + i3*score->nb[3]);
                    live = s > -INFINITY;
                }
                if (live) {
                    c = blocks ? *(const int32_t *) ((const char *) blocks->data + (e % n_blk)*blocks->nb[0] + p*blocks->nb[1]) : p;
                }
            } else if (e < n_top*n_blk + n_extra) {
                c = *(const int32_t *) (extra_row + (e - n_top*n_blk)*extra->nb[0]);
            }
            if (c < 0 || c >= n_kv) {
                c = -1;
            }

            switch (dst->type) {
                case GGML_TYPE_I32: ((int32_t     *) dst_row)[e] = c; break;
                case GGML_TYPE_F16: ((ggml_fp16_t *) dst_row)[e] = GGML_CPU_FP32_TO_FP16(c >= 0 ? 0.0f : -INFINITY); break;
                case GGML_TYPE_F32: ((float       *) dst_row)[e] = c >= 0 ? 0.0f : -INFINITY; break;
                default: GGML_ABORT("unsupported type");
            }
        }
    }
}

// ggml_compute_forward_rwkv_wkv7

static void ggml_compute_forward_rwkv_wkv7_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const int64_t T = dst->src[1]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t HEADS = dst->src[1]->ne[1];
    const int64_t n_seqs = dst->src[6]->ne[1];
    const int64_t head_size = C / HEADS;

    float * dst_data = (float *) dst->data;
    float * state = ((float *) dst->data) + C * T;

    const int ith = params->ith;
    const int nth = params->nth;

    const int h_start =  (HEADS * (ith    )) / nth;
    const int h_end   = ((HEADS * (ith + 1)) / nth < HEADS) ?
                         (HEADS * (ith + 1)) / nth : HEADS;

    float * r = (float *) dst->src[0]->data;
    float * w = (float *) dst->src[1]->data;
    float * k = (float *) dst->src[2]->data;
    float * v = (float *) dst->src[3]->data;
    float * a = (float *) dst->src[4]->data;
    float * b = (float *) dst->src[5]->data;

    int64_t t_stride = HEADS * head_size; // Same to C

    int64_t h_stride = C / HEADS;
    GGML_ASSERT(C % HEADS == 0); // C must be divisible by HEADS
    int64_t h_stride_2d = head_size * head_size;

    #if defined(GGML_SIMD)
        #if defined(__ARM_FEATURE_SVE) || defined(__riscv_v)
            // scalar Route to scalar implementation       //TODO: Write SVE code and RVV code
            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;
                    int64_t t_h_offset = t_offset + h_offset;
                    int64_t h_2d_offset = h * h_stride_2d;

                    for (int64_t i = 0; i < head_size; i++) {
                        int64_t t_h_i_offset = t_h_offset + i;
                        int64_t h_2d_i_offset = h_2d_offset + i * h_stride;

                        float v_val = v[t_h_i_offset];

                        float sa = 0, result = 0;
                        for (int64_t j = 0; j < head_size; j++) {
                            sa += a[t_h_offset + j] * state_prev[h_2d_i_offset + j];
                        }

                        for (int64_t j = 0; j < head_size; j++) {
                            int64_t t_h_j_offset = t_h_offset + j;
                            int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                            float r_val = r[t_h_j_offset];
                            float w_val = w[t_h_j_offset];
                            float k_val = k[t_h_j_offset];
                            float b_val = b[t_h_j_offset];
                            float kv_val = v_val * k_val;
                            float prev_state_val = state_prev[h_2d_i_j_offset];
                            state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                            result += state_cur[h_2d_i_j_offset] * r_val;
                        }
                        dst_data[t_h_i_offset] = result;
                    }
                }
            }
        #else
            for (int64_t t = 0; t < T; t++) {
                int64_t t_offset = t * t_stride;
                int64_t state_offset = head_size * C * (t / (T / n_seqs));
                float * state_cur = state + state_offset;
                float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

                for (int64_t h = h_start; h < h_end; h++) {
                    int64_t h_offset = h * h_stride;
                    int64_t t_h_offset = t_offset + h_offset;
                    int64_t h_2d_offset = h * h_stride_2d;

                    for (int64_t ii = 0; ii < head_size; ii++) {
                        int64_t t_h_i_offset = t_h_offset + ii;
                        int64_t h_2d_i_offset = h_2d_offset + ii * h_stride;

                        GGML_F32_VEC v_vec = GGML_F32_VEC_SET1(v[t_h_i_offset]);

                        float sa = 0;
                        {
                            GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
                            GGML_F32_VEC ax[GGML_F32_ARR];
                            GGML_F32_VEC ay[GGML_F32_ARR];
                            for (int64_t j = 0; j < head_size; j += GGML_F32_STEP) {
                                for (int64_t kk = 0; kk < GGML_F32_ARR; kk++) {
                                    ax[kk] = GGML_F32_VEC_LOAD(&a[t_h_offset + j + kk * GGML_F32_EPR]);
                                    ay[kk] = GGML_F32_VEC_LOAD(&state_prev[h_2d_i_offset + j + kk * GGML_F32_EPR]);
                                    sum[kk] = GGML_F32_VEC_FMA(sum[kk], ax[kk], ay[kk]);
                                }
                            }
                            GGML_F32_VEC_REDUCE(sa, sum);
                        }

                        GGML_F32_VEC sa_vec = GGML_F32_VEC_SET1(sa);

                        int64_t j = 0;
                        GGML_F32_VEC result_vec[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
                        for (; j < head_size; j += GGML_F32_STEP) {
                            for (int64_t kk = 0; kk < GGML_F32_ARR; kk++) {
                                int64_t t_h_j_offset = t_h_offset + j + kk * GGML_F32_EPR;
                                int64_t h_2d_i_j_offset = h_2d_i_offset + j + kk * GGML_F32_EPR;

                                GGML_F32_VEC r_vec = GGML_F32_VEC_LOAD(&r[t_h_j_offset]);
                                GGML_F32_VEC w_vec = GGML_F32_VEC_LOAD(&w[t_h_j_offset]);
                                GGML_F32_VEC k_vec = GGML_F32_VEC_LOAD(&k[t_h_j_offset]);
                                GGML_F32_VEC b_vec = GGML_F32_VEC_LOAD(&b[t_h_j_offset]);

                                k_vec = GGML_F32_VEC_MUL(v_vec, k_vec);

                                GGML_F32_VEC state_vec = GGML_F32_VEC_LOAD(&state_prev[h_2d_i_j_offset]);
                                // kv + s * decay + sa * b
                                state_vec = GGML_F32_VEC_FMA(k_vec, state_vec, w_vec);
                                state_vec = GGML_F32_VEC_FMA(state_vec, sa_vec, b_vec);
                                GGML_F32_VEC_STORE(&state_cur[h_2d_i_j_offset], state_vec);

                                result_vec[kk] = GGML_F32_VEC_FMA(result_vec[kk], state_vec, r_vec);
                            }
                        }
                        GGML_F32_VEC_REDUCE(dst_data[t_h_i_offset], result_vec);

                        // There shouldn't be left-overs though.
                        for (; j < head_size; j++) {
                            int64_t t_h_j_offset = t_h_offset + j;
                            int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                            float r_val = r[t_h_j_offset];
                            float w_val = w[t_h_j_offset];
                            float k_val = k[t_h_j_offset];
                            float b_val = b[t_h_j_offset];
                            float kv_val = v[t_h_i_offset] * k_val;

                            float prev_state_val = state_prev[h_2d_i_j_offset];
                            state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                            dst_data[t_h_i_offset] += state_cur[h_2d_i_j_offset] * r_val;
                        }
                    }
                }
            }
        #endif
    #else
        for (int64_t t = 0; t < T; t++) {
            int64_t t_offset = t * t_stride;
            int64_t state_offset = head_size * C * (t / (T / n_seqs));
            float * state_cur = state + state_offset;
            float * state_prev = t % (T / n_seqs) ? state_cur : (float*)dst->src[6]->data + state_offset;

            for (int64_t h = h_start; h < h_end; h++) {
                int64_t h_offset = h * h_stride;
                int64_t t_h_offset = t_offset + h_offset;
                int64_t h_2d_offset = h * h_stride_2d;

                for (int64_t i = 0; i < head_size; i++) {
                    int64_t t_h_i_offset = t_h_offset + i;
                    int64_t h_2d_i_offset = h_2d_offset + i * h_stride;

                    float v_val = v[t_h_i_offset];

                    float sa = 0, result = 0;
                    for (int64_t j = 0; j < head_size; j++) {
                        sa += a[t_h_offset + j] * state_prev[h_2d_i_offset + j];
                    }

                    for (int64_t j = 0; j < head_size; j++) {
                        int64_t t_h_j_offset = t_h_offset + j;
                        int64_t h_2d_i_j_offset = h_2d_i_offset + j;

                        float r_val = r[t_h_j_offset];
                        float w_val = w[t_h_j_offset];
                        float k_val = k[t_h_j_offset];
                        float b_val = b[t_h_j_offset];
                        float kv_val = v_val * k_val;
                        float prev_state_val = state_prev[h_2d_i_j_offset];
                        state_cur[h_2d_i_j_offset] = prev_state_val * w_val + kv_val + sa * b_val;
                        result += state_cur[h_2d_i_j_offset] * r_val;
                    }
                    dst_data[t_h_i_offset] = result;
                }
            }
        }
    #endif
}


void ggml_compute_forward_rwkv_wkv7(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_rwkv_wkv7_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_map_custom1

void ggml_compute_forward_map_custom1(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];

    struct ggml_map_custom1_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_map_custom2

void ggml_compute_forward_map_custom2(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];

    struct ggml_map_custom2_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, b, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_map_custom3

void ggml_compute_forward_map_custom3(
        const ggml_compute_params * params,
              ggml_tensor * dst) {

    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    const ggml_tensor * c = dst->src[2];

    struct ggml_map_custom3_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    p.fun(dst, a, b, c, params->ith, params->nth, p.userdata);
}

// internal ops (custom ops without a function, see ggml_custom_4d)

// dst = a*x + y
static void ggml_compute_forward_internal_saxpy(
        const ggml_compute_params * params,
        ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(x, dst) && ggml_are_same_shape(y, dst));
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(dst));

    const float a = ggml_get_op_params_f32(dst, GGML_INTERNAL_OP_PARAMS);

    const float * x_d   = (const float *) x->data;
    const float * y_d   = (const float *) y->data;
    float       * dst_d = (float *) dst->data;

    const int64_t n  = ggml_nelements(dst);
    const int64_t i0 = n*params->ith/params->nth;
    const int64_t i1 = n*(params->ith + 1)/params->nth;

    for (int64_t i = i0; i < i1; i++) {
        dst_d[i] = a*x_d[i] + y_d[i];
    }
}

typedef void (*ggml_internal_op_fun)(const ggml_compute_params * params, ggml_tensor * dst);

static const struct {
    const char         * id;
    ggml_internal_op_fun fun;
} ggml_internal_ops[] = {
    { "ggml_internal_saxpy",      ggml_compute_forward_internal_saxpy },
    { "ggml_internal_top_k_rows", ggml_compute_forward_top_k_rows     },
};

static ggml_internal_op_fun ggml_internal_op_find(const char * id) {
    for (const auto & op : ggml_internal_ops) {
        if (strcmp(op.id, id) == 0) {
            return op.fun;
        }
    }
    return nullptr;
}

bool ggml_cpu_internal_op_supported(const char * id) {
    return ggml_internal_op_find(id) != nullptr;
}

// ggml_compute_forward_custom

void ggml_compute_forward_custom(
    const struct ggml_compute_params * params,
          struct ggml_tensor * dst) {

    struct ggml_custom_op_params p;
    memcpy(&p, dst->op_params, sizeof(p));

    if (p.fun == NULL) {
        const char * id = (const char *) p.userdata;
        const ggml_internal_op_fun fun = ggml_internal_op_find(id);
        if (fun == nullptr) {
            GGML_ABORT("%s: unknown internal op '%s'", __func__, id);
        }
        fun(params, dst);
        return;
    }

    p.fun(dst, params->ith, params->nth, p.userdata);
}

// ggml_compute_forward_cross_entropy_loss

static void ggml_compute_forward_cross_entropy_loss_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type));
    GGML_ASSERT(src1->nb[0] == ggml_type_size(src1->type));
    GGML_ASSERT(ggml_are_same_shape(src0, src1));
    GGML_ASSERT(ggml_is_scalar(dst));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t nc = src0->ne[0];
    const int64_t nr = ggml_nrows(src0);
    const int64_t ne1 = src0->ne[1];
    const int64_t ne2 = src0->ne[2];

    const int ith = params->ith;
    const int nth = params->nth;

    float * sums =  (float *) params->wdata;
    float * st   = ((float *) params->wdata) + nth + ith*nc;
    float sum_thread = 0.0f;

    GGML_ASSERT(params->wsize >= sizeof(float) * (nth + nth * nc));

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t row = ir0; row < ir1; ++row) {
        const int64_t i1 =  row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 =  row / (ne1 * ne2);

        const float * s0 = (const float *)((const char *) src0->data + i1*src0->nb[1] + i2*src0->nb[2] + i3*src0->nb[3]);
        const float * s1 = (const float *)((const char *) src1->data + i1*src1->nb[1] + i2*src1->nb[2] + i3*src1->nb[3]);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(s0[i]));
            assert(!isnan(s1[i]));
        }
#endif // NDEBUG

        float max = -INFINITY;
        ggml_vec_max_f32(nc, &max, s0);
        const ggml_float sum_softmax = ggml_vec_log_soft_max_f32(nc, st, s0, max);
        assert(sum_softmax >= 0.0);

        ggml_vec_add1_f32(nc, st, st, -sum_softmax);
        ggml_vec_mul_f32(nc, st, st, s1);

        float sum_st = 0.0f;
        ggml_vec_sum_f32(nc, &sum_st, st);
        sum_thread += sum_st;

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            assert(!isnan(st[i]));
            assert(!isinf(st[i]));
        }
#endif // NDEBUG
    }
    sums[ith] = sum_thread;
    ggml_barrier(params->threadpool);

    if (ith == 0) {
        float * dp = (float *) dst->data;
        ggml_vec_sum_f32(nth, dp, sums);
        dp[0] *= -1.0f / (float) nr;
    }
}

void ggml_compute_forward_cross_entropy_loss(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cross_entropy_loss_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// ggml_compute_forward_cross_entropy_loss_back

static void ggml_compute_forward_cross_entropy_loss_back_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * grad  = dst->src[0]; // gradient of forward pass output
    const ggml_tensor * src0f = dst->src[1]; // src0 of forward pass
    const ggml_tensor * src1f = dst->src[2]; // src1 of forward pass

    GGML_ASSERT(dst->nb[0]   == ggml_type_size(dst->type));
    GGML_ASSERT(src0f->nb[0] == ggml_type_size(src0f->type));
    GGML_ASSERT(src1f->nb[0] == ggml_type_size(src1f->type));
    GGML_ASSERT(ggml_is_scalar(grad));
    GGML_ASSERT(ggml_are_same_shape(src0f, src1f) && ggml_are_same_shape(src0f, dst));

    const int64_t ith = params->ith;
    const int64_t nth = params->nth;

    const int64_t nc = src0f->ne[0];
    const int64_t nr = ggml_nrows(src0f);
    const int64_t ne1 = src0f->ne[1];
    const int64_t ne2 = src0f->ne[2];

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    const float d_by_nr = ((const float *) grad->data)[0] / (float) nr;

    for (int64_t row = ir0; row < ir1; ++row) {
        const int64_t i1 =  row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 =  row / (ne1 * ne2);

        float       * ds0 = (float       *)((char       *) dst->data   + i1*dst->nb[1]   + i2*dst->nb[2]   + i3*dst->nb[3]);
        const float * s0  = (const float *)((const char *) src0f->data + i1*src0f->nb[1] + i2*src0f->nb[2] + i3*src0f->nb[3]);
        const float * s1  = (const float *)((const char *) src1f->data + i1*src1f->nb[1] + i2*src1f->nb[2] + i3*src1f->nb[3]);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            //printf("p[%d] = %f\n", i, p[i]);
            assert(!isnan(s0[i]));
            assert(!isnan(s1[i]));
        }
#endif // NDEBUG

        // soft_max
        float max = -INFINITY;
        ggml_vec_max_f32(nc, &max, s0);
        const ggml_float sum = ggml_vec_soft_max_f32(nc, ds0, s0, max);
        assert(sum > 0.0);
        ggml_vec_scale_f32(nc, ds0, 1.0/sum);

        // grad(src0f) = (softmax(src0f) - src1f) * grad(cross_entropy_loss(src0f, src1f)) / nr
        ggml_vec_sub_f32(nc, ds0, ds0, s1);
        ggml_vec_scale_f32(nc, ds0, d_by_nr);

#ifndef NDEBUG
        for (int64_t i = 0; i < nc; ++i) {
            assert(!isnan(ds0[i]));
            assert(!isinf(ds0[i]));
        }
#endif // NDEBUG
    }
}

void ggml_compute_forward_cross_entropy_loss_back(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_cross_entropy_loss_back_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_opt_step_adamw_f32(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0         = dst->src[0];
    const ggml_tensor * src0_grad    = dst->src[1];
    const ggml_tensor * src0_grad_m  = dst->src[2];
    const ggml_tensor * src0_grad_v  = dst->src[3];
    const ggml_tensor * adamw_params = dst->src[4];

    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_m));
    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad_v));
    GGML_ASSERT(ggml_nelements(adamw_params) == 7);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr  = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const float * adamw_params_ptr = ggml_get_data_f32(adamw_params);

    const float alpha  = adamw_params_ptr[0];
    const float beta1  = adamw_params_ptr[1];
    const float beta2  = adamw_params_ptr[2];
    const float eps    = adamw_params_ptr[3];
    const float wd     = adamw_params_ptr[4];
    const float beta1h = adamw_params_ptr[5];
    const float beta2h = adamw_params_ptr[6];
    const float keep   = 1.f - alpha * wd;
    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const size_t offset = i03*nb03 + i02*nb02 + i01*nb01;

        float       * w = (float       *) ((char       *) src0->data        + offset); // weight
        const float * g = (const float *) ((const char *) src0_grad->data   + offset); // grad
        float       * m = (float       *) ((char       *) src0_grad_m->data + offset);
        float       * v = (float       *) ((char       *) src0_grad_v->data + offset);

        for (int i00 = 0; i00 < ne00; ++i00) {
            m[i00] = m[i00]*beta1 +        g[i00]*(1.0f - beta1);
            v[i00] = v[i00]*beta2 + g[i00]*g[i00]*(1.0f - beta2);

            const float mh =       m[i00]*beta1h;
            const float vh = sqrtf(v[i00]*beta2h) + eps;

            // The weight decay is applied independently of the Adam momenta m and v.
            // This is NOT equivalent to l2 regularization that adds w[i00]*w[i00] to the loss.
            // See: https://arxiv.org/pdf/1711.05101v3.pdf
            w[i00] = w[i00] * keep - alpha * mh / vh;
        }
    }
}

void ggml_compute_forward_opt_step_adamw(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_opt_step_adamw_f32(params, dst);
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

static void ggml_compute_forward_opt_step_sgd_f32(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0       = dst->src[0];
    const ggml_tensor * src0_grad  = dst->src[1];
    const ggml_tensor * sgd_params = dst->src[2];

    GGML_ASSERT(ggml_are_same_shape(src0, src0_grad));
    GGML_ASSERT(ggml_nelements(sgd_params) == 2);

    const int ith = params->ith;
    const int nth = params->nth;

    const int nr = ggml_nrows(src0);

    GGML_TENSOR_UNARY_OP_LOCALS
    GGML_ASSERT(nb00 == sizeof(float));

    // rows per thread
    const int dr = (nr + nth - 1) / nth;

    // row range for this thread
    const int ir0 = dr * ith;
    const int ir1 = MIN(ir0 + dr, nr);

    // using adamw param subset we care about - alpha, wd - could have a separate struct
    const float * sgd_params_ptr   = ggml_get_data_f32(sgd_params);
    const float   alpha            = sgd_params_ptr[0];
    const float   keep             = 1.f - alpha * sgd_params_ptr[1];

    for (int ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / (ne02 * ne01);
        const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = (ir - i03 * ne02 * ne01 - i02 * ne01);

        const size_t offset = i03 * nb03 + i02 * nb02 + i01 * nb01;

        float *       w = (float *) ((char *) src0->data + offset);                   // weight
        const float * g = (const float *) ((const char *) src0_grad->data + offset);  // grad

        for (int i00 = 0; i00 < ne00; ++i00) {
            w[i00] = w[i00] * keep - alpha * g[i00];
        }
    }
}

void ggml_compute_forward_opt_step_sgd(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    switch (src0->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_opt_step_sgd_f32(params, dst);
            }
            break;
        default:
            {
                GGML_ABORT("fatal error - sgd is F32 only");
            }
    }
}

static inline float ggml_fwht_load(const float value) {
    return value;
}

static inline float ggml_fwht_load(const ggml_fp16_t value) {
    return ggml_fp16_to_fp32(value);
}

#if defined(__AVX2__) && !defined(__AVX512F__)
// modchip: MODCHIP_FWHT_AVX2=0 keeps the scalar passes for the stages below 8 of the FWHT; unset or 1: the AVX2 rows
// below, on hosts without AVX-512; 2: everywhere. Same values.
static bool mc_fwht_avx2_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_FWHT_AVX2");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}

// stages len = 1, 2, 4 of 8 values in one register: (u, v) -> (u + v, u - v), u - v computed as (-v) + u (exact)
static inline __m256 mc_fwht8_avx2(__m256 x) {
    const __m256 sg1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 sg2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 sg4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    x = _mm256_add_ps(_mm256_xor_ps(x, sg1), _mm256_permute_ps(x, 0xB1));
    x = _mm256_add_ps(_mm256_xor_ps(x, sg2), _mm256_permute_ps(x, 0x4E));
    x = _mm256_add_ps(_mm256_xor_ps(x, sg4), _mm256_permute2f128_ps(x, x, 0x01));
    return x;
}

// one row of n floats (n a power of 2, n >= 8): the scale, the stages inside each block of 8 in registers, then the
// stages across blocks in the order of the generic passes; a row of 64 (the KV rotations) stays in registers
static inline void mc_fwht_row_avx2(const float * src_row, float * dst_row, int64_t n, float scale) {
    const __m256 vs = _mm256_set1_ps(scale);
    if (n == 64) {
        __m256 x[8];
        for (int k = 0; k < 8; ++k) {
            x[k] = mc_fwht8_avx2(_mm256_mul_ps(_mm256_loadu_ps(src_row + 8*k), vs));
        }
        for (int len = 1; len < 8; len <<= 1) {
            for (int i = 0; i < 8; i += 2*len) {
                for (int j = 0; j < len; ++j) {
                    const __m256 u = x[i + j];
                    const __m256 v = x[i + len + j];
                    x[i + j]       = _mm256_add_ps(u, v);
                    x[i + len + j] = _mm256_sub_ps(u, v);
                }
            }
        }
        for (int k = 0; k < 8; ++k) {
            _mm256_storeu_ps(dst_row + 8*k, x[k]);
        }
        return;
    }
    for (int64_t i = 0; i < n; i += 8) {
        _mm256_storeu_ps(dst_row + i, mc_fwht8_avx2(_mm256_mul_ps(_mm256_loadu_ps(src_row + i), vs)));
    }
    for (int64_t len = 8; len < n; len <<= 1) {
        for (int64_t i = 0; i < n; i += 2*len) {
            for (int64_t j = 0; j < len; j += 8) {
                const __m256 u = _mm256_loadu_ps(dst_row + i + j);
                const __m256 v = _mm256_loadu_ps(dst_row + i + len + j);
                _mm256_storeu_ps(dst_row + i + j,       _mm256_add_ps(u, v));
                _mm256_storeu_ps(dst_row + i + len + j, _mm256_sub_ps(u, v));
            }
        }
    }
}
#endif

template<typename src_t>
static void ggml_compute_forward_fwht_impl(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == (std::is_same_v<src_t, float> ? GGML_TYPE_F32 : GGML_TYPE_F16));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t n = ne10;
    GGML_ASSERT((n & (n - 1)) == 0); // must be power of 2

    const int64_t nr = ne11 * ne12 * ne13;
    const int64_t rows_per_thread = (nr + nth - 1) / nth;
    const int64_t start_row = ith * rows_per_thread;
    const int64_t end_row = MIN(start_row + rows_per_thread, nr);

    const float scale = 1.0f / sqrtf((float)n);

#if defined(GGML_SIMD)
    const GGML_F32_VEC v_minus_one = GGML_F32_VEC_SET1(-1.0f);
#endif

#if defined(__AVX512F__)
    const __m512 v_scale = _mm512_set1_ps(scale);
    const __m512 v_zero  = _mm512_setzero_ps();
#elif defined(__AVX2__)
    const bool mc_fwht_avx2 = std::is_same_v<src_t, float> && n >= 8 && mc_fwht_avx2_enabled();
#endif
    int64_t i13 = start_row / (ne11 * ne12);
    int64_t rem = start_row - i13 * (ne11 * ne12);
    int64_t i12 = rem / ne11;
    int64_t i11 = rem - i12 * ne11;

    for (int64_t r = start_row; r < end_row; r++) {
        const src_t * src_row = (const src_t *) ((const char *) src1->data + i11 * nb11 + i12 * nb12 + i13 * nb13);
        float * dst_row = (float *) ((char *) dst->data + i11 * nb1 + i12 * nb2 + i13 * nb3);
        if (++i11 == ne11) { i11 = 0; if (++i12 == ne12) { i12 = 0; ++i13; } }

#if defined(__AVX512F__)
        if constexpr (std::is_same_v<src_t, float>) {
            if (n >= 16) {
                for (int64_t i = 0; i < n; i += 16) {
                    __m512 x = _mm512_mul_ps(_mm512_loadu_ps(src_row + i), v_scale);
                    __m512 s1 = _mm512_permute_ps(x, 0xB1);
                    x = _mm512_add_ps(_mm512_mask_sub_ps(x, 0xAAAA, v_zero, x), s1);
                    __m512 s2 = _mm512_permute_ps(x, 0x4E);
                    x = _mm512_add_ps(_mm512_mask_sub_ps(x, 0xCCCC, v_zero, x), s2);
                    __m512 s4 = _mm512_shuffle_f32x4(x, x, 0xB1);
                    x = _mm512_add_ps(_mm512_mask_sub_ps(x, 0xF0F0, v_zero, x), s4);
                    __m512 s8 = _mm512_shuffle_f32x4(x, x, 0x4E);
                    x = _mm512_add_ps(_mm512_mask_sub_ps(x, 0xFF00, v_zero, x), s8);
                    _mm512_storeu_ps(dst_row + i, x);
                }
                for (int64_t len = 16; len < n; len <<= 1) {
                    for (int64_t i = 0; i < n; i += 2 * len) {
                        for (int64_t j = 0; j < len; j += 16) {
                            __m512 u = _mm512_loadu_ps(dst_row + i + j);
                            __m512 v = _mm512_loadu_ps(dst_row + i + len + j);
                            _mm512_storeu_ps(dst_row + i + j,       _mm512_add_ps(u, v));
                            _mm512_storeu_ps(dst_row + i + len + j, _mm512_sub_ps(u, v));
                        }
                    }
                }
                continue;
            }
        }
#elif defined(__AVX2__)
        if constexpr (std::is_same_v<src_t, float>) {
            if (mc_fwht_avx2) {
                mc_fwht_row_avx2(src_row, dst_row, n, scale);
                continue;
            }
        }
#endif

        for (int64_t j = 0; j < n; j++) {
            dst_row[j] = ggml_fwht_load(src_row[j]) * scale;
        }

        // Scalar passes
#if defined(GGML_SIMD)
#if defined(__ARM_FEATURE_SVE)
        const int step = svcntw();
#else
        const int step = GGML_F32_EPR;
#endif
#else
        const int step = n;
#endif
        for (int64_t len = 1; len < step && len < n; len <<= 1) {
            for (int64_t i = 0; i < n; i += 2 * len) {
                for (int64_t j = 0; j < len; j++) {
                    float u = dst_row[i + j];
                    float v = dst_row[i + len + j];
                    dst_row[i + j] = u + v;
                    dst_row[i + len + j] = u - v;
                }
            }
        }

        // SIMD passes using GGML_F32_VEC_* macros for multi-architecture support
#if defined(GGML_SIMD)
        for (int64_t len = step; len < n; len <<= 1) {
            for (int64_t i = 0; i < n; i += 2 * len) {
                for (int64_t j = 0; j < len; j += step) {
                    GGML_F32_VEC u = GGML_F32_VEC_LOAD(dst_row + i + j);
                    GGML_F32_VEC v = GGML_F32_VEC_LOAD(dst_row + i + len + j);

                    GGML_F32_VEC_STORE(dst_row + i + j,       GGML_F32_VEC_ADD(u, v));
                    GGML_F32_VEC_STORE(dst_row + i + len + j, GGML_F32_VEC_FMA(u, v, v_minus_one));
                }
            }
        }
#endif
    }
}

void ggml_compute_forward_fwht(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src1 = dst->src[1];

    switch (src1->type) {
        case GGML_TYPE_F32:
            {
                ggml_compute_forward_fwht_impl<float>(params, dst);
            }
            break;
        case GGML_TYPE_F16:
            {
                ggml_compute_forward_fwht_impl<ggml_fp16_t>(params, dst);
            }
            break;
        default:
            {
                GGML_ABORT("fatal error - fwht supports F32 and F16 input");
            }
    }
}

// ggml_compute_forward_lightning_indexer

#if GGML_HC_USE_AVX2
// modchip: the lightning indexer went key by key over all the tokens, so for every key it read the q of every token
// again (4 heads x 128 floats, 1 MB per 512 tokens) from L2/L3. With F32 keys (the pooled keys from GET_ROWS) it now
// takes blocks of up to 16 keys (8 KB, in L1) and reads each token's q once per block. The blocks go round-robin to the
// threads (at least ~4 per thread): with the causal mask the first keys have the most work, and the contiguous split
// left the thread with the first keys doing the full work while the others waited. Each score is computed as before:
// the dot as ggml_vec_dot_f32 (AVX path: 4 accumulators of 8 lanes, same FMAs, GGML_F32x8_REDUCE), the head sum as
// the FMA GCC emits for score += MAX(qk, 0)*w, then + mask: bit-identical. MODCHIP_LI_BLOCK=0 disables it.
#define MC_LI_KB 16
static bool mc_li_block_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_LI_BLOCK");
        return !(e && e[0] != '\0' && atoi(e) == 0);
    }();
    return en;
}

// GGML_F32x8_REDUCE of the 4 accumulators of ggml_vec_dot_f32
static inline float mc_li_reduce(__m256 s0, __m256 s1, __m256 s2, __m256 s3) {
    s0 = _mm256_add_ps(s0, s2);
    s1 = _mm256_add_ps(s1, s3);
    s0 = _mm256_add_ps(s0, s1);
    const __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    const __m128 t1 = _mm_hadd_ps(t0, t0);
    return _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
}

// ggml_vec_dot_f32 for n a multiple of 32
static inline float mc_li_dot_f32(int n, const float * x, const float * y) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i),      _mm256_loadu_ps(y + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8),  _mm256_loadu_ps(y + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24), s3);
    }
    return mc_li_reduce(s0, s1, s2, s3);
}

// two such dots of x with y0 and y1, sharing the loads of x
static inline void mc_li_dot2_f32(int n, const float * x, const float * y0, const float * y1, float * r0, float * r1) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 32) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        const __m256 x1 = _mm256_loadu_ps(x + i + 8);
        const __m256 x2 = _mm256_loadu_ps(x + i + 16);
        const __m256 x3 = _mm256_loadu_ps(x + i + 24);
        a0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y0 + i),      a0);
        a1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(y0 + i + 8),  a1);
        a2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(y0 + i + 16), a2);
        a3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(y0 + i + 24), a3);
        b0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(y1 + i),      b0);
        b1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(y1 + i + 8),  b1);
        b2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(y1 + i + 16), b2);
        b3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(y1 + i + 24), b3);
    }
    *r0 = mc_li_reduce(a0, a1, a2, a3);
    *r1 = mc_li_reduce(b0, b1, b2, b3);
}

// dequantize_row_q8_0 with AVX2: each value is (float) q * d, one rounded product as in the reference loop
static inline void mc_li_q8_0_to_f32(const block_q8_0 * x, float * y, int n) {
    for (int ib = 0; ib < n/QK8_0; ++ib) {
        const __m256 d = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d));
        for (int j = 0; j < QK8_0; j += 8) {
            const __m128i q8 = _mm_loadl_epi64((const __m128i *) (x[ib].qs + j));
            _mm256_storeu_ps(y + ib*QK8_0 + j, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8)), d));
        }
    }
}

// modchip: MODCHIP_LI_TILE=0 scores one token at a time, two keys at a time; unset or 1: two tokens and four keys at a
// time on hosts without AVX-512; 2: on every AVX2 host. Each dot still runs its four 8-lane FMA chains over the same
// elements (chain c: lanes 8c..8c+7 of every 32) and ends in mc_li_reduce, so the scores are bit-identical. A chain
// step loads 2 q and 4 key vectors for 8 FMAs instead of 12 loads for 8 FMAs; the E-cores load one ymm per cycle.
static bool mc_li_tile_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_LI_TILE");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
#if defined(__AVX512F__)
        return v == 2;
#else
        return v >= 1;
#endif
    }();
    return en;
}

// the head-summed scores of a tile (tokens t0, t1 x keys y[0..3]), lanes [t0 k0..k3 | t1 k0..k3], with the arithmetic
// of the per-key code: each dot as mc_li_dot_f32 ((s0+s2)+(s1+s3), then lanes i + i+4, then (x0+x1)+(x2+x3)), the
// 128-bit fold and the two hadd steps of 8 dots done together, and score = fma(max(dot, 0), w[h], score) per lane
static inline __m256 mc_li_tile_scores(int n, int n_head, const char * q0, const char * q1, size_t nbq1,
                                       const float * const * y, const float * w0, const float * w1) {
    __m256 acc = _mm256_setzero_ps();
    for (int h = 0; h < n_head; ++h) {
        const float * x0 = (const float *) (q0 + h*nbq1);
        const float * x1 = (const float *) (q1 + h*nbq1);
        __m256 ch[4][2][4];
        for (int c = 0; c < 4; ++c) {
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            for (int i = 8*c; i < n; i += 32) {
                const __m256 v0 = _mm256_loadu_ps(x0 + i);
                const __m256 v1 = _mm256_loadu_ps(x1 + i);
                __m256 kv = _mm256_loadu_ps(y[0] + i);
                a00 = _mm256_fmadd_ps(v0, kv, a00);
                a10 = _mm256_fmadd_ps(v1, kv, a10);
                kv  = _mm256_loadu_ps(y[1] + i);
                a01 = _mm256_fmadd_ps(v0, kv, a01);
                a11 = _mm256_fmadd_ps(v1, kv, a11);
                kv  = _mm256_loadu_ps(y[2] + i);
                a02 = _mm256_fmadd_ps(v0, kv, a02);
                a12 = _mm256_fmadd_ps(v1, kv, a12);
                kv  = _mm256_loadu_ps(y[3] + i);
                a03 = _mm256_fmadd_ps(v0, kv, a03);
                a13 = _mm256_fmadd_ps(v1, kv, a13);
            }
            ch[c][0][0] = a00; ch[c][0][1] = a01; ch[c][0][2] = a02; ch[c][0][3] = a03;
            ch[c][1][0] = a10; ch[c][1][1] = a11; ch[c][1][2] = a12; ch[c][1][3] = a13;
        }
        // (s0+s2)+(s1+s3) of every dot, then the halves of the dots of key j for t0 and t1 side by side
        __m256 u[4];
        for (int j = 0; j < 4; ++j) {
            const __m256 d0 = _mm256_add_ps(_mm256_add_ps(ch[0][0][j], ch[2][0][j]), _mm256_add_ps(ch[1][0][j], ch[3][0][j]));
            const __m256 d1 = _mm256_add_ps(_mm256_add_ps(ch[0][1][j], ch[2][1][j]), _mm256_add_ps(ch[1][1][j], ch[3][1][j]));
            // [d0 lanes 0..3 + d0 lanes 4..7 | d1 lanes 0..3 + d1 lanes 4..7]
            u[j] = _mm256_add_ps(_mm256_permute2f128_ps(d0, d1, 0x20), _mm256_permute2f128_ps(d0, d1, 0x31));
        }
        // hadd(u0, u1) = [k0 t0: x0+x1, x2+x3 | k1 t0 | ... ] per 128-bit half; the second hadd ends each dot
        const __m256 h01 = _mm256_hadd_ps(u[0], u[1]);
        const __m256 h23 = _mm256_hadd_ps(u[2], u[3]);
        const __m256 dots = _mm256_hadd_ps(h01, h23); // [t0 k0, t0 k1, t0 k2, t0 k3 | t1 k0, t1 k1, t1 k2, t1 k3]
        const __m256 wv = _mm256_setr_m128(_mm_set1_ps(w0[h]), _mm_set1_ps(w1[h]));
        acc = _mm256_fmadd_ps(_mm256_max_ps(dots, _mm256_setzero_ps()), wv, acc);
    }
    return acc;
}

// modchip: MODCHIP_LI_DYN=0 gives each thread every nth key block; unset or 1: the threads take the blocks from a
// shared counter on hosts without AVX-512 (a P-core does more of them than an E-core); 2: on every AVX2 host. Each
// score is still computed by one thread with the same arithmetic.
static bool mc_li_dyn_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_LI_DYN");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
#if defined(__AVX512F__)
        return v == 2;
#else
        return v >= 1;
#endif
    }();
    return en;
}

// modchip: MODCHIP_LI_DEC_BLOCK=0 keeps blocks of 16 keys for every batch; unset or 1: blocks of up to 64 keys for
// batches of at most 8 tokens on hosts without AVX-512; 2: on every AVX2 host. A decode batch has little work per key,
// so with 16-key blocks the threads take the shared counter ~1500 times per layer at 98K tokens of context. Only the
// split of the keys changes: each score is computed by one thread with the same arithmetic.
#define MC_LI_KB_DEC     64
#define MC_LI_KB_MAX     64
#define MC_LI_DEC_TOKENS 8
static bool mc_li_dec_block_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_LI_DEC_BLOCK");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
#if defined(__AVX512F__)
        return v == 2;
#else
        return v >= 1;
#endif
    }();
    return en;
}

static void mc_lightning_indexer_blocked(const ggml_tensor * dst, int ith, int nth, const ggml_tensor * lz,
                                         struct ggml_threadpool * tp) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_tokens = q->ne[2];
    const int n_stream = q->ne[3];
    const int nr       = k->ne[2];

    const int kbs  = MAX(1, MIN(mc_li_dec_block_enabled() && n_tokens <= MC_LI_DEC_TOKENS ? MC_LI_KB_DEC : MC_LI_KB, nr/(4*nth)));
    const int n_kb = (nr + kbs - 1)/kbs;

    // lazy gather: the rows of a block are converted from the source once, when a token first needs them
    thread_local std::vector<float> tl_rows;
    ggml_to_float_t lz_to_float = nullptr;
    if (lz != nullptr && lz->src[0]->type != GGML_TYPE_F32) {
        lz_to_float = ggml_get_type_traits(lz->src[0]->type)->to_float;
        if (tl_rows.size() < (size_t) MC_LI_KB_MAX*n_embd) {
            tl_rows.resize((size_t) MC_LI_KB_MAX*n_embd);
        }
    }

    // blocks of every stream, from the shared counter when tp is set
    for (int ix = ith; ix < n_stream*n_kb; ix = tp != nullptr ? ggml_threadpool_chunk_add(tp, 1) : ix + nth) {
        const int s  = ix / n_kb;
        const int ib = ix % n_kb;
        {
            const int kb = ib*kbs;
            const int nk = MIN(kbs, nr - kb);
            const float * k_rows[MC_LI_KB_MAX] = {};
            auto key = [&](int ik) -> const float * {
                if (lz == nullptr) {
                    return (const float *) ((const char *) k->data + ik*k->nb[2] + s*k->nb[3]);
                }
                const float *& r = k_rows[ik - kb];
                if (r == nullptr) {
                    const char * src = mc_li_lazy_row(lz, ik);
                    if (lz_to_float != nullptr) {
                        float * out = tl_rows.data() + (size_t) (ik - kb)*n_embd;
                        if (lz->src[0]->type == GGML_TYPE_Q8_0) {
                            mc_li_q8_0_to_f32((const block_q8_0 *) src, out, n_embd);
                        } else {
                            lz_to_float(src, out, n_embd);
                        }
                        r = out;
                    } else {
                        r = (const float *) src;
                    }
                }
                return r;
            };
            auto m_row_of = [&](int t) {
                return (const ggml_fp16_t *) ((const char *) m->data + t*m->nb[1] + (s % m->ne[3])*m->nb[3]);
            };
            auto dst_row_of = [&](int t) {
                return (float *) ((char *) dst->data + t*dst->nb[1] + s*dst->nb[3]);
            };
            auto w_row_of = [&](int t) {
                return (const float *) ((const char *) w->data + t*w->nb[1] + s*w->nb[3]);
            };
            // keys j0.. of the block for token t
            auto token_keys = [&](int t, int j0) {
                const ggml_fp16_t * m_row = m_row_of(t);
                float * dst_row = dst_row_of(t);
                const float * w_row = w_row_of(t);
                const char * q_tok = (const char *) q->data + t*q->nb[2] + s*q->nb[3];
                // the keys this token sees, then two at a time
                int   live[MC_LI_KB_MAX];
                float lmv[MC_LI_KB_MAX];
                int   nl = 0;
                for (int j = j0; j < nk; ++j) {
                    const int ik = kb + j;
                    const float mv = GGML_CPU_FP16_TO_FP32(m_row[ik]);
                    if (mv == -INFINITY) {
                        dst_row[ik] = -INFINITY;
                        continue;
                    }
                    live[nl] = ik;
                    lmv[nl]  = mv;
                    nl++;
                }
                int j = 0;
                for (; j + 1 < nl; j += 2) {
                    const float * ka = key(live[j]);
                    const float * kc = key(live[j + 1]);
                    __m128 sa = _mm_setzero_ps();
                    __m128 sc = _mm_setzero_ps();
                    for (int h = 0; h < n_head; ++h) {
                        float qa, qc;
                        mc_li_dot2_f32(n_embd, (const float *) (q_tok + h*q->nb[1]), ka, kc, &qa, &qc);
                        sa = _mm_fmadd_ss(_mm_set_ss(MAX(qa, 0.0f)), _mm_set_ss(w_row[h]), sa);
                        sc = _mm_fmadd_ss(_mm_set_ss(MAX(qc, 0.0f)), _mm_set_ss(w_row[h]), sc);
                    }
                    dst_row[live[j]]     = _mm_cvtss_f32(sa) + lmv[j];
                    dst_row[live[j + 1]] = _mm_cvtss_f32(sc) + lmv[j + 1];
                }
                if (j < nl) {
                    const float * ka = key(live[j]);
                    __m128 sa = _mm_setzero_ps();
                    for (int h = 0; h < n_head; ++h) {
                        const float qa = mc_li_dot_f32(n_embd, (const float *) (q_tok + h*q->nb[1]), ka);
                        sa = _mm_fmadd_ss(_mm_set_ss(MAX(qa, 0.0f)), _mm_set_ss(w_row[h]), sa);
                    }
                    dst_row[live[j]] = _mm_cvtss_f32(sa) + lmv[j];
                }
            };
            int t = 0;
            if (mc_li_tile_enabled()) {
                const int nk4 = nk & ~3;
                for (; t + 1 < n_tokens; t += 2) {
                    const ggml_fp16_t * m_row[2] = { m_row_of(t), m_row_of(t + 1) };
                    float * dst_row[2] = { dst_row_of(t), dst_row_of(t + 1) };
                    const float * w_row[2] = { w_row_of(t), w_row_of(t + 1) };
                    const char * q_tok[2] = { (const char *) q->data + t*q->nb[2] + s*q->nb[3],
                                              (const char *) q->data + (t + 1)*q->nb[2] + s*q->nb[3] };
                    for (int j = 0; j < nk4; j += 4) {
                        const int ik = kb + j;
                        float mv[2][4];
                        bool any = false;
                        for (int tt = 0; tt < 2; ++tt) {
                            for (int jj = 0; jj < 4; ++jj) {
                                mv[tt][jj] = GGML_CPU_FP16_TO_FP32(m_row[tt][ik + jj]);
                                any |= mv[tt][jj] != -INFINITY;
                            }
                        }
                        if (!any) {
                            for (int tt = 0; tt < 2; ++tt) {
                                for (int jj = 0; jj < 4; ++jj) {
                                    dst_row[tt][ik + jj] = -INFINITY;
                                }
                            }
                            continue;
                        }
                        const float * kr[4] = { key(ik), key(ik + 1), key(ik + 2), key(ik + 3) };
                        const __m256 sc = mc_li_tile_scores(n_embd, n_head, q_tok[0], q_tok[1], q->nb[1], kr, w_row[0], w_row[1]);
                        float sv[8];
                        _mm256_storeu_ps(sv, sc);
                        for (int tt = 0; tt < 2; ++tt) {
                            for (int jj = 0; jj < 4; ++jj) {
                                dst_row[tt][ik + jj] = mv[tt][jj] == -INFINITY ? -INFINITY : sv[4*tt + jj] + mv[tt][jj];
                            }
                        }
                    }
                    if (nk4 < nk) {
                        token_keys(t, nk4);
                        token_keys(t + 1, nk4);
                    }
                }
            }
            for (; t < n_tokens; ++t) {
                token_keys(t, 0);
            }
        }
    }
}
#endif

// modchip: MODCHIP_LI_I8. The scores of a prefill ubatch in int8 on the q8_0 keys of the cache as they are stored (no
// conversion to f32): the queries of two tokens are quantized like q8_0 rows (one scale per head and 32 values) and laid
// out with the 2 x 4 heads in the 8 lanes, 4 values per lane; a key gives 4 of its bytes to every lane and one vpdpbusd
// adds 4 products for the 8 (token, head) pairs. vpdpbusd wants an unsigned operand: key ^ 0x80 = key + 128, kept in
// that form for the 16 keys of a block, and 128 times the sum of the query values of the block is taken off after. Per
// 32 values the int32 sums become float once, times the two scales; then max(dot, 0) * w and the sum over the heads.
// The keys are exact and the queries are rounded to 8 bits, so the scores, and with them a few of the selected pools,
// CHANGE. 0: off; unset or 1: on without AVX-512; 2: on everywhere. Needs the lazy gather on q8_0 keys, 4 heads,
// a head size multiple of 32 up to 256, one stream and at least 16 tokens (decode keeps the f32 scores).
#if GGML_HC_USE_AVX2 && defined(__AVXVNNI__)
#define MC_LI_I8_BUILT 1
static bool mc_li_i8_enabled(void) {
    static const bool en = [] {
        const char * e = getenv("MODCHIP_LI_I8");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        return v == 2 || (v == 1 && !ggml_cpu_has_avx512());
    }();
    return en;
}

static bool mc_li_i8_ok(const ggml_tensor * dst, const ggml_tensor * lz) {
    const ggml_tensor * q = dst->src[0];
    return lz != nullptr && lz->src[0]->type == GGML_TYPE_Q8_0 && q->ne[1] == 4 && q->ne[0] % 32 == 0 && q->ne[0] <= 256 &&
           q->ne[3] == 1 && q->ne[2] >= 16 && mc_li_i8_enabled();
}

static void mc_lightning_indexer_i8(const ggml_tensor * dst, int ith, int nth, const ggml_tensor * lz, struct ggml_threadpool * tp) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    const int n_embd   = q->ne[0];
    const int n_tokens = q->ne[2];
    const int nr       = k->ne[2];
    const int nb       = n_embd/32;
    const int nst      = n_embd/4;
    const int n_pairs  = (n_tokens + 1)/2;

    const int kbs  = MAX(1, MIN(MC_LI_KB, nr/(4*nth)));
    const int n_kb = (nr + kbs - 1)/kbs;

    // the queries of this ubatch: [pair][step][lane = t0 h0..3, t1 h0..3][4] int8, the scales and 128 * the block sums
    static thread_local std::vector<int8_t>  tl_qt;
    static thread_local std::vector<int32_t> tl_qo;
    static thread_local std::vector<float>   tl_dq;
    static thread_local std::vector<uint8_t> tl_kx;
    tl_qt.resize((size_t) n_pairs*nst*32);
    tl_qo.resize((size_t) n_pairs*nb*8);
    tl_dq.resize((size_t) n_pairs*nb*8);
    tl_kx.resize((size_t) MC_LI_KB*nst*32 + 64);
    for (int p = 0; p < n_pairs; ++p) {
        int8_t  * qt = tl_qt.data() + (size_t) p*nst*32;
        int32_t * qo = tl_qo.data() + (size_t) p*nb*8;
        float   * dq = tl_dq.data() + (size_t) p*nb*8;
        for (int l = 0; l < 8; ++l) {
            const int t = MIN(2*p + (l >> 2), n_tokens - 1);
            const float * x = (const float *) ((const char *) q->data + t*q->nb[2] + (l & 3)*q->nb[1]);
            for (int b = 0; b < nb; ++b) {
                const __m256 sign = _mm256_set1_ps(-0.0f);
                __m256 v[4];
                __m256 am = _mm256_setzero_ps();
                for (int u = 0; u < 4; ++u) {
                    v[u] = _mm256_loadu_ps(x + 32*b + 8*u);
                    am = _mm256_max_ps(am, _mm256_andnot_ps(sign, v[u]));
                }
                __m128 a4 = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
                a4 = _mm_max_ps(a4, _mm_movehl_ps(a4, a4));
                a4 = _mm_max_ss(a4, _mm_movehdup_ps(a4));
                const float amax = _mm_cvtss_f32(a4);
                const __m256 is = _mm256_set1_ps(amax > 0.0f ? 127.0f/amax : 0.0f);
                dq[b*8 + l] = amax/127.0f;
                __m256i sum = _mm256_setzero_si256();
                int32_t iv[32];
                for (int u = 0; u < 4; ++u) {
                    const __m256i r = _mm256_cvtps_epi32(_mm256_mul_ps(v[u], is));
                    _mm256_storeu_si256((__m256i *) (iv + 8*u), r);
                    sum = _mm256_add_epi32(sum, r);
                }
                __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x55));
                qo[b*8 + l] = 128*_mm_cvtsi128_si32(s4);
                for (int i = 0; i < 32; ++i) {
                    qt[(size_t) (b*8 + i/4)*32 + l*4 + (i & 3)] = (int8_t) iv[i];
                }
            }
        }
    }

    uint8_t * kx = (uint8_t *) (((uintptr_t) tl_kx.data() + 31) & ~(uintptr_t) 31);
    const __m256i c80 = _mm256_set1_epi8((char) 0x80);

    for (int ib = ith; ib < n_kb; ib = tp != nullptr ? ggml_threadpool_chunk_add(tp, 1) : ib + nth) {
        const int kb = ib*kbs;
        const int nk = MIN(kbs, nr - kb);
        float dk[MC_LI_KB][8];
        bool  have[MC_LI_KB] = {};
        // key j of the block: ^ 0x80 and 4 bytes in every lane per step, the first time a token needs it
        auto key = [&](int j) {
            if (!have[j]) {
                const block_q8_0 * src = (const block_q8_0 *) mc_li_lazy_row(lz, kb + j);
                for (int b = 0; b < nb; ++b) {
                    dk[j][b] = GGML_CPU_FP16_TO_FP32(src[b].d);
                    for (int st = 0; st < 8; ++st) {
                        int32_t v4;
                        memcpy(&v4, src[b].qs + 4*st, sizeof(v4));
                        _mm256_storeu_si256((__m256i *) (kx + ((size_t) j*nst + b*8 + st)*32), _mm256_xor_si256(_mm256_set1_epi32(v4), c80));
                    }
                }
                have[j] = true;
            }
        };
        for (int p = 0; p < n_pairs; ++p) {
            const int t0 = 2*p;
            const int t1 = MIN(t0 + 1, n_tokens - 1);
            const ggml_fp16_t * m0 = (const ggml_fp16_t *) ((const char *) m->data + t0*m->nb[1]);
            const ggml_fp16_t * m1 = (const ggml_fp16_t *) ((const char *) m->data + t1*m->nb[1]);
            float * d0r = (float *) ((char *) dst->data + t0*dst->nb[1]);
            float * d1r = (float *) ((char *) dst->data + t1*dst->nb[1]);
            const __m256 wv = _mm256_setr_m128(_mm_loadu_ps((const float *) ((const char *) w->data + t0*w->nb[1])),
                                               _mm_loadu_ps((const float *) ((const char *) w->data + t1*w->nb[1])));
            const int8_t  * qt = tl_qt.data() + (size_t) p*nst*32;
            const int32_t * qo = tl_qo.data() + (size_t) p*nb*8;
            const float   * dq = tl_dq.data() + (size_t) p*nb*8;
            for (int j = 0; j < nk; j += 2) {
                const int ja = j;
                const int jb = MIN(j + 1, nk - 1);
                const float mv[4] = { GGML_CPU_FP16_TO_FP32(m0[kb + ja]), GGML_CPU_FP16_TO_FP32(m0[kb + jb]),
                                      GGML_CPU_FP16_TO_FP32(m1[kb + ja]), GGML_CPU_FP16_TO_FP32(m1[kb + jb]) };
                if (mv[0] == -INFINITY && mv[1] == -INFINITY && mv[2] == -INFINITY && mv[3] == -INFINITY) {
                    d0r[kb + ja] = -INFINITY; d0r[kb + jb] = -INFINITY;
                    d1r[kb + ja] = -INFINITY; d1r[kb + jb] = -INFINITY;
                    continue;
                }
                key(ja);
                key(jb);
                const uint8_t * ka = kx + (size_t) ja*nst*32;
                const uint8_t * kc = kx + (size_t) jb*nst*32;
                __m256 da = _mm256_setzero_ps();
                __m256 dc = _mm256_setzero_ps();
                for (int b = 0; b < nb; ++b) {
                    __m256i aa = _mm256_setzero_si256();
                    __m256i ac = _mm256_setzero_si256();
                    for (int st = 0; st < 8; ++st) {
                        const __m256i qv = _mm256_loadu_si256((const __m256i *) (qt + (b*8 + st)*32));
                        aa = _mm256_dpbusd_avx_epi32(aa, _mm256_loadu_si256((const __m256i *) (ka + (b*8 + st)*32)), qv);
                        ac = _mm256_dpbusd_avx_epi32(ac, _mm256_loadu_si256((const __m256i *) (kc + (b*8 + st)*32)), qv);
                    }
                    const __m256i off = _mm256_loadu_si256((const __m256i *) (qo + b*8));
                    const __m256  dqv = _mm256_loadu_ps(dq + b*8);
                    da = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(aa, off)), _mm256_mul_ps(dqv, _mm256_set1_ps(dk[ja][b])), da);
                    dc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(ac, off)), _mm256_mul_ps(dqv, _mm256_set1_ps(dk[jb][b])), dc);
                }
                da = _mm256_mul_ps(_mm256_max_ps(da, _mm256_setzero_ps()), wv);
                dc = _mm256_mul_ps(_mm256_max_ps(dc, _mm256_setzero_ps()), wv);
                // lanes [t0 h0..3 | t1 h0..3] of the two keys -> [ka t0, kc t0, .. | ka t1, kc t1, ..]
                const __m256 h = _mm256_hadd_ps(da, dc);
                float o[8];
                _mm256_storeu_ps(o, _mm256_hadd_ps(h, h));
                d1r[kb + ja] = mv[2] == -INFINITY ? -INFINITY : o[4] + mv[2];
                d1r[kb + jb] = mv[3] == -INFINITY ? -INFINITY : o[5] + mv[3];
                d0r[kb + ja] = mv[0] == -INFINITY ? -INFINITY : o[0] + mv[0];
                d0r[kb + jb] = mv[1] == -INFINITY ? -INFINITY : o[1] + mv[1];
            }
        }
    }
}
#else
#define MC_LI_I8_BUILT 0
#endif

void ggml_compute_forward_lightning_indexer(
        const ggml_compute_params * params,
        ggml_tensor * dst) {

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(   q->type == GGML_TYPE_F32);
    GGML_ASSERT(   w->type == GGML_TYPE_F32);
    GGML_ASSERT(   m->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    GGML_ASSERT( nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nbq0 == ggml_type_size(  q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(  k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(  w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(  m->type));

    const int n_embd    = q->ne[0];
    const int n_head    = q->ne[1];
    const int n_tokens  = q->ne[2];
    const int n_stream  = q->ne[3];
    const int n_kv      = k->ne[2];

    ggml_to_float_t const k_to_float = ggml_get_type_traits(k->type)->to_float;
    GGML_ASSERT((k->type == GGML_TYPE_F32 || k_to_float) && "lightning indexer: unsupported K-type");

    const int nr  = n_kv;
    const int ith = params->ith;
    const int nth = params->nth;

    // (temporary) buffer for K converted to float
    float * k_row_f32 = (float *) params->wdata + ith*(1*n_embd + CACHE_LINE_SIZE_F32);

    // rows per thread
    const int dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int ir0 = dr*ith;
    const int ir1 = MIN(ir0 + dr, nr);

    const ggml_tensor * lz = mc_li_lazy_rows(k);
#if GGML_HC_USE_AVX2
    if (k->type == GGML_TYPE_F32 && n_embd % 32 == 0 && mc_li_block_enabled()) {
        struct ggml_threadpool * tp = nullptr;
        if (nth > 1 && mc_li_dyn_enabled()) {
            tp = params->threadpool;
            if (ith == 0) {
                ggml_threadpool_chunk_set(tp, nth);
            }
            ggml_barrier(tp);
        }
#if MC_LI_I8_BUILT
        if (mc_li_i8_ok(dst, lz)) {
            mc_lightning_indexer_i8(dst, ith, nth, lz, tp);
            return;
        }
#endif
        mc_lightning_indexer_blocked(dst, ith, nth, lz, tp);
        return;
    }
#endif
    if (lz != nullptr) {
        // the other paths read the gathered rows: write them as GET_ROWS would have
        ggml_to_float_t const tf = lz->src[0]->type == GGML_TYPE_F32 ? nullptr : ggml_get_type_traits(lz->src[0]->type)->to_float;
        const int64_t n_rows = lz->src[1]->ne[0];
        const int64_t dr_g   = (n_rows + nth - 1)/nth;
        for (int64_t i = dr_g*ith; i < MIN(n_rows, dr_g*(ith + 1)); ++i) {
            const char * src = mc_li_lazy_row(lz, i);
            float * out = (float *) ((char *) lz->data + i*lz->nb[1]);
            if (tf != nullptr) {
                tf(src, out, n_embd);
            } else {
                memcpy(out, src, n_embd*sizeof(float));
            }
        }
        ggml_barrier(params->threadpool);
    }

    static const bool use_fast_idx = []() {
        const char * e = std::getenv("MODCHIP_FAST_IDX");
        return !(e && e[0] != '\0' && std::atoi(e) == 0);
    }();

    if (use_fast_idx) {
        for (int s = 0; s < n_stream; ++s) {
            // L1D Key-Stationary Lightning Indexer: dequantize each key ik ONCE into L1D (512B)
            // and skip -INFINITY mask entries BEFORE k_to_float (0.0000 bit-identical).
            for (int ik = ir0; ik < ir1; ++ik) {
                bool k_ready = false;
                float * k_cur_f32 = k_row_f32;
                for (int t = 0; t < n_tokens; ++t) {
                    const ggml_fp16_t * m_row   = (const ggml_fp16_t *) ((const char *) m->data   + t*nbm1 + (s%nem3)*nbm3);
                    float             * dst_row =       (float *)       ((char *)       dst->data + t*nb1  +        s*nb3 );
                    const float mv = GGML_CPU_FP16_TO_FP32(m_row[ik]);
                    if (mv == -INFINITY) {
                        dst_row[ik] = -INFINITY;
                        continue;
                    }
                    if (!k_ready) {
                        char * k_row = (char *) k->data + ik*nbk2 + s*nbk3;
                        if (k_to_float) {
                            k_to_float(k_row, k_row_f32, n_embd);
                            k_cur_f32 = k_row_f32;
                        } else {
                            k_cur_f32 = (float *) k_row;
                        }
                        k_ready = true;
                    }
                    const float * w_row = (const float *) ((const char *) w->data + t*nbw1 + s*nbw3);
                    float score = 0.0f;
                    for (int h = 0; h < n_head; ++h) {
                        float qk = 0.0f;
                        const float * q_row = (const float *) ((const char *) q->data + h*nbq1 + t*nbq2 + s*nbq3);
                        ggml_vec_dot_f32(n_embd, &qk, 0, q_row, 0, k_cur_f32, 0, 1);
                        score += MAX(qk, 0.0f) * w_row[h];
                    }
                    dst_row[ik] = score + mv;
                }
            }
        }
        return;
    }

    for (int s = 0; s < n_stream; ++s) {
        for (int t = 0; t < n_tokens; ++t) {
            const float       *   w_row =       (float *) ((char *)   w->data + t*nbw1 +        s*nbw3);
            const ggml_fp16_t *   m_row = (ggml_fp16_t *) ((char *)   m->data + t*nbm1 + (s%nem3)*nbm3);
            float             * dst_row =       (float *) ((char *) dst->data + t*nb1  +        s*nb3 );
            for (int ik = ir0; ik < ir1; ++ik) {
                char * k_row = (char *) k->data + ik*nbk2 + s*nbk3;
                if (k_to_float) {
                    k_to_float(k_row, k_row_f32, n_embd);
                } else {
                    k_row_f32 = (float *) k_row;
                }
                float score = 0.0f;
                for (int h = 0; h < n_head; ++h) {
                    // dot product of q and k for head h
                    float qk = 0.0f;
                    const float * q_row = (float *) ((char *) q->data + h*nbq1 + t*nbq2 + s*nbq3);
                    ggml_vec_dot_f32(n_embd, &qk, 0, q_row, 0, k_row_f32, 0, 1);
                    // ReLU and weights (prescaled)
                    score += MAX(qk, 0.0f) * w_row[h];
                }
                // apply mask
                dst_row[ik] = score + GGML_CPU_FP16_TO_FP32(m_row[ik]);
            }
        }
    }
}

// modchip: MODCHIP_F32W_BF16. An F32 weight whose values are all bf16 (the low 16 bits of every float are zero, as in
// the qwen4exp MoE router ffn_gate_inp) is also kept as bf16, and matmuls with 1-8 columns read that copy: half the
// bytes. Each bf16 widens back to the same float and the dots keep the order of the path they replace (the 4 chains
// and GGML_F32x8_REDUCE of ggml_vec_dot_f32, or one chain and hsum per output in the tinyBLAS f32 tiles), so the
// output is bit-identical. Unset or 1: on for AVX2 hosts without AVX-512; 0: off; 2: on every AVX2 host; 3: the stock
// path runs and every value is compared with the bf16 path (mismatches to stderr).
#if defined(__AVX2__) && defined(__FMA__)
// modchip (diagnostic): MODCHIP_MM_EXACT_ACT=<regex>: the MUL_MAT / MUL_MAT_ID whose quantized weight has a name the
// regex finds are computed with the F32 activations as they are against the weights dequantized with to_float, so no
// activation is rounded to 8 bits (ggml_compute_forward_mul_mat_exact in ggml-cpu.c). Slow; off unless set.
// MODCHIP_MM_EXACT_ACT_LOG=1 prints every quantized weight once with what was done with it.
static const char * mc_exact_act_env() {
    static const char * e = []() -> const char * {
        const char * v = getenv("MODCHIP_MM_EXACT_ACT");
        return (v != nullptr && v[0] != '\0') ? v : nullptr;
    }();
    return e;
}

bool ggml_mc_exact_act_on(void) {
    return mc_exact_act_env() != nullptr;
}

// why_not: nullptr, or the reason the node cannot take the exact path (only logged)
bool ggml_mc_exact_act_name(const char * name, const char * why_not) {
    static std::mutex mtx;
    static std::unordered_map<std::string, bool> seen;
    static const std::regex re(mc_exact_act_env() ? mc_exact_act_env() : "$^");
    static const bool do_log = []() { const char * v = getenv("MODCHIP_MM_EXACT_ACT_LOG"); return v != nullptr && atoi(v) != 0; }();
    std::lock_guard<std::mutex> lock(mtx);
    const std::string key(name);
    auto it = seen.find(key);
    if (it != seen.end()) {
        return it->second && why_not == nullptr;
    }
    const bool m = std::regex_search(key, re);
    seen.emplace(key, m);
    if (do_log) {
        fprintf(stderr, "mm_exact_act: %s %s%s\n", !m ? "quant" : (why_not ? "SKIP " : "exact"), name, (m && why_not) ? why_not : "");
    }
    return m && why_not == nullptr;
}

// MODCHIP_MM_EXACT_ACT_SIM_RE=<regex>: the weights whose exact matmul gets the simulated rounding of
// MODCHIP_MM_EXACT_ACT_SIM (all of them when unset)
bool ggml_mc_exact_sim_name(const char * name) {
    static const char * e = []() -> const char * {
        const char * v = getenv("MODCHIP_MM_EXACT_ACT_SIM_RE");
        return (v != nullptr && v[0] != '\0') ? v : nullptr;
    }();
    if (e == nullptr) {
        return true;
    }
    static std::mutex mtx;
    static std::unordered_map<std::string, bool> seen;
    static const std::regex re(e);
    std::lock_guard<std::mutex> lock(mtx);
    const std::string key(name);
    auto it = seen.find(key);
    if (it != seen.end()) {
        return it->second;
    }
    const bool m = std::regex_search(key, re);
    seen.emplace(key, m);
    return m;
}

int ggml_mc_f32w_bf16_mode(void) {
    static const int mode = [] {
        const char * e = getenv("MODCHIP_F32W_BF16");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        if (v == 3) {
            return 3;
        }
#if defined(__AVX512F__)
        return v == 2 ? 1 : 0;
#else
        return v >= 1 ? 1 : 0;
#endif
    }();
    return mode;
}

namespace {
struct mc_bf16_shadow {
    const void *          data;
    ggml_backend_buffer_t buf;
    size_t                buf_size;
    int64_t               ne0;
    int64_t               ne1;
    float                 head[16];
    std::vector<uint16_t> bf; // empty: some value is not a bf16
};
// the copies are published in slots that the threads read without a lock (one lock per call and thread cost more
// than the bytes saved) and are never freed: an entry whose tensor is gone is replaced by a newer slot
constexpr int                        MC_BF16_SLOTS = 1024;
std::atomic<mc_bf16_shadow *>        mc_bf16_slots[MC_BF16_SLOTS];
std::atomic<int>                     mc_bf16_nslots{0};
std::mutex                           mc_bf16_shadow_mtx;
}

// the newest slot of w->data: 1 it matches w, 0 it is stale, -1 none
static int mc_bf16_shadow_find(const ggml_tensor * w, const float * head, size_t buf_size, const uint16_t ** out) {
    for (int i = mc_bf16_nslots.load(std::memory_order_acquire) - 1; i >= 0; --i) {
        const mc_bf16_shadow * e = mc_bf16_slots[i].load(std::memory_order_acquire);
        if (e == nullptr || e->data != w->data) {
            continue;
        }
        if (e->buf == w->buffer && e->buf_size == buf_size && e->ne0 == w->ne[0] && e->ne1 == w->ne[1] &&
                memcmp(e->head, head, 16*sizeof(float)) == 0) {
            *out = e->bf.empty() ? nullptr : e->bf.data();
            return 1;
        }
        return 0;
    }
    return -1;
}

// the bf16 copy of w, made on first use; nullptr if a value of w is not a bf16
static const uint16_t * mc_bf16_shadow_get(const ggml_tensor * w) {
    float head[16];
    memcpy(head, w->data, sizeof(head));
    const size_t buf_size = ggml_backend_buffer_get_size(w->buffer);
    const uint16_t * r = nullptr;
    if (mc_bf16_shadow_find(w, head, buf_size, &r) == 1) {
        return r;
    }
    std::lock_guard<std::mutex> lock(mc_bf16_shadow_mtx);
    if (mc_bf16_shadow_find(w, head, buf_size, &r) == 1) {
        return r;
    }
    const int n_slots = mc_bf16_nslots.load(std::memory_order_relaxed);
    if (n_slots >= MC_BF16_SLOTS) {
        return nullptr;
    }
    auto * e = new mc_bf16_shadow();
    e->data     = w->data;
    e->buf      = w->buffer;
    e->buf_size = buf_size;
    e->ne0      = w->ne[0];
    e->ne1      = w->ne[1];
    memcpy(e->head, head, sizeof(head));
    const int64_t    n = w->ne[0]*w->ne[1];
    const uint32_t * u = (const uint32_t *) w->data;
    bool ok = true;
    for (int64_t i = 0; i < n && ok; ++i) {
        ok = (u[i] & 0xFFFFu) == 0;
    }
    if (ok) {
        e->bf.resize((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            e->bf[(size_t) i] = (uint16_t) (u[i] >> 16);
        }
    }
    mc_bf16_slots[n_slots].store(e, std::memory_order_release);
    mc_bf16_nslots.store(n_slots + 1, std::memory_order_release);
    return ok ? e->bf.data() : nullptr;
}

static inline __m256 mc_bf16x8_to_f32(const uint16_t * p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *) p)), 16));
}

// ggml_vec_dot_f32 (AVX: 4 accumulators of 8 lanes over steps of 32, GGML_F32x8_REDUCE) of a bf16 row with y
static inline float mc_dot_bf16w_vec(int64_t n, const uint16_t * w, const float * y) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    for (int64_t i = 0; i < n; i += 32) {
        s0 = _mm256_fmadd_ps(mc_bf16x8_to_f32(w + i),      _mm256_loadu_ps(y + i),      s0);
        s1 = _mm256_fmadd_ps(mc_bf16x8_to_f32(w + i + 8),  _mm256_loadu_ps(y + i + 8),  s1);
        s2 = _mm256_fmadd_ps(mc_bf16x8_to_f32(w + i + 16), _mm256_loadu_ps(y + i + 16), s2);
        s3 = _mm256_fmadd_ps(mc_bf16x8_to_f32(w + i + 24), _mm256_loadu_ps(y + i + 24), s3);
    }
    s0 = _mm256_add_ps(s0, s2);
    s1 = _mm256_add_ps(s1, s3);
    s0 = _mm256_add_ps(s0, s1);
    const __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    const __m128 t1 = _mm_hadd_ps(t0, t0);
    return _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
}

// the tinyBLAS f32 hsum
static inline float mc_hsum_tinyblas(__m256 v) {
    __m128 x = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}

// rows [r0, r1) x N columns as the tinyBLAS f32 tiles: per output one 8-lane FMA chain over k in steps of 8, then hsum
template <int N>
static void mc_rows_bf16w_tiny(int64_t r0, int64_t r1, int64_t k, const uint16_t * wb, const float * y, int64_t ldy,
                               float * c, int64_t ldc) {
    for (int64_t r = r0; r < r1; ++r) {
        const uint16_t * w = wb + r*k;
        __m256 acc[N];
        for (int j = 0; j < N; ++j) {
            acc[j] = _mm256_setzero_ps();
        }
        for (int64_t l = 0; l < k; l += 8) {
            const __m256 a = mc_bf16x8_to_f32(w + l);
            for (int j = 0; j < N; ++j) {
                acc[j] = _mm256_fmadd_ps(a, _mm256_loadu_ps(y + j*ldy + l), acc[j]);
            }
        }
        for (int j = 0; j < N; ++j) {
            c[j*ldc + r] = mc_hsum_tinyblas(acc[j]);
        }
    }
}

static void mc_rows_bf16w(int64_t r0, int64_t r1, const ggml_tensor * dst, const uint16_t * wb, bool tiny) {
    const ggml_tensor * src1 = dst->src[1];
    const int64_t k   = src1->ne[0];
    const int64_t n   = src1->ne[1];
    const int64_t ldy = (int64_t) (src1->nb[1]/sizeof(float));
    const int64_t ldc = (int64_t) (dst->nb[1]/sizeof(float));
    const float * y   = (const float *) src1->data;
    float       * c   = (float *) dst->data;
    if (!tiny) {
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t r = r0; r < r1; ++r) {
                c[j*ldc + r] = mc_dot_bf16w_vec(k, wb + r*k, y + j*ldy);
            }
        }
        return;
    }
    switch (n) {
        case 2: mc_rows_bf16w_tiny<2>(r0, r1, k, wb, y, ldy, c, ldc); break;
        case 3: mc_rows_bf16w_tiny<3>(r0, r1, k, wb, y, ldy, c, ldc); break;
        case 4: mc_rows_bf16w_tiny<4>(r0, r1, k, wb, y, ldy, c, ldc); break;
        case 5: mc_rows_bf16w_tiny<5>(r0, r1, k, wb, y, ldy, c, ldc); break;
        case 6: mc_rows_bf16w_tiny<6>(r0, r1, k, wb, y, ldy, c, ldc); break;
        case 7: mc_rows_bf16w_tiny<7>(r0, r1, k, wb, y, ldy, c, ldc); break;
        case 8: mc_rows_bf16w_tiny<8>(r0, r1, k, wb, y, ldy, c, ldc); break;
        default: GGML_ABORT("mc_rows_bf16w: bad column count");
    }
}

// the matmul shape the bf16 path takes (the weight values are checked in mc_bf16_shadow_get)
static bool mc_f32w_bf16_shape_ok(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        dst->src[2] == nullptr && src0->buffer != nullptr &&
        ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_is_contiguous(src0) && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src0->ne[0] % 32 == 0 && src0->ne[0]*src0->ne[1] >= 65536 && src1->ne[0] == src0->ne[0] &&
        src1->ne[1] >= 1 && src1->ne[1] <= 8 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) && dst->ne[0] == src0->ne[1];
}

bool ggml_mc_f32w_bf16_eligible(const struct ggml_tensor * dst) {
    return mc_f32w_bf16_shape_ok(dst) && mc_bf16_shadow_get(dst->src[0]) != nullptr;
}

bool ggml_mc_mul_mat_f32w_bf16(const struct ggml_compute_params * params, struct ggml_tensor * dst, bool tiny) {
    if (!mc_f32w_bf16_shape_ok(dst)) {
        return false;
    }
    const uint16_t * wb = mc_bf16_shadow_get(dst->src[0]);
    if (wb == nullptr) {
        return false;
    }
    const int ith = params->ith;
    const int nth = params->nth;
    struct ggml_threadpool * tp = params->threadpool;
    if (nth > 1) {
        if (ith == 0) {
            ggml_threadpool_chunk_set(tp, nth);
        }
        ggml_barrier(tp);
    }
    const int64_t m  = dst->src[0]->ne[1];
    const int64_t rb = 8;
    const int64_t nchunk = (m + rb - 1)/rb;
    for (int64_t ch = ith; ch < nchunk; ch = nth > 1 ? ggml_threadpool_chunk_add(tp, 1) : ch + 1) {
        mc_rows_bf16w(ch*rb, std::min(m, ch*rb + rb), dst, wb, tiny);
    }
    return true;
}

void ggml_mc_f32w_bf16_check(const struct ggml_tensor * dst, bool tiny) {
    static std::atomic<int64_t> n_calls{0};
    static std::atomic<int64_t> n_bad_calls{0};
    static std::atomic<int64_t> n_values{0};
    const uint16_t * wb = mc_bf16_shadow_get(dst->src[0]);
    if (wb == nullptr) {
        return;
    }
    const int64_t m   = dst->src[0]->ne[1];
    const int64_t n   = dst->src[1]->ne[1];
    const int64_t ldc = (int64_t) (dst->nb[1]/sizeof(float));
    std::vector<float> ref((size_t) (n*ldc));
    ggml_tensor tmp = *dst;
    tmp.data = ref.data();
    mc_rows_bf16w(0, m, &tmp, wb, tiny);
    int64_t bad = 0;
    for (int64_t j = 0; j < n; ++j) {
        bad += memcmp(ref.data() + j*ldc, (const float *) dst->data + j*ldc, (size_t) m*sizeof(float)) != 0 ? 1 : 0;
    }
    const int64_t calls = ++n_calls;
    n_values += m*n;
    if (bad != 0) {
        const int64_t nb = ++n_bad_calls;
        if (nb <= 20) {
            fprintf(stderr, "[MODCHIP_F32W_BF16 check] %s: %lld x %lld (%s): %lld columns differ\n", dst->name,
                    (long long) m, (long long) n, tiny ? "tinyBLAS order" : "vec_dot order", (long long) bad);
        }
    }
    if (calls % 1000 == 0) {
        fprintf(stderr, "[MODCHIP_F32W_BF16 check] %lld calls, %lld values, %lld calls with differences\n",
                (long long) calls, (long long) n_values.load(), (long long) n_bad_calls.load());
    }
}
#endif
