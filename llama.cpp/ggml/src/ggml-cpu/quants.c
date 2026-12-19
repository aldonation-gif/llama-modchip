#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "vec.h"
#include "ggml-quants.h"
#include "quants.h"

#include "arch-fallback.h"
#include "../vq3_codebook.h"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <string.h>
#include <assert.h>
#include <float.h>
#include <stdlib.h> // for qsort
#include <stdio.h>  // for GGML_ASSERT

#define GROUP_MAX_EPS 1e-15f
#define GROUP_MAX_EPS_IQ3_XXS 1e-8f
#define GROUP_MAX_EPS_IQ2_S 1e-8f
#define GROUP_MAX_EPS_IQ1_M 1e-7f
#define GROUP_MAX_EPS_IQ1_S 1e-12f

#define UNUSED GGML_UNUSED

void quantize_row_q1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q1_0_ref(x, y, k);
}

void quantize_row_q2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q2_0_ref(x, y, k);
}

void quantize_row_ptq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_ptq1_0_ref(x, y, k);
}

void quantize_row_q4_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_0_ref(x, y, k);
}

void quantize_row_q4_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_1_ref(x, y, k);
}

void quantize_row_q5_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_0_ref(x, y, k);
}

void quantize_row_q5_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_1_ref(x, y, k);
}

void quantize_row_q8_0_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_0_ref(x, y, k);
}

void quantize_row_q8_1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_1_ref(x, y, k);
}

void quantize_row_mxfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_mxfp4_ref(x, y, k);
}

void quantize_row_nvfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_nvfp4_ref(x, y, k);
}

void quantize_row_f8_e4m3(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_f8_e4m3_ref(x, y, k);
}

//
// 2-6 bit quantization in super-blocks
//

//========================- 2-bit (de)-quantization

void quantize_row_q2_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q2_K_ref(x, vy, k);
}

//========================= 3-bit (de)-quantization

void quantize_row_q3_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q3_K_ref(x, vy, k);
}

// ====================== 4-bit (de)-quantization

void quantize_row_q4_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q4_K * GGML_RESTRICT y = vy;
    quantize_row_q4_K_ref(x, y, k);
}

// ====================== 5-bit (de)-quantization

void quantize_row_q5_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q5_K * GGML_RESTRICT y = vy;
    quantize_row_q5_K_ref(x, y, k);
}

// ====================== 6-bit (de)-quantization

void quantize_row_q6_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q6_K * GGML_RESTRICT y = vy;
    quantize_row_q6_K_ref(x, y, k);
}

// ====================== Ternary (de)-quantization (BitNet b1.58 and TriLMs)

void quantize_row_tq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq1_0 * GGML_RESTRICT y = vy;
    quantize_row_tq1_0_ref(x, y, k);
}

void quantize_row_tq2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq2_0 * GGML_RESTRICT y = vy;
    quantize_row_tq2_0_ref(x, y, k);
}

//===================================== Q8_K ==============================================

void quantize_row_q8_K_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_K_ref(x, y, k);
}

//===================================== Dot products =================================

void ggml_vec_dot_q1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q1_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT bits = &x[i].qs[k * 4];
            const int8_t  * GGML_RESTRICT qy   = yb->qs;

            for (int b = 0; b < 4; ++b, qy += 8) {
                const unsigned mask = bits[b];
                sumi_block += ((mask & 0x01) ? qy[0] : -qy[0])
                           +  ((mask & 0x02) ? qy[1] : -qy[1])
                           +  ((mask & 0x04) ? qy[2] : -qy[2])
                           +  ((mask & 0x08) ? qy[3] : -qy[3])
                           +  ((mask & 0x10) ? qy[4] : -qy[4])
                           +  ((mask & 0x20) ? qy[5] : -qy[5])
                           +  ((mask & 0x40) ? qy[6] : -qy[6])
                           +  ((mask & 0x80) ? qy[7] : -qy[7]);
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q2_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK2_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        // group 64: one Q2_0 block (64 weights) maps to two Q8_0 blocks (2 * 32 = 64)
        for (int k = 0; k < 2; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 2 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT qs = &x[i].qs[k * 8];
            const int8_t  * GGML_RESTRICT qy = yb->qs;

            for (int b = 0; b < 8; ++b) {
                const uint8_t byte = qs[b];
                // Extract 4 two-bit values, map {0,1,2,3} -> {-1,0,1,2}
                sumi_block += ((int)((byte >> 0) & 3) - 1) * qy[b*4 + 0];
                sumi_block += ((int)((byte >> 2) & 3) - 1) * qy[b*4 + 1];
                sumi_block += ((int)((byte >> 4) & 3) - 1) * qy[b*4 + 2];
                sumi_block += ((int)((byte >> 6) & 3) - 1) * qy[b*4 + 3];
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q4_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8;
            const int v1 = (x[ib].qs[j] >>   4) - 8;

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += sumi*GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d);
    }

    *s = sumf;
}

// TODO: add WASM SIMD
void ggml_vec_dot_q4_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F);
            const int v1 = (x[ib].qs[j] >>   4);

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_mxfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_MXFP4;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_E8M0_TO_FP32_HALF(x[ib].e);

        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +          0] * kvalues_mxfp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * kvalues_mxfp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

// NVFP4: super-block of 64 elements = 4 sub-blocks of 16 = 2 q8_0 blocks
void ggml_vec_dot_nvfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_NVFP4 == 0);

    const block_nvfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_NVFP4;

    float sumf = 0;

    for (int ib = 0; ib < nb; ++ib) {
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const float d = ggml_ue4m3_to_fp32(x[ib].d[s_idx]);
            const int q8_block = s_idx / 2;
            const int q8_off   = (s_idx % 2) * QK_NVFP4_SUB;
            const float dy = GGML_CPU_FP16_TO_FP32(y[2*ib + q8_block].d);

            int sumi_lo = 0, sumi_hi = 0;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                const uint8_t qv = x[ib].qs[s_idx*(QK_NVFP4_SUB/2) + j];
                sumi_lo += y[2*ib + q8_block].qs[q8_off + j +               0] * kvalues_mxfp4[qv & 0xf];
                sumi_hi += y[2*ib + q8_block].qs[q8_off + j + QK_NVFP4_SUB/2] * kvalues_mxfp4[qv >>  4];
            }

            sumf += dy * d * (sumi_lo + sumi_hi);
        }
    }
    *s = sumf;
}

void ggml_vec_dot_f8_e4m3_f32_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const ggml_fp8_e4m3_t * GGML_RESTRICT x = vx;
    const float * GGML_RESTRICT y = vy;

    float sumf = 0.0f;
    int pos = 0;
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v_intrinsic)
    GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
    const int np = n - n % GGML_F32_STEP;
    for (; pos < np; pos += GGML_F32_STEP) {
        for (int j = 0; j < GGML_F32_ARR; ++j) {
            const int offset = pos + j*GGML_F32_EPR;
            float values[GGML_F32_EPR];
            for (int k = 0; k < GGML_F32_EPR; ++k) {
                values[k] = ggml_table_f32_f8_e4m3[x[offset + k].bits];
            }
            const GGML_F32_VEC ax = GGML_F32_VEC_LOAD(values);
            sum[j] = GGML_F32_VEC_FMA(sum[j], ax, GGML_F32_VEC_LOAD(y + offset));
        }
    }
    GGML_F32_VEC_REDUCE(sumf, sum);
#endif
    for (; pos < n; ++pos) {
        sumf += ggml_table_f32_f8_e4m3[x[pos].bits] * y[pos];
    }
    *s = sumf;
}

void ggml_vec_dot_q5_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh & (1u << (j + 0 ))) >> (j + 0 )) << 4;
            const uint8_t xh_1 = ((qh & (1u << (j + 16))) >> (j + 12));

            const int32_t x0 = (int8_t)(((x[ib].qs[j] & 0x0F) | xh_0) - 16);
            const int32_t x1 = (int8_t)(((x[ib].qs[j] >>   4) | xh_1) - 16);

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d)) * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q5_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_1);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;

            const int32_t x0 = (x[ib].qs[j] & 0xF) | xh_0;
            const int32_t x1 = (x[ib].qs[j] >>  4) | xh_1;

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_q8_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q8_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}

// PTQ1_0 x Q8_0. The trits are stored base-3 interleaved rather than in element
// order, so decode a block into element order first using the same traversal as
// dequantize_row_ptq1_0, so the two stay in step. Four Q8_0 blocks
// cover one 128-wide PTQ1_0 block.
void ggml_vec_dot_ptq1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK_PTQ1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_ptq1_0 * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    static const size_t  stages[3] = {32, 16, 8};

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        int8_t q[QK_PTQ1_0];
        int o = 0;

        size_t j = 0;
        for (size_t st = 0; st < 3; ++st) {
            const size_t c = stages[st];
            for (; j + c <= sizeof(x->qs); j += c) {
                for (size_t nn = 0; nn < 5; ++nn) {
                    for (size_t m = 0; m < c; ++m) {
                        const uint8_t v  = x[i].qs[j + m] * pow3[nn];
                        const int16_t xi = ((uint16_t) v * 3) >> 8;
                        q[o++] = (int8_t) (xi - 1);
                    }
                }
            }
        }
        for (size_t nn = 0; nn < 4; ++nn) {
            for (size_t h = 0; h < sizeof(x->qh); ++h) {
                const uint8_t v  = x[i].qh[h] * pow3[nn];
                const int16_t xi = ((uint16_t) v * 3) >> 8;
                q[o++] = (int8_t) (xi - 1);
            }
        }
        assert(o == QK_PTQ1_0);

        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);
        float sumi = 0.0f;

        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;
            for (int b = 0; b < 32; ++b) {
                sumi_block += (int) q[k*32 + b] * (int) yb->qs[b];
            }
            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_tq1_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq1_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int sum = 0;

        for (size_t j = 0; j < sizeof(x->qs) - sizeof(x->qs) % 32; j += 32) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 32; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*32 + m];
                }
            }
        }
        for (size_t j = sizeof(x->qs) - sizeof(x->qs) % 32; j < sizeof(x->qs); j += 16) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 16; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*16 + m];
                }
            }
        }

        for (size_t l = 0; l < 4; ++l) {
            for (size_t j = 0; j < sizeof(x->qh); ++j) {
                uint8_t q = x[i].qh[j] * pow3[l];
                uint16_t xi = ((uint16_t) q * 3) >> 8;
                sum += (xi - 1) * y[i].qs[sizeof(x->qs)*5 + l*sizeof(x->qh) + j];
            }
        }

        sumf += (float) sum * (GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d);
    }

    *s = sumf;
}

void ggml_vec_dot_tq2_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq2_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int32_t sumi = 0;

        for (size_t j = 0; j < sizeof(x->qs); j += 32) {
            for (size_t l = 0; l < 4; ++l) {
                for (size_t k = 0; k < 32; ++k) {
                    sumi += y[i].qs[j*4 + l*32 + k] * (((x[i].qs[j + k] >> (l*2)) & 3) - 1);
                }
            }
        }

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        sumf += (float) sumi * d;
    }

    *s = sumf;
}

void ggml_vec_dot_q2_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {

        const uint8_t * q2 = x[i].qs;
        const  int8_t * q8 = y[i].qs;
        const uint8_t * sc = x[i].scales;

        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += y[i].bsums[j] * (sc[j] >> 4);
        }

        const float dall = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        int isum = 0;
        int is = 0;
        int d;
        for (int k = 0; k < QK_K/128; ++k) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                d = sc[is++] & 0xF;
                int isuml = 0;
                for (int l =  0; l < 16; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                d = sc[is++] & 0xF;
                isuml = 0;
                for (int l = 16; l < 32; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                shift += 2;
                q8 += 32;
            }
            q2 += 32;
        }
        sumf += dall * isum - dmin * summs;
    }
    *s = sumf;
}

void ggml_vec_dot_q3_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    const block_q3_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    // scalar version
    // This function is written like this so the compiler can manage to vectorize most of it
    // Using -Ofast, GCC and clang manage to produce code that is within a factor of 2 or so from the
    // manually vectorized version above. Every other version I tried would run at least 4 times slower.
    // The ideal situation would be if we could just write the code once, and the compiler would
    // automatically produce the best possible set of machine instructions, instead of us having to manually
    // write vectorized versions for AVX, ARM_NEON, etc.

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    uint32_t auxs[4];
    const int8_t * scales = (const int8_t*)auxs;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].hmask;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) a[l] = q3[l] & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 2) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 4) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 6) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            q3 += 32;
        }
        a = aux8;

        memcpy(auxs, x[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        for (int j = 0; j < QK_K/16; ++j) {
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q4_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            a += 32;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            a += 32; q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q5_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,  size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q6_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q6_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                a[l +  0] = (int8_t)((q4[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                a[l + 32] = (int8_t)((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                a[l + 64] = (int8_t)((q4[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                a[l + 96] = (int8_t)((q4[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            a  += 128;
            q4 += 64;
            qh += 32;
        }
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/16; ++j) {
            int scale = x[i].scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_iq2_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(aux32, q2, 2*sizeof(uint32_t));
            q2 += 4;
            const uint32_t ls = 2*(aux32[1] >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const uint8_t  * GGML_RESTRICT sc = x[i].scales;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const uint16_t ls1 = 2*(sc[ib32] & 0xf) + 1;
            const uint16_t ls2 = 2*(sc[ib32] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls2;
            q2 += 4;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const int8_t  * q8 = y[i].qs;
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = qs + QK_K/8;

        int bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            int ls1 = 1 + 2*(x[i].scales[ib32] & 0xf);
            int ls2 = 1 + 2*(x[i].scales[ib32] >>  4);
            int sumi1 = 0, sumi2 = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi1 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi2 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
            qs += 4;
            signs += 4;
        }

        sumf += d * bsum;
    }

    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq3_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(&aux32, gas, sizeof(uint32_t)); gas += sizeof(uint32_t);
            const uint32_t ls = 2*(aux32 >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3xxs_grid + q3[2*l+0]);
                const uint8_t * grid2 = (const uint8_t *)(iq3xxs_grid + q3[2*l+1]);
                const uint8_t  signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            q3 += 8;
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.25f * sumf;
}

void ggml_vec_dot_iq3_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint8_t * GGML_RESTRICT signs = x[i].signs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const uint32_t ls1 = 2*(x[i].scales[ib32/2] & 0xf) + 1;
            const uint32_t ls2 = 2*(x[i].scales[ib32/2] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+0] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+0] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+1] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+1] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls2;
        }
        sumf += d * bsum;
    }
    *s = sumf;
}

void ggml_vec_dot_iq1_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        int sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = 2*((qh[ib] >> 12) & 7) + 1;
            const int delta = qh[ib] & 0x8000 ? -1 : 1;
            int lsum = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((qh[ib] >> 3*l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) {
                    lsum += q8[j] * grid[j];
                }
                q8 += 8;
            }
            sumi  += ls * lsum;
            sumi1 += ls * delta * (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]);
            qs += 4;
        }

        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d * (sumi + IQ1S_DELTA * sumi1);
    }

    *s = sumf;
}

void ggml_vec_dot_iq1_m_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_m * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    iq1m_scale_t scale;

    int sum1[2], sum2[2], delta[4];

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;

        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

        int sumi1 = 0, sumi2 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            delta[0] = qh[0] & 0x08 ? -1 : 1;
            delta[1] = qh[0] & 0x80 ? -1 : 1;
            delta[2] = qh[1] & 0x08 ? -1 : 1;
            delta[3] = qh[1] & 0x80 ? -1 : 1;
            sum1[0] = sum1[1] = sum2[0] = sum2[1] = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((uint16_t)qh[l/2] << (8 - 4*(l%2))) & 0x700)));
                int lsum1 = 0, lsum2 = 0;
                for (int j = 0; j < 8; ++j) {
                    lsum1 += q8[j] * grid[j];
                    lsum2 += q8[j];
                }
                q8 += 8;
                sum1[l/2] += lsum1;
                sum2[l/2] += lsum2*delta[l];
            }

            const int ls1 = 2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1;
            const int ls2 = 2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1;

            sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
            sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
            qs += 4;
            qh += 2;
        }

        sumf += GGML_CPU_FP16_TO_FP32(scale.f16) * y[i].d * (sumi1 + IQ1M_DELTA * sumi2);
    }

    *s = sumf;
}

void ggml_vec_dot_iq4_nl_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    const int nb = n / QK4_NL;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_FP16_TO_FP32(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL/2; ++j) {
            sumi1 += y[ib].qs[j+       0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j+QK4_NL/2] * kvalues_iq4nl[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void ggml_vec_dot_iq4_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d4d8 = GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d;
        uint16_t h = x[ibl].scales_h;
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint8_t ls1 = (x[ibl].scales_l[ib/2] & 0xf) | ((h << 4) & 0x30);
            const uint8_t ls2 = (x[ibl].scales_l[ib/2] >>  4) | ((h << 2) & 0x30);
            h >>= 4;
            const float d1 = d4d8*(ls1 - 32);
            const float d2 = d4d8*(ls2 - 32);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d1 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
            sumi1 = sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d2 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
        }
    }
    *s = sumf;
}

// modchip: iq4_ks (ik_llama.cpp). vx is one whole row: its f32 scale, then the blocks.
void ggml_vec_dot_iq4_ks_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    float d;
    memcpy(&d, vx, sizeof(float));
    const block_iq4_ks * GGML_RESTRICT x = (const block_iq4_ks *) ((const char *) vx + sizeof(float));
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        int sumb = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = (int) (x[ibl].scales[ib] & 254) - 127;
            const int sh = 4 * (x[ibl].scales[ib] & 1);
            int sumi = 0;
            for (int j = 0; j < 16; ++j) {
                sumi += q8[j+ 0] * (kvalues_iq4nl[qs[j] & 0xf] + sh);
                sumi += q8[j+16] * (kvalues_iq4nl[qs[j] >>  4] + sh);
            }
            sumb += ls * sumi;
            qs += 16;
            q8 += 32;
        }
        sumf += y[ibl].d * sumb;
    }
    *s = d * sumf;
}

#if !(defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64))
void ggml_vec_dot_iq4_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    ggml_vec_dot_iq4_ks_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
}
#endif

// modchip: iq4_k (ik_llama.cpp), see block_iq4_k
void ggml_vec_dot_iq4_k_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq4_k * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        uint16_t extra = x[ibl].extra;
        int sumb = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const uint8_t sh = x[ibl].scales_h[ib/2] >> 4*(ib%2);
            const int ls1 = ((x[ibl].scales_l[ib] & 0xf) | ((sh << 4) & 0x30)) - 32;
            const int ls2 = ((x[ibl].scales_l[ib] >>  4) | ((sh << 2) & 0x30)) - 32;
            const int s1 = 4 * (extra & 1), s2 = 2 * (extra & 2);
            extra >>= 2;
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * (kvalues_iq4nl[qs[j] & 0xf] + s1);
                sumi2 += q8[j+16] * (kvalues_iq4nl[qs[j] >>  4] + s2);
            }
            sumb += ls1 * sumi1 + ls2 * sumi2;
            qs += 16;
            q8 += 32;
        }
        sumf += GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d * sumb;
    }
    *s = sumf;
}

#if !(defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64))
void ggml_vec_dot_iq4_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    ggml_vec_dot_iq4_k_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
}
#endif

void quantize_row_iq4_k(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq4_k(x, y, 1, k, NULL);
}

// modchip: iq5_ks (ik_llama.cpp), see block_iq5_ks. vx is one whole row: its f32 scale, then the blocks.
void ggml_vec_dot_iq5_ks_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    float d;
    memcpy(&d, vx, sizeof(float));
    const block_iq5_ks * GGML_RESTRICT x = (const block_iq5_ks *) ((const char *) vx + sizeof(float));
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qh = x[ibl].qh;
        const int8_t  * q8 = y[ibl].qs;
        int sumb = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const uint8_t * qs = x[ibl].qs + 32*(ib/2);
            const int ls = (int) (x[ibl].scales[ib] & 254) - 127;
            const int sh = 2 * (x[ibl].scales[ib] & 1);
            int sumi = 0;
            for (int j = 0; j < 32; ++j) {
                const int idx = ((qs[j] >> 4*(ib%2)) & 0xf) | (((qh[j] >> ib) & 1) << 4);
                sumi += q8[j] * (kvalues_iq5nl[idx] + sh);
            }
            sumb += ls * sumi;
            q8 += 32;
        }
        sumf += y[ibl].d * (float) sumb;
    }
    *s = d * sumf;
}

#if !(defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64))
void ggml_vec_dot_iq5_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    ggml_vec_dot_iq5_ks_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
}
#endif

void quantize_row_iq5_ks(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq5_ks(x, y, 1, k, NULL);
}

void quantize_row_iq4_ks(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq4_ks(x, y, 1, k, NULL);
}

// modchip: iq3_ks (ik_llama.cpp), see block_iq3_ks. vx is one whole row: its f16 scale, then the blocks.
void ggml_vec_dot_iq3_ks_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    ggml_half dh;
    memcpy(&dh, vx, sizeof(dh));
    const float d = GGML_CPU_FP16_TO_FP32(dh);
    const block_iq3_ks * GGML_RESTRICT x = (const block_iq3_ks *) ((const char *) vx + sizeof(ggml_half));
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint16_t extra = x[ibl].extra;
        const uint8_t * qh = x[ibl].qh;
        const int8_t  * q8 = y[ibl].qs;
        int sumb = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const uint8_t * qs = x[ibl].qs + 32*(ib/4);
            const int ls = (int) (((x[ibl].scales[ib%4] >> 4*(ib/4)) & 0xf) | (((extra >> ib) & 1) << 4)) - 16;
            const int8_t * values = kvalues_iq3nl + 8*((extra >> (8 + ib)) & 1);
            int sumi = 0;
            for (int j = 0; j < 32; ++j) {
                sumi += q8[j] * values[((qs[j] >> 2*(ib%4)) & 3) | (((qh[j] >> ib) & 1) << 2)];
            }
            sumb += ls * sumi;
            q8 += 32;
        }
        sumf += y[ibl].d * (float) sumb;
    }
    *s = d * sumf;
}

#if !(defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64))
void ggml_vec_dot_iq3_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    ggml_vec_dot_iq3_ks_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
}
#endif

void quantize_row_iq3_ks(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq3_ks(x, y, 1, k, NULL);
}

// modchip: iq3_k (ik_llama.cpp), see block_iq3_k
void ggml_vec_dot_iq3_k_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq3_k * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint16_t extra = x[ibl].extra, sh = x[ibl].scales_h;
        const uint8_t * qh = x[ibl].qh;
        const int8_t  * q8 = y[ibl].qs;
        int sumb = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const uint8_t * qs = x[ibl].qs + 32*(ib32/4);
            const int ls1 = (2*(x[ibl].scales_l[ib32] & 0xf) + 1) * (((sh >> (2*ib32    )) & 1) ? -1 : 1);
            const int ls2 = (2*(x[ibl].scales_l[ib32] >>  4) + 1) * (((sh >> (2*ib32 + 1)) & 1) ? -1 : 1);
            const int8_t * v1 = kvalues_iq3nl + 8*((extra >> (2*ib32    )) & 1);
            const int8_t * v2 = kvalues_iq3nl + 8*((extra >> (2*ib32 + 1)) & 1);
            const int shift_l = 2*(ib32%4);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * v1[((qs[j+ 0] >> shift_l) & 3) | (((qh[j+ 0] >> ib32) & 1) << 2)];
                sumi2 += q8[j+16] * v2[((qs[j+16] >> shift_l) & 3) | (((qh[j+16] >> ib32) & 1) << 2)];
            }
            sumb += ls1 * sumi1 + ls2 * sumi2;
            q8 += 32;
        }
        sumf += GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d * (float) sumb;
    }
    *s = sumf;
}

#if !(defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64))
void ggml_vec_dot_iq3_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    ggml_vec_dot_iq3_k_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
}
#endif

void quantize_row_iq3_k(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq3_k(x, y, 1, k, NULL);
}

// modchip: iq5_k (ik_llama.cpp), see block_iq5_k
void ggml_vec_dot_iq5_k_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq5_k * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint16_t extra = x[ibl].extra;
        uint32_t sch;
        memcpy(&sch, x[ibl].scales_h, sizeof(sch));
        const uint8_t * qh = x[ibl].qh;
        const int8_t  * q8 = y[ibl].qs;
        int sumb = 0;
        for (int g = 0; g < QK_K/32; ++g) {
            const uint8_t * qs = x[ibl].qs + 32*(g/2);
            for (int half = 0; half < 2; ++half) {
                const int t  = 2*g + half;
                const int ls = (int) (((x[ibl].scales_l[t/2] >> 4*(t%2)) & 0xf) | (((sch >> 2*t) & 3) << 4)) - 32;
                const int sh = 2 * ((extra >> t) & 1);
                int sumi = 0;
                for (int j = 16*half; j < 16*half + 16; ++j) {
                    const int idx = ((qs[j] >> 4*(g%2)) & 0xf) | (((qh[j] >> g) & 1) << 4);
                    sumi += q8[j] * (kvalues_iq5nl[idx] + sh);
                }
                sumb += ls * sumi;
            }
            q8 += 32;
        }
        sumf += GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d * (float) sumb;
    }
    *s = sumf;
}

#if !(defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64))
void ggml_vec_dot_iq5_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    ggml_vec_dot_iq5_k_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
}
#endif

void quantize_row_iq5_k(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq5_k(x, y, 1, k, NULL);
}

// modchip: iq6_k (ik_llama.cpp), see block_iq6_k
void ggml_vec_dot_iq6_k_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq6_k * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint16_t extra = x[ibl].extra;
        const int8_t * q8 = y[ibl].qs;
        int sumb = 0;
        for (int g = 0; g < QK_K/32; ++g) {
            const uint8_t * qs = x[ibl].qs + 32*(g/2);
            const uint8_t * qh = x[ibl].qh + 32*(g/4);
            for (int half = 0; half < 2; ++half) {
                const int t  = 2*g + half;
                const int sh = (extra >> t) & 1;
                int sumi = 0;
                for (int j = 16*half; j < 16*half + 16; ++j) {
                    const int idx = ((qs[j] >> 4*(g%2)) & 0xf) | (((qh[j] >> 2*(g%4)) & 3) << 4);
                    sumi += q8[j] * (kvalues_iq6nl[idx] + sh);
                }
                sumb += x[ibl].scales[t] * sumi;
            }
            q8 += 32;
        }
        sumf += GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d * (float) sumb;
    }
    *s = sumf;
}

#if !(defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64))
void ggml_vec_dot_iq6_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    ggml_vec_dot_iq6_k_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
}
#endif

void quantize_row_iq6_k(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq6_k(x, y, 1, k, NULL);
}

// modchip: iq2_ks (ik_llama.cpp), see block_iq2_ks. vx is one whole row: its f16 scale, then the blocks
void ggml_vec_dot_iq2_ks_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    ggml_half dh;
    memcpy(&dh, vx, sizeof(dh));
    const float d = GGML_CPU_FP16_TO_FP32(dh);
    const block_iq2_ks * GGML_RESTRICT x = (const block_iq2_ks *) ((const char *) vx + sizeof(ggml_half));
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint16_t extra = x[ibl].extra;
        const int8_t * q8 = y[ibl].qs;
        int sumb = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = (int) (((x[ibl].scales[ib/2] >> 4*(ib%2)) & 0xf) | (((extra >> (8 + ib)) & 1) << 4)) - 16;
            const int8_t * values = kvalues_iq2nl + 4*((extra >> ib) & 1);
            const uint8_t * qs = x[ibl].qs + 32*(ib/4);
            int sumi = 0;
            for (int j = 0; j < 32; ++j) {
                sumi += q8[j] * values[(qs[j] >> 2*(ib%4)) & 3];
            }
            sumb += ls * sumi;
            q8 += 32;
        }
        sumf += y[ibl].d * (float) sumb;
    }
    *s = d * sumf;
}

#if !(defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64))
void ggml_vec_dot_iq2_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    ggml_vec_dot_iq2_ks_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
}
#endif

void quantize_row_iq2_ks(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq2_ks(x, y, 1, k, NULL);
}

// modchip: iq2_k (ik_llama.cpp), see block_iq2_k
void ggml_vec_dot_iq2_k_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq2_k * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint16_t extra = x[ibl].extra;
        const int8_t * q8 = y[ibl].qs;
        int sumb = 0;
        for (int ib = 0; ib < QK_K/16; ++ib) {
            const int g  = ib/2;
            const int ls = (int) ((x[ibl].scales[ib/2] >> 4*(ib%2)) & 0xf) - 8;
            const int8_t * values = kvalues_iq2nl + 4*((extra >> ib) & 1);
            const uint8_t * qs = x[ibl].qs + 32*(g/4) + 16*(ib%2);
            int sumi = 0;
            for (int j = 0; j < 16; ++j) {
                sumi += q8[j] * values[(qs[j] >> 2*(g%4)) & 3];
            }
            sumb += ls * sumi;
            q8 += 16;
        }
        sumf += GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d * (float) sumb;
    }
    *s = sumf;
}

#if !(defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64))
void ggml_vec_dot_iq2_k_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    ggml_vec_dot_iq2_k_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
}
#endif

void quantize_row_iq2_k(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq2_k(x, y, 1, k, NULL);
}

// modchip: iq2_kl (ik_llama.cpp), see block_iq2_kl. vx is one whole row: its f16 scale, then the blocks
void ggml_vec_dot_iq2_kl_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    ggml_half dh;
    memcpy(&dh, vx, sizeof(dh));
    const float d = GGML_CPU_FP16_TO_FP32(dh);
    const block_iq2_kl * GGML_RESTRICT x = (const block_iq2_kl *) ((const char *) vx + sizeof(ggml_half));
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint16_t sh = x[ibl].scales_h;
        const int8_t * q8 = y[ibl].qs;
        int sumb = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = (int) (((x[ibl].scales_l[ib%4] >> 4*(ib/4)) & 0xf) | (((sh >> 2*ib) & 3) << 4)) - 32;
            const uint8_t * qs = x[ibl].qs + 16*(ib/2);
            int sumi = 0;
            for (int j = 0; j < 16; ++j) {
                const int idx = ((qs[j] >> 4*(ib%2)) & 0xf) | (((x[ibl].qh[j] >> ib) & 1) << 4);
                sumi += q8[2*j] * kvalues_iq2kl[idx] + q8[2*j+1] * kvalues_iq2kl[32 + idx];
            }
            sumb += ls * sumi;
            q8 += 32;
        }
        sumf += y[ibl].d * (float) sumb;
    }
    *s = d * sumf;
}

#if !(defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64))
void ggml_vec_dot_iq2_kl_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    ggml_vec_dot_iq2_kl_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
}
#endif

void quantize_row_iq2_kl(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq2_kl(x, y, 1, k, NULL);
}

// ============================ 4-bit non-linear quants

void quantize_row_iq4_nl(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK4_NL == 0);
    quantize_row_iq4_nl_ref(x, y, k);
}

void quantize_row_iq4_xs(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq4_xs(x, y, 1, k, NULL);
}

// ============================ FRACTAL_64 & VQ3_64 CPU SIMD Kernels (AVX-512 VBMI/BW, AVX2, ARM64 NEON, Scalar)

#if defined(_WIN32) && defined(__AVX512F__) && (defined(__GNUC__) || defined(__clang__))
#undef _mm512_set4_epi32
#define _mm512_set4_epi32(d, c, b, a) __extension__ ({ \
    GGML_VQ3_ALIGN64 static const int32_t _vq3_v[16] = { (a),(b),(c),(d), (a),(b),(c),(d), (a),(b),(c),(d), (a),(b),(c),(d) }; \
    ggml_vq3_loadu_si512(_vq3_v); \
})
#undef _mm512_setr_epi32
#define _mm512_setr_epi32(e0,e1,e2,e3,e4,e5,e6,e7,e8,e9,e10,e11,e12,e13,e14,e15) __extension__ ({ \
    GGML_VQ3_ALIGN64 static const int32_t _vq3_v[16] = { (e0),(e1),(e2),(e3),(e4),(e5),(e6),(e7),(e8),(e9),(e10),(e11),(e12),(e13),(e14),(e15) }; \
    ggml_vq3_loadu_si512(_vq3_v); \
})
#undef _mm512_setr_epi64
#define _mm512_setr_epi64(e0,e1,e2,e3,e4,e5,e6,e7) __extension__ ({ \
    GGML_VQ3_ALIGN64 static const int64_t _vq3_v[8] = { (e0),(e1),(e2),(e3),(e4),(e5),(e6),(e7) }; \
    ggml_vq3_loadu_si512(_vq3_v); \
})
#endif

void quantize_row_fractal_64(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_fractal_64_ref(x, y, k);
}

void quantize_row_vq3_64(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_vq3_64_ref(x, y, k);
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define GGML_FRACTAL_64_UNPACK_STEP(i) \
    const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d); \
    uint32_t sc_raw; \
    memcpy(&sc_raw, x[i].scales, sizeof(sc_raw)); \
    const uint64_t m_all = ((uint64_t)((sc_raw & 0x0F0F0F0FU) + 0x04040404U)) | \
                           (((uint64_t)(((sc_raw >> 4) & 0x0F0F0F0FU) + 0x04040404U)) << 32); \
    const __m512i vmult = _mm512_shuffle_epi8(_mm512_set1_epi64((int64_t)m_all), shuf_mult512); \
    uint64_t qh64; \
    memcpy(&qh64, x[i].qh, sizeof(qh64)); \
    const __m512i qs512 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)x[i].qs)); \
    const __m512i qs_sh = _mm512_and_si512(_mm512_srlv_epi32(qs512, shift_qs), m3_512); \
    const __m512i qh_sh = _mm512_and_si512(_mm512_rorv_epi64(_mm512_set1_epi64((int64_t)qh64), ror_qh), m4_512); \
    const __m512i idx   = _mm512_or_si512(qs_sh, qh_sh); \
    const __m512i q_abs = _mm512_shuffle_epi8(lut_abs512, idx); \
    const __mmask64 neg_mask = _mm512_testn_epi8_mask(qh_sh, m4_512);

#define GGML_FRACTAL_64_DOT_COL(Y_PTR, ACC) \
    do { \
        const __m512 vd = _mm512_mask_broadcastss_ps( \
            _mm512_set1_ps(d0 * GGML_CPU_FP16_TO_FP32((Y_PTR)[2 * i + 0].d)), 0xFF00, \
            _mm_set_ss(d0 * GGML_CPU_FP16_TO_FP32((Y_PTR)[2 * i + 1].d))); \
        const __m512i q8_all = _mm512_inserti64x4( \
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(Y_PTR)[2 * i + 0].qs)), \
            _mm256_loadu_si256((const __m256i *)(Y_PTR)[2 * i + 1].qs), 1); \
        const __m512i q8_signed = _mm512_mask_sub_epi8(q8_all, neg_mask, zero512, q8_all); \
        const __m512i p = _mm512_maddubs_epi16(q_abs, q8_signed); \
        const __m512i s_i32 = _mm512_madd_epi16(p, vmult); \
        (ACC) = _mm512_fmadd_ps(vd, _mm512_cvtepi32_ps(s_i32), (ACC)); \
    } while (0)
#endif

void ggml_vec_dot_fractal_64_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK_FRACTAL_64;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc); UNUSED(bx); UNUSED(by); UNUSED(bs);

    const block_fractal_64 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i m3_512 = _mm512_set1_epi8(0x03);
    const __m512i m4_512 = _mm512_set1_epi8(0x04);
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i lut_abs512 = _mm512_set4_epi32(0x0e080401, 0x0104080e, 0x0e080401, 0x0104080e);
    const __m512i shuf_mult512 = _mm512_setr_epi32(
        0x80008000, 0x80008000, 0x80018001, 0x80018001,
        0x80028002, 0x80028002, 0x80038003, 0x80038003,
        0x80048004, 0x80048004, 0x80058005, 0x80058005,
        0x80068006, 0x80068006, 0x80078007, 0x80078007
    );
    const __m512i shift_qs = _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6);
    const __m512i ror_qh   = _mm512_setr_epi64(62, 63, 0, 1, 2, 3, 4, 5);

    __m512 acc512 = _mm512_setzero_ps();
    for (int i = 0; i < nb; i++) {
        GGML_FRACTAL_64_UNPACK_STEP(i);
        GGML_FRACTAL_64_DOT_COL(y, acc512);
    }
    *s = _mm512_reduce_add_ps(acc512);
#elif defined(__AVX2__)
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i m4 = _mm256_set1_epi8(0x04);
    const __m256i lut256 = _mm256_setr_epi8(
        -14, -8, -4, -1, 1, 4, 8, 14, -14, -8, -4, -1, 1, 4, 8, 14,
        -14, -8, -4, -1, 1, 4, 8, 14, -14, -8, -4, -1, 1, 4, 8, 14
    );
    const __m256i shuf_mult = _mm256_setr_epi8(
        0, -128, 0, -128, 0, -128, 0, -128, 1, -128, 1, -128, 1, -128, 1, -128,
        2, -128, 2, -128, 2, -128, 2, -128, 3, -128, 3, -128, 3, -128, 3, -128
    );
    const __m256i shift_qs01 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    const __m256i shift_qs23 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);
        const __m256 vd0 = _mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(y[2 * i + 0].d));
        const __m256 vd1 = _mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(y[2 * i + 1].d));

        uint32_t sc_raw;
        memcpy(&sc_raw, x[i].scales, sizeof(sc_raw));
        const uint32_t m01 = (sc_raw & 0x0F0F0F0FU) + 0x04040404U;
        const uint32_t m23 = ((sc_raw >> 4) & 0x0F0F0F0FU) + 0x04040404U;

        const __m256i vmult01 = _mm256_shuffle_epi8(_mm256_set1_epi32((int32_t)m01), shuf_mult);
        const __m256i vmult23 = _mm256_shuffle_epi8(_mm256_set1_epi32((int32_t)m23), shuf_mult);

        uint64_t qh64;
        memcpy(&qh64, x[i].qh, sizeof(qh64));
        const __m256i qs256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)x[i].qs));

        const __m256i qs_01 = _mm256_srlv_epi32(qs256, shift_qs01);
        const __m256i qh_01 = _mm256_and_si256(_mm256_setr_epi64x(
            (int64_t)(qh64 << 2), (int64_t)(qh64 << 1), (int64_t)qh64, (int64_t)(qh64 >> 1)), m4);
        const __m256i idx01 = _mm256_or_si256(_mm256_and_si256(qs_01, m3), qh_01);
        const __m256i q01   = _mm256_shuffle_epi8(lut256, idx01);

        const __m256i qs_23 = _mm256_srlv_epi32(qs256, shift_qs23);
        const __m256i qh_23 = _mm256_and_si256(_mm256_setr_epi64x(
            (int64_t)(qh64 >> 2), (int64_t)(qh64 >> 3), (int64_t)(qh64 >> 4), (int64_t)(qh64 >> 5)), m4);
        const __m256i idx23 = _mm256_or_si256(_mm256_and_si256(qs_23, m3), qh_23);
        const __m256i q23   = _mm256_shuffle_epi8(lut256, idx23);

        const __m256i q8_0 = _mm256_loadu_si256((const __m256i *)y[2 * i + 0].qs);
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)y[2 * i + 1].qs);

        const __m256i p01 = _mm256_maddubs_epi16(_mm256_abs_epi8(q01), _mm256_sign_epi8(q8_0, q01));
        const __m256i p23 = _mm256_maddubs_epi16(_mm256_abs_epi8(q23), _mm256_sign_epi8(q8_1, q23));

        const __m256i s01 = _mm256_madd_epi16(p01, vmult01);
        const __m256i s23 = _mm256_madd_epi16(p23, vmult23);

        acc0 = _mm256_fmadd_ps(vd0, _mm256_cvtepi32_ps(s01), acc0);
        acc1 = _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(s23), acc1);
    }

    const __m256 acc = _mm256_add_ps(acc0, acc1);
    const __m128 res4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    const __m128 res2 = _mm_add_ps(res4, _mm_movehl_ps(res4, res4));
    const __m128 res1 = _mm_add_ss(res2, _mm_movehdup_ps(res2));
    *s = _mm_cvtss_f32(res1);
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    static const int8_t kv[16] = { -14, -8, -4, -1, 1, 4, 8, 14, 0, 0, 0, 0, 0, 0, 0, 0 };
    const int8x16_t  lut   = vld1q_s8(kv);
    const uint8x16_t m3    = vdupq_n_u8(3);
    const uint8x16_t m1    = vdupq_n_u8(1);
    static const int8_t sh0[16] = { 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1 };
    const int8x16_t  shbase = vld1q_s8(sh0);

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const uint8x16_t qs   = vld1q_u8(x[i].qs);
        const uint8x8_t  qh8  = vld1_u8(x[i].qh);
        const uint8x16_t qh16 = vcombine_u8(qh8, qh8);
        const uint8_t * sc = x[i].scales;

        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);

#define FRACTAL_64_NEON_GROUP(G, ACC, YQS)                                                        \
        {                                                                                         \
            const uint8x16_t lo2 = vandq_u8(vshlq_u8(qs, vdupq_n_s8(-2*(G))), m3);                \
            const uint8x16_t hi1 = vandq_u8(vshlq_u8(qh16, vaddq_s8(shbase, vdupq_n_s8(-2*(G)))), m1); \
            const uint8x16_t idx = vorrq_u8(lo2, vshlq_n_u8(hi1, 2));                             \
            const int8x16_t  w   = vqtbl1q_s8(lut, idx);                                          \
            const int32x4_t  p   = ggml_vdotq_s32(vdupq_n_s32(0), w, vld1q_s8(YQS));              \
            const int32_t m_lo = 4 + (((G) < 2) ? (sc[2*(G)    ] & 0x0F) : (sc[2*(G) - 4] >> 4)); \
            const int32_t m_hi = 4 + (((G) < 2) ? (sc[2*(G) + 1] & 0x0F) : (sc[2*(G) - 3] >> 4)); \
            const int32_t mv[4] = { m_lo, m_lo, m_hi, m_hi };                                     \
            ACC = vmlaq_s32(ACC, p, vld1q_s32(mv));                                               \
        }

        FRACTAL_64_NEON_GROUP(0, acc0, y[2*i + 0].qs + 0);
        FRACTAL_64_NEON_GROUP(1, acc0, y[2*i + 0].qs + 16);
        FRACTAL_64_NEON_GROUP(2, acc1, y[2*i + 1].qs + 0);
        FRACTAL_64_NEON_GROUP(3, acc1, y[2*i + 1].qs + 16);
#undef FRACTAL_64_NEON_GROUP

        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);
        sumf += d0 * (GGML_CPU_FP16_TO_FP32(y[2*i + 0].d) * (float)vaddvq_s32(acc0) +
                      GGML_CPU_FP16_TO_FP32(y[2*i + 1].d) * (float)vaddvq_s32(acc1));
    }
    *s = sumf;
#else
    static const int8_t kvalues_fractal3[8] = { -14, -8, -4, -1, 1, 4, 8, 14 };
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);
        int mult[8];
        for (int b = 0; b < 4; ++b) {
            mult[b]     = 4 + (x[i].scales[b] & 0x0F);
            mult[b + 4] = 4 + ((x[i].scales[b] >> 4) & 0x0F);
        }

        float sumi = 0.0f;
        for (int k = 0; k < 2; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 2 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            for (int g_sub = 0; g_sub < 2; ++g_sub) {
                const int g = k * 2 + g_sub;
                for (int k_idx = 0; k_idx < 16; ++k_idx) {
                    const int j_local = g_sub * 16 + k_idx;
                    const int j_global = k * 32 + j_local;
                    const uint8_t lo2 = (x[i].qs[k_idx] >> (2 * g)) & 0x03;
                    const uint8_t hi1 = (x[i].qh[k_idx & 7] >> (2 * g + (k_idx >> 3))) & 0x01;
                    const uint8_t idx = (uint8_t)(lo2 | (hi1 << 2));
                    sumi_block += (int)kvalues_fractal3[idx] * mult[j_global >> 3] * (int)yb->qs[j_local];
                }
            }
            sumi += d1 * (float)sumi_block;
        }
        sumf += d0 * sumi;
    }

    *s = sumf;
#endif
}

#if defined(__AVX2__) && !(defined(__AVX512F__) && defined(__AVX512BW__))
static inline __m256 mc_quants_fmadd_ps_avx2(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline float mc_quants_hsum8_avx2(__m256 v) {
    const __m128 res4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 res2 = _mm_add_ps(res4, _mm_movehl_ps(res4, res4));
    const __m128 res1 = _mm_add_ss(res2, _mm_movehdup_ps(res2));
    return _mm_cvtss_f32(res1);
}

static inline void ggml_vec_dot_fractal_64_q8_0_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    if (K == 8) {
        ggml_vec_dot_fractal_64_q8_0_1xK_avx2(n, s,     vx, vy,     4);
        ggml_vec_dot_fractal_64_q8_0_1xK_avx2(n, s + 4, vx, vy + 4, 4);
        return;
    }
    const int nb = n / QK_FRACTAL_64;
    const block_fractal_64 * GGML_RESTRICT x = (const block_fractal_64 *) vx;

    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i m4 = _mm256_set1_epi8(0x04);
    const __m256i lut256 = _mm256_setr_epi8(
        -14, -8, -4, -1, 1, 4, 8, 14, -14, -8, -4, -1, 1, 4, 8, 14,
        -14, -8, -4, -1, 1, 4, 8, 14, -14, -8, -4, -1, 1, 4, 8, 14
    );
    const __m256i shuf_mult = _mm256_setr_epi8(
        0, -128, 0, -128, 0, -128, 0, -128, 1, -128, 1, -128, 1, -128, 1, -128,
        2, -128, 2, -128, 2, -128, 2, -128, 3, -128, 3, -128, 3, -128, 3, -128
    );
    const __m256i shift_qs01 = _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
    const __m256i shift_qs23 = _mm256_setr_epi32(4, 4, 4, 4, 6, 6, 6, 6);

    __m256 acc[4];
    for (int k = 0; k < K; ++k) {
        acc[k] = _mm256_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        uint32_t sc_raw;
        memcpy(&sc_raw, x[i].scales, sizeof(sc_raw));
        const uint32_t m01 = (sc_raw & 0x0F0F0F0FU) + 0x04040404U;
        const uint32_t m23 = ((sc_raw >> 4) & 0x0F0F0F0FU) + 0x04040404U;
        const __m256i vmult01 = _mm256_shuffle_epi8(_mm256_set1_epi32((int32_t) m01), shuf_mult);
        const __m256i vmult23 = _mm256_shuffle_epi8(_mm256_set1_epi32((int32_t) m23), shuf_mult);

        uint64_t qh64;
        memcpy(&qh64, x[i].qh, sizeof(qh64));
        const __m256i qs256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) x[i].qs));

        const __m256i qs_01 = _mm256_srlv_epi32(qs256, shift_qs01);
        const __m256i qh_01 = _mm256_and_si256(_mm256_setr_epi64x(
            (int64_t)(qh64 << 2), (int64_t)(qh64 << 1), (int64_t)qh64, (int64_t)(qh64 >> 1)), m4);
        const __m256i q01   = _mm256_shuffle_epi8(lut256, _mm256_or_si256(_mm256_and_si256(qs_01, m3), qh_01));
        const __m256i abs01 = _mm256_abs_epi8(q01);

        const __m256i qs_23 = _mm256_srlv_epi32(qs256, shift_qs23);
        const __m256i qh_23 = _mm256_and_si256(_mm256_setr_epi64x(
            (int64_t)(qh64 >> 2), (int64_t)(qh64 >> 3), (int64_t)(qh64 >> 4), (int64_t)(qh64 >> 5)), m4);
        const __m256i q23   = _mm256_shuffle_epi8(lut256, _mm256_or_si256(_mm256_and_si256(qs_23, m3), qh_23));
        const __m256i abs23 = _mm256_abs_epi8(q23);

        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
            const __m256i q8_0 = _mm256_loadu_si256((const __m256i *) yk[2 * i + 0].qs);
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) yk[2 * i + 1].qs);
            const __m256i p01  = _mm256_maddubs_epi16(abs01, _mm256_sign_epi8(q8_0, q01));
            const __m256i p23  = _mm256_maddubs_epi16(abs23, _mm256_sign_epi8(q8_1, q23));
            const __m256i s01  = _mm256_madd_epi16(p01, vmult01);
            const __m256i s23  = _mm256_madd_epi16(p23, vmult23);
            acc[k] = mc_quants_fmadd_ps_avx2(_mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(yk[2 * i + 0].d)), _mm256_cvtepi32_ps(s01), acc[k]);
            acc[k] = mc_quants_fmadd_ps_avx2(_mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(yk[2 * i + 1].d)), _mm256_cvtepi32_ps(s23), acc[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        s[k] = mc_quants_hsum8_avx2(acc[k]);
    }
}
#endif

void ggml_vec_dot_fractal_64_q8_0_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(_WIN32)
    ggml_vec_dot_fractal_64_q8_0_1x4(n, s, vx, vy);
    ggml_vec_dot_fractal_64_q8_0_1x4(n, s + 4, vx, vy + 4);
#elif defined(__AVX512F__) && defined(__AVX512BW__)
    const int nb = n / QK_FRACTAL_64;
    const block_fractal_64 * GGML_RESTRICT x = (const block_fractal_64 *)vx;
    const block_q8_0 * GGML_RESTRICT y0 = (const block_q8_0 *)vy[0];
    const block_q8_0 * GGML_RESTRICT y1 = (const block_q8_0 *)vy[1];
    const block_q8_0 * GGML_RESTRICT y2 = (const block_q8_0 *)vy[2];
    const block_q8_0 * GGML_RESTRICT y3 = (const block_q8_0 *)vy[3];
    const block_q8_0 * GGML_RESTRICT y4 = (const block_q8_0 *)vy[4];
    const block_q8_0 * GGML_RESTRICT y5 = (const block_q8_0 *)vy[5];
    const block_q8_0 * GGML_RESTRICT y6 = (const block_q8_0 *)vy[6];
    const block_q8_0 * GGML_RESTRICT y7 = (const block_q8_0 *)vy[7];

    const __m512i m3_512 = _mm512_set1_epi8(0x03);
    const __m512i m4_512 = _mm512_set1_epi8(0x04);
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i lut_abs512 = _mm512_set4_epi32(0x0e080401, 0x0104080e, 0x0e080401, 0x0104080e);
    const __m512i shuf_mult512 = _mm512_setr_epi32(
        0x80008000, 0x80008000, 0x80018001, 0x80018001,
        0x80028002, 0x80028002, 0x80038003, 0x80038003,
        0x80048004, 0x80048004, 0x80058005, 0x80058005,
        0x80068006, 0x80068006, 0x80078007, 0x80078007
    );
    const __m512i shift_qs = _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6);
    const __m512i ror_qh   = _mm512_setr_epi64(62, 63, 0, 1, 2, 3, 4, 5);

    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(), acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps(), acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();

    for (int i = 0; i < nb; i++) {
        GGML_FRACTAL_64_UNPACK_STEP(i);
        GGML_FRACTAL_64_DOT_COL(y0, acc0);
        GGML_FRACTAL_64_DOT_COL(y1, acc1);
        GGML_FRACTAL_64_DOT_COL(y2, acc2);
        GGML_FRACTAL_64_DOT_COL(y3, acc3);
        GGML_FRACTAL_64_DOT_COL(y4, acc4);
        GGML_FRACTAL_64_DOT_COL(y5, acc5);
        GGML_FRACTAL_64_DOT_COL(y6, acc6);
        GGML_FRACTAL_64_DOT_COL(y7, acc7);
    }
    s[0] = _mm512_reduce_add_ps(acc0); s[1] = _mm512_reduce_add_ps(acc1);
    s[2] = _mm512_reduce_add_ps(acc2); s[3] = _mm512_reduce_add_ps(acc3);
    s[4] = _mm512_reduce_add_ps(acc4); s[5] = _mm512_reduce_add_ps(acc5);
    s[6] = _mm512_reduce_add_ps(acc6); s[7] = _mm512_reduce_add_ps(acc7);
#elif defined(__AVX2__)
    ggml_vec_dot_fractal_64_q8_0_1xK_avx2(n, s, vx, vy, 8);
#else
    for (int k = 0; k < 8; ++k) ggml_vec_dot_fractal_64_q8_0(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_fractal_64_q8_0_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const int nb = n / QK_FRACTAL_64;
    const block_fractal_64 * GGML_RESTRICT x = (const block_fractal_64 *)vx;
    const block_q8_0 * GGML_RESTRICT y0 = (const block_q8_0 *)vy[0];
    const block_q8_0 * GGML_RESTRICT y1 = (const block_q8_0 *)vy[1];
    const block_q8_0 * GGML_RESTRICT y2 = (const block_q8_0 *)vy[2];
    const block_q8_0 * GGML_RESTRICT y3 = (const block_q8_0 *)vy[3];

    const __m512i m3_512 = _mm512_set1_epi8(0x03);
    const __m512i m4_512 = _mm512_set1_epi8(0x04);
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i lut_abs512 = _mm512_set4_epi32(0x0e080401, 0x0104080e, 0x0e080401, 0x0104080e);
    const __m512i shuf_mult512 = _mm512_setr_epi32(
        0x80008000, 0x80008000, 0x80018001, 0x80018001,
        0x80028002, 0x80028002, 0x80038003, 0x80038003,
        0x80048004, 0x80048004, 0x80058005, 0x80058005,
        0x80068006, 0x80068006, 0x80078007, 0x80078007
    );
    const __m512i shift_qs = _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6);
    const __m512i ror_qh   = _mm512_setr_epi64(62, 63, 0, 1, 2, 3, 4, 5);

    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(), acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    for (int i = 0; i < nb; i++) {
        GGML_FRACTAL_64_UNPACK_STEP(i);
        GGML_FRACTAL_64_DOT_COL(y0, acc0);
        GGML_FRACTAL_64_DOT_COL(y1, acc1);
        GGML_FRACTAL_64_DOT_COL(y2, acc2);
        GGML_FRACTAL_64_DOT_COL(y3, acc3);
    }
    s[0] = _mm512_reduce_add_ps(acc0); s[1] = _mm512_reduce_add_ps(acc1);
    s[2] = _mm512_reduce_add_ps(acc2); s[3] = _mm512_reduce_add_ps(acc3);
#elif defined(__AVX2__)
    ggml_vec_dot_fractal_64_q8_0_1xK_avx2(n, s, vx, vy, 4);
#else
    for (int k = 0; k < 4; ++k) ggml_vec_dot_fractal_64_q8_0(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_fractal_64_q8_0_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const int nb = n / QK_FRACTAL_64;
    const block_fractal_64 * GGML_RESTRICT x = (const block_fractal_64 *)vx;
    const block_q8_0 * GGML_RESTRICT y0 = (const block_q8_0 *)vy[0];
    const block_q8_0 * GGML_RESTRICT y1 = (const block_q8_0 *)vy[1];
    const block_q8_0 * GGML_RESTRICT y2 = (const block_q8_0 *)vy[2];

    const __m512i m3_512 = _mm512_set1_epi8(0x03);
    const __m512i m4_512 = _mm512_set1_epi8(0x04);
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i lut_abs512 = _mm512_set4_epi32(0x0e080401, 0x0104080e, 0x0e080401, 0x0104080e);
    const __m512i shuf_mult512 = _mm512_setr_epi32(
        0x80008000, 0x80008000, 0x80018001, 0x80018001,
        0x80028002, 0x80028002, 0x80038003, 0x80038003,
        0x80048004, 0x80048004, 0x80058005, 0x80058005,
        0x80068006, 0x80068006, 0x80078007, 0x80078007
    );
    const __m512i shift_qs = _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6);
    const __m512i ror_qh   = _mm512_setr_epi64(62, 63, 0, 1, 2, 3, 4, 5);

    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(), acc2 = _mm512_setzero_ps();
    for (int i = 0; i < nb; i++) {
        GGML_FRACTAL_64_UNPACK_STEP(i);
        GGML_FRACTAL_64_DOT_COL(y0, acc0);
        GGML_FRACTAL_64_DOT_COL(y1, acc1);
        GGML_FRACTAL_64_DOT_COL(y2, acc2);
    }
    s[0] = _mm512_reduce_add_ps(acc0); s[1] = _mm512_reduce_add_ps(acc1); s[2] = _mm512_reduce_add_ps(acc2);
#elif defined(__AVX2__)
    ggml_vec_dot_fractal_64_q8_0_1xK_avx2(n, s, vx, vy, 3);
#else
    for (int k = 0; k < 3; ++k) ggml_vec_dot_fractal_64_q8_0(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_fractal_64_q8_0_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const int nb = n / QK_FRACTAL_64;
    const block_fractal_64 * GGML_RESTRICT x = (const block_fractal_64 *)vx;
    const block_q8_0 * GGML_RESTRICT y0 = (const block_q8_0 *)vy[0];
    const block_q8_0 * GGML_RESTRICT y1 = (const block_q8_0 *)vy[1];

    const __m512i m3_512 = _mm512_set1_epi8(0x03);
    const __m512i m4_512 = _mm512_set1_epi8(0x04);
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i lut_abs512 = _mm512_set4_epi32(0x0e080401, 0x0104080e, 0x0e080401, 0x0104080e);
    const __m512i shuf_mult512 = _mm512_setr_epi32(
        0x80008000, 0x80008000, 0x80018001, 0x80018001,
        0x80028002, 0x80028002, 0x80038003, 0x80038003,
        0x80048004, 0x80048004, 0x80058005, 0x80058005,
        0x80068006, 0x80068006, 0x80078007, 0x80078007
    );
    const __m512i shift_qs = _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6);
    const __m512i ror_qh   = _mm512_setr_epi64(62, 63, 0, 1, 2, 3, 4, 5);

    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    for (int i = 0; i < nb; i++) {
        GGML_FRACTAL_64_UNPACK_STEP(i);
        GGML_FRACTAL_64_DOT_COL(y0, acc0);
        GGML_FRACTAL_64_DOT_COL(y1, acc1);
    }
    s[0] = _mm512_reduce_add_ps(acc0); s[1] = _mm512_reduce_add_ps(acc1);
#elif defined(__AVX2__)
    ggml_vec_dot_fractal_64_q8_0_1xK_avx2(n, s, vx, vy, 2);
#else
    for (int k = 0; k < 2; ++k) ggml_vec_dot_fractal_64_q8_0(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
#define GGML_VQ3_64_INIT_CONSTS() \
    const __m512i zero512      = _mm512_setzero_si512(); \
    const __m512i lut0_lo      = ggml_vq3_loadu_si512(ggml_vq3_lut0_lo); \
    const __m512i lut0_hi      = ggml_vq3_loadu_si512(ggml_vq3_lut0_hi); \
    const __m512i lut1_lo      = ggml_vq3_loadu_si512(ggml_vq3_lut1_lo); \
    const __m512i lut1_hi      = ggml_vq3_loadu_si512(ggml_vq3_lut1_hi); \
    const __m512i lut2_lo      = ggml_vq3_loadu_si512(ggml_vq3_lut2_lo); \
    const __m512i lut2_hi      = ggml_vq3_loadu_si512(ggml_vq3_lut2_hi); \
    const __m512i perm_rep64   = ggml_vq3_loadu_si512(ggml_vq3_perm_rep64); \
    const __m512i shuf_mult512 = ggml_vq3_loadu_si512(ggml_vq3_shuf_mult512);

#define GGML_VQ3_64_UNPACK_STEP(i) \
    const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d) * GGML_VQ3_G; \
    const __m512i raw_22 = _mm512_maskz_loadu_epi8(0x00000000003FFFFFULL, x[i].qs); \
    const uint32_t s24 = (uint32_t)_mm512_movepi8_mask(raw_22) | \
                         (((uint32_t)(x[i].qs[20] >> 6) & 1U) << 22) | \
                         (((uint32_t)(x[i].qs[21] >> 6) & 1U) << 23); \
    const uint64_t m_all = ggml_vq3_unpack_scales(s24); \
    const __m512i vmult  = _mm512_shuffle_epi8(_mm512_set1_epi64((int64_t)m_all), shuf_mult512); \
    __m512i t_idx        = _mm512_permutexvar_epi8(perm_rep64, raw_22); \
    t_idx                = _mm512_mask2_permutex2var_epi8(lut1_lo, t_idx, 0x00000FFFFFC00000ULL, lut1_hi); \
    t_idx                = _mm512_mask2_permutex2var_epi8(lut2_lo, t_idx, 0xFFFFF00000000000ULL, lut2_hi); \
    const __m512i q_s8   = _mm512_mask2_permutex2var_epi8(lut0_lo, t_idx, 0x00000000003FFFFFULL, lut0_hi); \
    const __m512i q_abs  = _mm512_abs_epi8(q_s8); \
    const __mmask64 neg_mask = _mm512_movepi8_mask(q_s8);

#define GGML_VQ3_64_DOT_COL(Y_PTR, ACC) \
    do { \
        const __m512 vd = _mm512_mask_broadcastss_ps( \
            _mm512_set1_ps(d0 * GGML_CPU_FP16_TO_FP32((Y_PTR)[2 * i + 0].d)), 0xFF00, \
            _mm_set_ss(d0 * GGML_CPU_FP16_TO_FP32((Y_PTR)[2 * i + 1].d))); \
        const __m512i q8_all = _mm512_inserti64x4( \
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(Y_PTR)[2 * i + 0].qs)), \
            _mm256_loadu_si256((const __m256i *)(Y_PTR)[2 * i + 1].qs), 1); \
        const __m512i q8_signed = _mm512_mask_sub_epi8(q8_all, neg_mask, zero512, q8_all); \
        const __m512i p = _mm512_maddubs_epi16(q_abs, q8_signed); \
        const __m512i s_i32 = _mm512_madd_epi16(p, vmult); \
        (ACC) = _mm512_fmadd_ps(vd, _mm512_cvtepi32_ps(s_i32), (ACC)); \
    } while (0)
#endif

void ggml_vec_dot_vq3_64_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_VQ3_64 == 0);
    assert(nrc == 1);
    UNUSED(nrc); UNUSED(bx); UNUSED(by); UNUSED(bs);
    const int nb = n / QK_VQ3_64;
    const block_vq3_64 * GGML_RESTRICT x = (const block_vq3_64 *)vx;
    const block_q8_0 * GGML_RESTRICT y = (const block_q8_0 *)vy;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
    GGML_VQ3_64_INIT_CONSTS();
    __m512 acc0 = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        GGML_VQ3_64_UNPACK_STEP(i);
        GGML_VQ3_64_DOT_COL(y, acc0);
    }
    *s = _mm512_reduce_add_ps(acc0);
#elif defined(__AVX2__)
    const __m256i shuf_mult = _mm256_setr_epi8(
        0, -128, 0, -128, 0, -128, 0, -128, 1, -128, 1, -128, 1, -128, 1, -128,
        2, -128, 2, -128, 2, -128, 2, -128, 3, -128, 3, -128, 3, -128, 3, -128
    );
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d) * GGML_VQ3_G;
        const __m256 vd0 = _mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(y[2 * i + 0].d));
        const __m256 vd1 = _mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(y[2 * i + 1].d));

        const uint32_t lo16 = (uint32_t)_mm_movemask_epi8(_mm_loadu_si128((const __m128i *)x[i].qs));
        uint32_t hi6 = 0;
        for (int j = 16; j < 22; ++j) {
            if (x[i].qs[j] & 0x80U) hi6 |= (1U << j);
        }
        const uint32_t s24 = lo16 | hi6 |
                             (((uint32_t)(x[i].qs[20] >> 6) & 1U) << 22) |
                             (((uint32_t)(x[i].qs[21] >> 6) & 1U) << 23);
        const uint64_t m_all = ggml_vq3_unpack_scales(s24);
        const __m256i vmult01 = _mm256_shuffle_epi8(_mm256_set1_epi32((int32_t)(uint32_t)m_all), shuf_mult);
        const __m256i vmult23 = _mm256_shuffle_epi8(_mm256_set1_epi32((int32_t)(uint32_t)(m_all >> 32)), shuf_mult);

        int8_t qw[64];
        for (int j = 0; j < 20; ++j) {
            const int c = x[i].qs[j] & 0x7F;
            qw[j]      = ggml_vq3_cb[c][0];
            qw[j + 22] = ggml_vq3_cb[c][1];
            qw[j + 44] = ggml_vq3_cb[c][2];
        }
        for (int j = 20; j < 22; ++j) {
            const int c = x[i].qs[j] & 0x7F;
            qw[j]      = ggml_vq3_cb[c][0];
            qw[j + 22] = ggml_vq3_cb[c][1];
        }

        const __m256i q01 = _mm256_loadu_si256((const __m256i *)(qw + 0));
        const __m256i q23 = _mm256_loadu_si256((const __m256i *)(qw + 32));
        const __m256i q8_0 = _mm256_loadu_si256((const __m256i *)y[2 * i + 0].qs);
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)y[2 * i + 1].qs);

        const __m256i p01 = _mm256_maddubs_epi16(_mm256_abs_epi8(q01), _mm256_sign_epi8(q8_0, q01));
        const __m256i p23 = _mm256_maddubs_epi16(_mm256_abs_epi8(q23), _mm256_sign_epi8(q8_1, q23));

        const __m256i s01 = _mm256_madd_epi16(p01, vmult01);
        const __m256i s23 = _mm256_madd_epi16(p23, vmult23);

        acc0 = _mm256_fmadd_ps(vd0, _mm256_cvtepi32_ps(s01), acc0);
        acc1 = _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(s23), acc1);
    }
    const __m256 acc = _mm256_add_ps(acc0, acc1);
    const __m128 res4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    const __m128 res2 = _mm_add_ps(res4, _mm_movehl_ps(res4, res4));
    const __m128 res1 = _mm_add_ss(res2, _mm_movehdup_ps(res2));
    *s = _mm_cvtss_f32(res1);
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d) * GGML_VQ3_G;
        uint32_t s24 = 0;
        for (int j = 0; j < 22; ++j) {
            if (x[i].qs[j] & 0x80U) s24 |= (1U << j);
        }
        s24 |= (((uint32_t)(x[i].qs[20] >> 6) & 1U) << 22);
        s24 |= (((uint32_t)(x[i].qs[21] >> 6) & 1U) << 23);

        int8_t qw[64];
        for (int j = 0; j < 20; ++j) {
            const int c = x[i].qs[j] & 0x7F;
            qw[j]      = ggml_vq3_cb[c][0];
            qw[j + 22] = ggml_vq3_cb[c][1];
            qw[j + 44] = ggml_vq3_cb[c][2];
        }
        for (int j = 20; j < 22; ++j) {
            const int c = x[i].qs[j] & 0x7F;
            qw[j]      = ggml_vq3_cb[c][0];
            qw[j + 22] = ggml_vq3_cb[c][1];
        }

        int32x4_t acc0 = vdupq_n_s32(0);
        int32x4_t acc1 = vdupq_n_s32(0);
        for (int g = 0; g < 2; ++g) {
            const int32x4_t p0 = ggml_vdotq_s32(vdupq_n_s32(0), vld1q_s8(qw + 16*g),      vld1q_s8(y[2*i + 0].qs + 16*g));
            const int32x4_t p1 = ggml_vdotq_s32(vdupq_n_s32(0), vld1q_s8(qw + 32 + 16*g), vld1q_s8(y[2*i + 1].qs + 16*g));
            const int32_t m0_lo = (int32_t)(((s24 >> (3*(2*g + 0))) & 0x7U) + 2U);
            const int32_t m0_hi = (int32_t)(((s24 >> (3*(2*g + 1))) & 0x7U) + 2U);
            const int32_t m1_lo = (int32_t)(((s24 >> (3*(2*g + 4))) & 0x7U) + 2U);
            const int32_t m1_hi = (int32_t)(((s24 >> (3*(2*g + 5))) & 0x7U) + 2U);
            const int32_t mv0[4] = { m0_lo, m0_lo, m0_hi, m0_hi };
            const int32_t mv1[4] = { m1_lo, m1_lo, m1_hi, m1_hi };
            acc0 = vmlaq_s32(acc0, p0, vld1q_s32(mv0));
            acc1 = vmlaq_s32(acc1, p1, vld1q_s32(mv1));
        }
        sumf += d0 * (GGML_CPU_FP16_TO_FP32(y[2*i + 0].d) * (float)vaddvq_s32(acc0) +
                      GGML_CPU_FP16_TO_FP32(y[2*i + 1].d) * (float)vaddvq_s32(acc1));
    }
    *s = sumf;
#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d) * GGML_VQ3_G;
        uint32_t s24 = 0;
        for (int j = 0; j < 22; ++j) {
            if (x[i].qs[j] & 0x80U) s24 |= (1U << j);
        }
        s24 |= (((uint32_t)(x[i].qs[20] >> 6) & 1U) << 22);
        s24 |= (((uint32_t)(x[i].qs[21] >> 6) & 1U) << 23);
        int m[8];
        for (int b = 0; b < 8; ++b) m[b] = (int)(((s24 >> (3 * b)) & 0x7U) + 2U);
        int8_t qw[64];
        for (int j = 0; j < 20; ++j) {
            const int c = x[i].qs[j] & 0x7F;
            qw[j]      = ggml_vq3_cb[c][0];
            qw[j + 22] = ggml_vq3_cb[c][1];
            qw[j + 44] = ggml_vq3_cb[c][2];
        }
        for (int j = 20; j < 22; ++j) {
            const int c = x[i].qs[j] & 0x7F;
            qw[j]      = ggml_vq3_cb[c][0];
            qw[j + 22] = ggml_vq3_cb[c][1];
        }
        int32_t sum0 = 0, sum1 = 0;
        for (int b = 0; b < 4; ++b) {
            int32_t sb = 0;
            for (int j = 0; j < 8; ++j) sb += (int32_t)qw[b * 8 + j] * (int32_t)y[2 * i + 0].qs[b * 8 + j];
            sum0 += sb * m[b];
        }
        for (int b = 4; b < 8; ++b) {
            int32_t sb = 0;
            for (int j = 0; j < 8; ++j) sb += (int32_t)qw[b * 8 + j] * (int32_t)y[2 * i + 1].qs[(b - 4) * 8 + j];
            sum1 += sb * m[b];
        }
        sumf += d0 * (GGML_CPU_FP16_TO_FP32(y[2 * i + 0].d) * (float)sum0 +
                      GGML_CPU_FP16_TO_FP32(y[2 * i + 1].d) * (float)sum1);
    }
    *s = sumf;
#endif
}

#if defined(__AVX2__) && !(defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__))
static inline __m256 mc_vq3_fmadd_ps_avx2(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline float mc_vq3_hsum8_avx2(__m256 v) {
    const __m128 res4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 res2 = _mm_add_ps(res4, _mm_movehl_ps(res4, res4));
    const __m128 res1 = _mm_add_ss(res2, _mm_movehdup_ps(res2));
    return _mm_cvtss_f32(res1);
}

static inline void ggml_vec_dot_vq3_64_q8_0_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    if (K == 8) {
        ggml_vec_dot_vq3_64_q8_0_1xK_avx2(n, s,     vx, vy,     4);
        ggml_vec_dot_vq3_64_q8_0_1xK_avx2(n, s + 4, vx, vy + 4, 4);
        return;
    }
    const int nb = n / QK_VQ3_64;
    const block_vq3_64 * GGML_RESTRICT x = (const block_vq3_64 *) vx;

    const __m256i shuf_mult = _mm256_setr_epi8(
        0, -128, 0, -128, 0, -128, 0, -128, 1, -128, 1, -128, 1, -128, 1, -128,
        2, -128, 2, -128, 2, -128, 2, -128, 3, -128, 3, -128, 3, -128, 3, -128
    );

    __m256 acc[4];
    for (int k = 0; k < K; ++k) {
        acc[k] = _mm256_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d) * GGML_VQ3_G;

        const uint32_t lo16 = (uint32_t) _mm_movemask_epi8(_mm_loadu_si128((const __m128i *) x[i].qs));
        uint32_t hi6 = 0;
        for (int j = 16; j < 22; ++j) {
            if (x[i].qs[j] & 0x80U) hi6 |= (1U << j);
        }
        const uint32_t s24 = lo16 | hi6 |
                             (((uint32_t)(x[i].qs[20] >> 6) & 1U) << 22) |
                             (((uint32_t)(x[i].qs[21] >> 6) & 1U) << 23);
        const uint64_t m_all = ggml_vq3_unpack_scales(s24);
        const __m256i vmult01 = _mm256_shuffle_epi8(_mm256_set1_epi32((int32_t)(uint32_t) m_all), shuf_mult);
        const __m256i vmult23 = _mm256_shuffle_epi8(_mm256_set1_epi32((int32_t)(uint32_t)(m_all >> 32)), shuf_mult);

        int8_t qw[64];
        for (int j = 0; j < 20; ++j) {
            const int c = x[i].qs[j] & 0x7F;
            qw[j]      = ggml_vq3_cb[c][0];
            qw[j + 22] = ggml_vq3_cb[c][1];
            qw[j + 44] = ggml_vq3_cb[c][2];
        }
        for (int j = 20; j < 22; ++j) {
            const int c = x[i].qs[j] & 0x7F;
            qw[j]      = ggml_vq3_cb[c][0];
            qw[j + 22] = ggml_vq3_cb[c][1];
        }

        const __m256i q01   = _mm256_loadu_si256((const __m256i *)(qw + 0));
        const __m256i q23   = _mm256_loadu_si256((const __m256i *)(qw + 32));
        const __m256i abs01 = _mm256_abs_epi8(q01);
        const __m256i abs23 = _mm256_abs_epi8(q23);

        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
            const __m256i q8_0 = _mm256_loadu_si256((const __m256i *) yk[2 * i + 0].qs);
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) yk[2 * i + 1].qs);
            const __m256i p01  = _mm256_maddubs_epi16(abs01, _mm256_sign_epi8(q8_0, q01));
            const __m256i p23  = _mm256_maddubs_epi16(abs23, _mm256_sign_epi8(q8_1, q23));
            const __m256i s01  = _mm256_madd_epi16(p01, vmult01);
            const __m256i s23  = _mm256_madd_epi16(p23, vmult23);
            acc[k] = mc_vq3_fmadd_ps_avx2(_mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(yk[2 * i + 0].d)), _mm256_cvtepi32_ps(s01), acc[k]);
            acc[k] = mc_vq3_fmadd_ps_avx2(_mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(yk[2 * i + 1].d)), _mm256_cvtepi32_ps(s23), acc[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        s[k] = mc_vq3_hsum8_avx2(acc[k]);
    }
}
#endif

void ggml_vec_dot_vq3_64_q8_0_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const int nb = n / QK_VQ3_64;
    const block_vq3_64 * GGML_RESTRICT x = (const block_vq3_64 *)vx;
    const block_q8_0 * GGML_RESTRICT y0 = (const block_q8_0 *)vy[0];
    const block_q8_0 * GGML_RESTRICT y1 = (const block_q8_0 *)vy[1];
    const block_q8_0 * GGML_RESTRICT y2 = (const block_q8_0 *)vy[2];
    const block_q8_0 * GGML_RESTRICT y3 = (const block_q8_0 *)vy[3];
    GGML_VQ3_64_INIT_CONSTS();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(), acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        GGML_VQ3_64_UNPACK_STEP(i);
        GGML_VQ3_64_DOT_COL(y0, acc0);
        GGML_VQ3_64_DOT_COL(y1, acc1);
        GGML_VQ3_64_DOT_COL(y2, acc2);
        GGML_VQ3_64_DOT_COL(y3, acc3);
    }
    s[0] = _mm512_reduce_add_ps(acc0); s[1] = _mm512_reduce_add_ps(acc1);
    s[2] = _mm512_reduce_add_ps(acc2); s[3] = _mm512_reduce_add_ps(acc3);
#elif defined(__AVX2__)
    ggml_vec_dot_vq3_64_q8_0_1xK_avx2(n, s, vx, vy, 4);
#else
    for (int k = 0; k < 4; ++k) ggml_vec_dot_vq3_64_q8_0(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_vq3_64_q8_0_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(_WIN32)
    ggml_vec_dot_vq3_64_q8_0_1x4(n, s, vx, vy);
    ggml_vec_dot_vq3_64_q8_0_1x4(n, s + 4, vx, vy + 4);
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const int nb = n / QK_VQ3_64;
    const block_vq3_64 * GGML_RESTRICT x = (const block_vq3_64 *)vx;
    const block_q8_0 * GGML_RESTRICT y0 = (const block_q8_0 *)vy[0];
    const block_q8_0 * GGML_RESTRICT y1 = (const block_q8_0 *)vy[1];
    const block_q8_0 * GGML_RESTRICT y2 = (const block_q8_0 *)vy[2];
    const block_q8_0 * GGML_RESTRICT y3 = (const block_q8_0 *)vy[3];
    const block_q8_0 * GGML_RESTRICT y4 = (const block_q8_0 *)vy[4];
    const block_q8_0 * GGML_RESTRICT y5 = (const block_q8_0 *)vy[5];
    const block_q8_0 * GGML_RESTRICT y6 = (const block_q8_0 *)vy[6];
    const block_q8_0 * GGML_RESTRICT y7 = (const block_q8_0 *)vy[7];
    GGML_VQ3_64_INIT_CONSTS();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(), acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps(), acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        GGML_VQ3_64_UNPACK_STEP(i);
        GGML_VQ3_64_DOT_COL(y0, acc0);
        GGML_VQ3_64_DOT_COL(y1, acc1);
        GGML_VQ3_64_DOT_COL(y2, acc2);
        GGML_VQ3_64_DOT_COL(y3, acc3);
        GGML_VQ3_64_DOT_COL(y4, acc4);
        GGML_VQ3_64_DOT_COL(y5, acc5);
        GGML_VQ3_64_DOT_COL(y6, acc6);
        GGML_VQ3_64_DOT_COL(y7, acc7);
    }
    s[0] = _mm512_reduce_add_ps(acc0); s[1] = _mm512_reduce_add_ps(acc1);
    s[2] = _mm512_reduce_add_ps(acc2); s[3] = _mm512_reduce_add_ps(acc3);
    s[4] = _mm512_reduce_add_ps(acc4); s[5] = _mm512_reduce_add_ps(acc5);
    s[6] = _mm512_reduce_add_ps(acc6); s[7] = _mm512_reduce_add_ps(acc7);
#elif defined(__AVX2__)
    ggml_vec_dot_vq3_64_q8_0_1xK_avx2(n, s, vx, vy, 8);
#else
    for (int k = 0; k < 8; ++k) ggml_vec_dot_vq3_64_q8_0(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_vq3_64_q8_0_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const int nb = n / QK_VQ3_64;
    const block_vq3_64 * GGML_RESTRICT x = (const block_vq3_64 *)vx;
    const block_q8_0 * GGML_RESTRICT y0 = (const block_q8_0 *)vy[0];
    const block_q8_0 * GGML_RESTRICT y1 = (const block_q8_0 *)vy[1];
    const block_q8_0 * GGML_RESTRICT y2 = (const block_q8_0 *)vy[2];
    GGML_VQ3_64_INIT_CONSTS();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps(), acc2 = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        GGML_VQ3_64_UNPACK_STEP(i);
        GGML_VQ3_64_DOT_COL(y0, acc0);
        GGML_VQ3_64_DOT_COL(y1, acc1);
        GGML_VQ3_64_DOT_COL(y2, acc2);
    }
    s[0] = _mm512_reduce_add_ps(acc0); s[1] = _mm512_reduce_add_ps(acc1); s[2] = _mm512_reduce_add_ps(acc2);
#elif defined(__AVX2__)
    ggml_vec_dot_vq3_64_q8_0_1xK_avx2(n, s, vx, vy, 3);
#else
    for (int k = 0; k < 3; ++k) ggml_vec_dot_vq3_64_q8_0(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_vq3_64_q8_0_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__)
    const int nb = n / QK_VQ3_64;
    const block_vq3_64 * GGML_RESTRICT x = (const block_vq3_64 *)vx;
    const block_q8_0 * GGML_RESTRICT y0 = (const block_q8_0 *)vy[0];
    const block_q8_0 * GGML_RESTRICT y1 = (const block_q8_0 *)vy[1];
    GGML_VQ3_64_INIT_CONSTS();
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        GGML_VQ3_64_UNPACK_STEP(i);
        GGML_VQ3_64_DOT_COL(y0, acc0);
        GGML_VQ3_64_DOT_COL(y1, acc1);
    }
    s[0] = _mm512_reduce_add_ps(acc0); s[1] = _mm512_reduce_add_ps(acc1);
#elif defined(__AVX2__)
    ggml_vec_dot_vq3_64_q8_0_1xK_avx2(n, s, vx, vy, 2);
#else
    for (int k = 0; k < 2; ++k) ggml_vec_dot_vq3_64_q8_0(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}
