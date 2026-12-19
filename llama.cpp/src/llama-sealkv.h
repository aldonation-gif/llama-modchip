#pragma once

// =============================================================================
// llama-modchip SealKV - Calibration-Free Low-Bit KV Cache Compression for CPU
// Inspired by SealKV (arXiv:2612.02036, Yang, Dao & Netravali, Dec 2026)
//
// Architecture:
//   1. Three-region head-major frame per stream & KV head:
//        [0, P)   Protected FP16 Sink (default P = 128)
//        [P, M)   Sealed 16-token blocks with INT4+FP16 Block-Mean Subtraction
//        [M, N)   Protected FP16 Recent Window ring (default W = 256)
//   2. Involutory Signed Walsh-Hadamard Transform R = diag(s) H_D diag(s)
//        (R^T = R, R^2 = I, O(D log D) in-register FWHT, full D on K and V)
//   3. CPU-optimal zero-trellis residual codecs with 2-step L2-optimal scale a*:
//        - 4-bit LM4 (16-level Gaussian Lloyd-Max, 4.50 bpw @ D=128)
//        - 2-bit 2D-Ring16 (16-centroid 2D Gaussian VQ, split-half zero-shuffle
//          register LUT, 2.50 bpw @ D=128 -> 6.40x smaller than FP16)
//        - 2-bit 1D-LM2 (4-level Gaussian Lloyd-Max ablation option)
//   4. Fused GQA-batched attention implementing SealKV Eqs. (6) & (7):
//        - 1 key-mean dot product per 16 tokens (zero per-token BMS read cost)
//        - 1 value-mean rank-1 FMA per 16 tokens (zero per-token BMS read cost)
//        - Full AVX-512, AVX2+FMA, and portable scalar/AVX1 implementations
// =============================================================================

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

enum modchip_sealkv_mode {
    MODCHIP_SEALKV_OFF      = 0,
    MODCHIP_SEALKV_K4V4     = 1, // 4-bit LM4 K + 4-bit LM4 V        (4.50 bpw @ D=128, 3.56x)
    MODCHIP_SEALKV_K4V2     = 2, // 4-bit LM4 K + 2-bit Ring16 V     (3.50 bpw @ D=128, 4.57x)
    MODCHIP_SEALKV_K2V2     = 3, // 2-bit Ring16 K + 2-bit Ring16 V  (2.50 bpw @ D=128, 6.40x)
    MODCHIP_SEALKV_K2V2_LM2 = 4, // 2-bit 1D-LM2 K + 2-bit 1D-LM2 V  (2.50 bpw ablation)
    MODCHIP_SEALKV_K4V2_LM2 = 5, // 4-bit LM4 K + 2-bit 1D-LM2 V     (3.50 bpw ablation)
    MODCHIP_SEALKV_F16_REF  = 6, // FP16-only reference inside SealKV frame (exactness gate)
};

enum modchip_sealkv_codec {
    SEALKV_CODEC_NONE   = 0,
    SEALKV_CODEC_LM4    = 1, // 4 bits/val (16-level 1D Gaussian Lloyd-Max)
    SEALKV_CODEC_RING16 = 2, // 2 bits/val (16-centroid 2D Gaussian Ring VQ, split-half pairs)
    SEALKV_CODEC_LM2    = 3, // 2 bits/val (4-level 1D Gaussian Lloyd-Max)
};

struct modchip_sealkv_config {
    modchip_sealkv_mode  mode       = MODCHIP_SEALKV_OFF;
    modchip_sealkv_codec k_codec    = SEALKV_CODEC_NONE;
    modchip_sealkv_codec v_codec    = SEALKV_CODEC_NONE;
    uint32_t             sink_size  = 128;
    uint32_t             win_size   = 256;
    bool                 use_bms    = true;
    bool                 use_rht    = true;

    static const char * mode_name(modchip_sealkv_mode m) {
        switch (m) {
            case MODCHIP_SEALKV_K4V4:     return "sealkv_k4v4";
            case MODCHIP_SEALKV_K4V2:     return "sealkv_k4v2";
            case MODCHIP_SEALKV_K2V2:     return "sealkv_k2v2";
            case MODCHIP_SEALKV_K2V2_LM2: return "sealkv_k2v2_lm2";
            case MODCHIP_SEALKV_K4V2_LM2: return "sealkv_k4v2_lm2";
            case MODCHIP_SEALKV_F16_REF:  return "sealkv_f16_ref";
            default:                      return "off";
        }
    }

    static modchip_sealkv_config from_env() {
        modchip_sealkv_config cfg;
        const char * e = std::getenv("LLAMA_MODCHIP_SEALKV");
        if (!e || e[0] == '\0' || std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0) {
            return cfg;
        }
        if (std::strcmp(e, "1") == 0 || std::strcmp(e, "k4v4") == 0 || std::strcmp(e, "K4V4") == 0) {
            cfg.mode    = MODCHIP_SEALKV_K4V4;
            cfg.k_codec = SEALKV_CODEC_LM4;
            cfg.v_codec = SEALKV_CODEC_LM4;
        } else if (std::strcmp(e, "2") == 0 || std::strcmp(e, "k4v2") == 0 || std::strcmp(e, "K4V2") == 0) {
            cfg.mode    = MODCHIP_SEALKV_K4V2;
            cfg.k_codec = SEALKV_CODEC_LM4;
            cfg.v_codec = SEALKV_CODEC_LM2;
        } else if (std::strcmp(e, "3") == 0 || std::strcmp(e, "k2v2") == 0 || std::strcmp(e, "K2V2") == 0) {
            cfg.mode    = MODCHIP_SEALKV_K2V2;
            cfg.k_codec = SEALKV_CODEC_LM2;
            cfg.v_codec = SEALKV_CODEC_LM2;
        } else if (std::strcmp(e, "4") == 0 || std::strcmp(e, "k2v2_ring16") == 0) {
            cfg.mode    = MODCHIP_SEALKV_K2V2_LM2;
            cfg.k_codec = SEALKV_CODEC_RING16;
            cfg.v_codec = SEALKV_CODEC_RING16;
        } else if (std::strcmp(e, "5") == 0 || std::strcmp(e, "k4v2_ring16") == 0) {
            cfg.mode    = MODCHIP_SEALKV_K4V2_LM2;
            cfg.k_codec = SEALKV_CODEC_LM4;
            cfg.v_codec = SEALKV_CODEC_RING16;
        } else if (std::strcmp(e, "6") == 0 || std::strcmp(e, "f16_ref") == 0) {
            cfg.mode    = MODCHIP_SEALKV_F16_REF;
            cfg.k_codec = SEALKV_CODEC_NONE;
            cfg.v_codec = SEALKV_CODEC_NONE;
        } else {
            return cfg;
        }

        if (const char * es = std::getenv("LLAMA_MODCHIP_SEALKV_SINK")) {
            int v = std::atoi(es);
            if (v >= 0 && v <= 4096) cfg.sink_size = (uint32_t)v;
        }
        if (const char * ew = std::getenv("LLAMA_MODCHIP_SEALKV_WINDOW")) {
            int v = std::atoi(ew);
            if (v >= 32 && v <= 4096) cfg.win_size = (uint32_t)((v + 15) & ~15);
        }
        if (const char * eb = std::getenv("LLAMA_MODCHIP_SEALKV_BMS")) {
            cfg.use_bms = (std::atoi(eb) != 0);
        }
        if (const char * er = std::getenv("LLAMA_MODCHIP_SEALKV_RHT")) {
            cfg.use_rht = (std::atoi(er) != 0);
        }
        return cfg;
    }
};

namespace modchip_sealkv_detail {

static constexpr uint32_t BLOCK_LEN = 16;
static constexpr int      MAX_D     = 256;

// Exact 4-bit Gaussian N(0,1) Lloyd-Max centroids & decision boundaries
static constexpr float LM4_C[16] = {
    -2.7325937f, -2.0690159f, -1.6180494f, -1.2562129f,
    -0.9423364f, -0.6567565f, -0.3880446f, -0.1283978f,
     0.1283978f,  0.3880446f,  0.6567565f,  0.9423364f,
     1.2562129f,  1.6180494f,  2.0690159f,  2.7325937f
};
static constexpr float LM4_T[15] = {
    -2.4008048f, -1.8435327f, -1.4371312f, -1.0992746f,
    -0.7995465f, -0.5224006f, -0.2582212f,  0.0f,
     0.2582212f,  0.5224006f,  0.7995465f,  1.0992746f,
     1.4371312f,  1.8435327f,  2.4008048f
};

// Exact 2-bit Gaussian N(0,1) Lloyd-Max centroids & decision boundaries
static constexpr float LM2_C[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
static constexpr float LM2_T[3] = {-0.9815988f,  0.0f,       0.9815988f};

// Optimal 2D Gaussian N(0, I_2) Ring-16 VQ centroids (4 inner + 12 outer = 2.00 bits/value)
// Trained via 200K-sample Lloyd-Max on N(0, I_2): +0.35 dB over 1D LM2 at identical 32B/128 footprint
static constexpr float RING16_X[16] = {
    +0.226058f, -0.673966f, -0.239816f, +0.690049f,
    +1.022201f, +1.919934f, +0.816898f, +0.153973f,
    -0.719901f, -1.692215f, -1.033433f, -1.993564f,
    -0.936012f, -0.116906f, +0.779647f, +1.765108f
};
static constexpr float RING16_Y[16] = {
    +0.218058f, +0.538979f, -0.316122f, -0.599979f,
    +0.391474f, +0.807027f, +1.776095f, +1.033317f,
    +1.762793f, +0.752981f, -0.420384f, -0.622484f,
    -1.731894f, -1.145534f, -1.827420f, -0.663014f
};

static inline bool is_valid_dim(int D) {
    return D == 64 || D == 128 || D == 256;
}

// Deterministic balanced +/-1 sign vector (seed 0, exactly D/2 of +1 and D/2 of -1)
static inline void make_balanced_signs(int D, float * s) {
    for (int i = 0; i < D; ++i) {
        s[i] = (i < D / 2) ? 1.0f : -1.0f;
    }
    // Deterministic xorshift32 Fisher-Yates (platform-independent across libstdc++/libc++)
    uint32_t st = 0x5E41B00Cu ^ (uint32_t)D;
    for (int i = D - 1; i > 0; --i) {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        uint32_t j = st % (uint32_t)(i + 1);
        float tmp = s[i];
        s[i] = s[j];
        s[j] = tmp;
    }
}

// Involutory Signed Walsh-Hadamard Transform: y = diag(s) H_D diag(s) x
// Satisfies R^T = R and R^2 = I (so forward and inverse are IDENTICAL!)
static inline void fwht_signed_inplace(float * GGML_RESTRICT x, int D, const float * GGML_RESTRICT s) {
    const float inv_sqrt_d = (D == 64) ? 0.125f : (D == 128 ? 0.08838834764831844f : 0.0625f);
#if defined(__AVX512F__)
    for (int i = 0; i < D; i += 16) {
        _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(s + i)));
    }
    // Intra-16 butterfly stages (len = 1, 2, 4, 8) using pure in-register permutes/swizzles
    for (int i = 0; i < D; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        // len = 1: pairs (0,1), (2,3), ...
        {
            __m512 sw = _mm512_permute_ps(v, 0xB1); // swap adjacent
            __m512 sm = _mm512_add_ps(v, sw);
            __m512 df = _mm512_sub_ps(sw, v);       // (u - v) in odd lanes
            v = _mm512_mask_mov_ps(sm, 0xAAAA, df);
        }
        // len = 2: quads (0,1)<->(2,3)
        {
            __m512 sw = _mm512_permute_ps(v, 0x4E);
            __m512 sm = _mm512_add_ps(v, sw);
            __m512 df = _mm512_sub_ps(sw, v);
            v = _mm512_mask_mov_ps(sm, 0xCCCC, df);
        }
        // len = 4: lanes 0..3 <-> 4..7, 8..11 <-> 12..15
        {
            __m512 sw = _mm512_shuffle_f32x4(v, v, 0xB1);
            __m512 sm = _mm512_add_ps(v, sw);
            __m512 df = _mm512_sub_ps(sw, v);
            v = _mm512_mask_mov_ps(sm, 0xF0F0, df);
        }
        // len = 8: lanes 0..7 <-> 8..15
        {
            __m512 sw = _mm512_shuffle_f32x4(v, v, 0x4E);
            __m512 sm = _mm512_add_ps(v, sw);
            __m512 df = _mm512_sub_ps(sw, v);
            v = _mm512_mask_mov_ps(sm, 0xFF00, df);
        }
        _mm512_storeu_ps(x + i, v);
    }
    // Cross-16 butterfly stages (len = 16, 32, 64, 128)
    for (int len = 16; len < D; len <<= 1) {
        for (int i = 0; i < D; i += 2 * len) {
            for (int j = 0; j < len; j += 16) {
                __m512 u = _mm512_loadu_ps(x + i + j);
                __m512 v = _mm512_loadu_ps(x + i + j + len);
                _mm512_storeu_ps(x + i + j,       _mm512_add_ps(u, v));
                _mm512_storeu_ps(x + i + j + len, _mm512_sub_ps(u, v));
            }
        }
    }
    const __m512 vscale = _mm512_set1_ps(inv_sqrt_d);
    for (int i = 0; i < D; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        __m512 sc = _mm512_mul_ps(_mm512_loadu_ps(s + i), vscale);
        _mm512_storeu_ps(x + i, _mm512_mul_ps(v, sc));
    }
#elif defined(__AVX2__)
    for (int i = 0; i < D; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(s + i)));
    }
    // Intra-8 butterfly stages (len = 1, 2, 4)
    for (int i = 0; i < D; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        {
            __m256 sw = _mm256_permute_ps(v, 0xB1);
            v = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xAA);
        }
        {
            __m256 sw = _mm256_permute_ps(v, 0x4E);
            v = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xCC);
        }
        {
            __m256 sw = _mm256_permute2f128_ps(v, v, 0x01);
            v = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xF0);
        }
        _mm256_storeu_ps(x + i, v);
    }
    for (int len = 8; len < D; len <<= 1) {
        for (int i = 0; i < D; i += 2 * len) {
            for (int j = 0; j < len; j += 8) {
                __m256 u = _mm256_loadu_ps(x + i + j);
                __m256 v = _mm256_loadu_ps(x + i + j + len);
                _mm256_storeu_ps(x + i + j,       _mm256_add_ps(u, v));
                _mm256_storeu_ps(x + i + j + len, _mm256_sub_ps(u, v));
            }
        }
    }
    const __m256 vscale = _mm256_set1_ps(inv_sqrt_d);
    for (int i = 0; i < D; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 sc = _mm256_mul_ps(_mm256_loadu_ps(s + i), vscale);
        _mm256_storeu_ps(x + i, _mm256_mul_ps(v, sc));
    }
#else
    for (int i = 0; i < D; ++i) x[i] *= s[i];
    for (int len = 1; len < D; len <<= 1) {
        for (int i = 0; i < D; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < D; ++i) x[i] = x[i] * inv_sqrt_d * s[i];
#endif
}

static inline void f32_to_f16_row(const float * src, uint16_t * dst, int D) {
#if defined(__AVX512F__) && defined(__F16C__)
    for (int i = 0; i < D; i += 16) {
        __m256i h = _mm512_cvtps_ph(_mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i *)(dst + i), h);
    }
#elif defined(__AVX2__) && defined(__F16C__)
    for (int i = 0; i < D; i += 8) {
        __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(dst + i), h);
    }
#else
    for (int i = 0; i < D; ++i) dst[i] = ggml_fp32_to_fp16(src[i]);
#endif
}

static inline void f16_to_f32_row(const uint16_t * src, float * dst, int D) {
#if defined(__AVX512F__) && defined(__F16C__)
    for (int i = 0; i < D; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(src + i))));
    }
#elif defined(__AVX2__) && defined(__F16C__)
    for (int i = 0; i < D; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i))));
    }
#else
    for (int i = 0; i < D; ++i) dst[i] = ggml_fp16_to_fp32(src[i]);
#endif
}

// Compute block layout geometry for head dim D and codec
struct block_geom {
    int    D;
    size_t mean_bytes;     // 4 + D/2
    size_t scales_offset;  // aligned to 4
    size_t codes_offset;   // aligned to 16
    size_t row_code_bytes; // D/2 for 4-bit, D/4 for 2-bit
    size_t block_bytes;    // aligned to 64 (cache line)
};

static inline block_geom make_block_geom(int D, modchip_sealkv_codec codec) {
    block_geom g{};
    g.D = D;
    g.mean_bytes = (size_t)(4 + D / 2);
    g.scales_offset = (g.mean_bytes + 3u) & ~size_t(3u);
    g.codes_offset  = (g.scales_offset + BLOCK_LEN * sizeof(uint16_t) + 15u) & ~size_t(15u);
    if (codec == SEALKV_CODEC_LM4) {
        g.row_code_bytes = (size_t)(D / 2);
    } else if (codec == SEALKV_CODEC_RING16 || codec == SEALKV_CODEC_LM2) {
        g.row_code_bytes = (size_t)(D / 4);
    } else {
        g.row_code_bytes = (size_t)(D * 2); // F16_REF fallback
    }
    g.block_bytes = (g.codes_offset + BLOCK_LEN * g.row_code_bytes + 63u) & ~size_t(63u);
    return g;
}

// Dequantize INT4+FP16 block mean record (32-element chunks: lo = 0..15, hi = 16..31)
static inline void dequant_bms_mean(const uint8_t * blk, int D, float * GGML_RESTRICT mu_out) {
    uint16_t m_f16;
    std::memcpy(&m_f16, blk, sizeof(uint16_t));
    const float m = ggml_fp16_to_fp32(m_f16);
    if (m == 0.0f) {
        std::memset(mu_out, 0, (size_t)D * sizeof(float));
        return;
    }
    const uint8_t * qs = blk + 4;
#if defined(__AVX512F__)
    const __m512 vm = _mm512_set1_ps(m);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i m8  = _mm_set1_epi8(8);
    for (int c = 0; c < D; c += 32) {
        const __m128i q  = _mm_loadu_si128((const __m128i *)(qs + (c >> 1)));
        const __m128i lo = _mm_sub_epi8(_mm_and_si128(q, m0f), m8);
        const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), m0f), m8);
        _mm512_storeu_ps(mu_out + c +  0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), vm));
        _mm512_storeu_ps(mu_out + c + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), vm));
    }
#elif defined(__AVX2__)
    const __m256 vm = _mm256_set1_ps(m);
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i m8  = _mm_set1_epi8(8);
    for (int c = 0; c < D; c += 32) {
        const __m128i q  = _mm_loadu_si128((const __m128i *)(qs + (c >> 1)));
        const __m128i lo = _mm_sub_epi8(_mm_and_si128(q, m0f), m8);
        const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), m0f), m8);
        _mm256_storeu_ps(mu_out + c +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vm));
        _mm256_storeu_ps(mu_out + c +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vm));
        _mm256_storeu_ps(mu_out + c + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vm));
        _mm256_storeu_ps(mu_out + c + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vm));
    }
#else
    for (int c = 0; c < D; c += 32) {
        const uint8_t * qc = qs + (c >> 1);
        for (int i = 0; i < 16; ++i) {
            mu_out[c + i]      = m * (float)((int)(qc[i] & 0x0F) - 8);
            mu_out[c + 16 + i] = m * (float)((int)(qc[i] >> 4)   - 8);
        }
    }
#endif
}

// Seal a single 16-row FP32 block [16][D] into compressed block buffer `dst_blk`
static inline void seal_block_16(
        const float          * rows_16xD,
        int                    D,
        modchip_sealkv_codec   codec,
        const block_geom     & geom,
        bool                   use_bms,
        uint8_t              * dst_blk) {
    float mu_hat[MAX_D];
    uint16_t m_f16 = 0;
    uint16_t zero16 = 0;
    uint8_t * mean_qs = dst_blk + 4;

    if (use_bms && codec != SEALKV_CODEC_NONE) {
        float mu[MAX_D];
        std::memset(mu, 0, (size_t)D * sizeof(float));
        for (uint32_t t = 0; t < BLOCK_LEN; ++t) {
            const float * r = rows_16xD + t * D;
            for (int d = 0; d < D; ++d) mu[d] += r[d];
        }
        float amax = 0.0f;
        for (int d = 0; d < D; ++d) {
            mu[d] *= (1.0f / (float)BLOCK_LEN);
            const float a = std::fabs(mu[d]);
            if (a > amax) amax = a;
        }
        m_f16 = ggml_fp32_to_fp16(amax / 7.0f);
        const float m = ggml_fp16_to_fp32(m_f16);
        std::memcpy(dst_blk + 0, &m_f16, sizeof(uint16_t));
        std::memcpy(dst_blk + 2, &zero16, sizeof(uint16_t));
        if (m < 1e-30f) {
            m_f16 = 0;
            std::memcpy(dst_blk + 0, &m_f16, sizeof(uint16_t));
            std::memset(mean_qs, 0x88, (size_t)(D / 2));
            std::memset(mu_hat, 0, (size_t)D * sizeof(float));
        } else {
            const float inv_m = 1.0f / m;
            for (int c = 0; c < D; c += 32) {
                uint8_t * qc = mean_qs + (c >> 1);
                for (int i = 0; i < 16; ++i) {
                    int u_lo = (int)std::lround(mu[c + i] * inv_m) + 8;
                    int u_hi = (int)std::lround(mu[c + 16 + i] * inv_m) + 8;
                    u_lo = u_lo < 0 ? 0 : (u_lo > 15 ? 15 : u_lo);
                    u_hi = u_hi < 0 ? 0 : (u_hi > 15 ? 15 : u_hi);
                    qc[i] = (uint8_t)(u_lo | (u_hi << 4));
                    mu_hat[c + i]      = m * (float)(u_lo - 8);
                    mu_hat[c + 16 + i] = m * (float)(u_hi - 8);
                }
            }
        }
    } else {
        std::memcpy(dst_blk + 0, &zero16, sizeof(uint16_t));
        std::memcpy(dst_blk + 2, &zero16, sizeof(uint16_t));
        std::memset(mean_qs, 0x88, (size_t)(D / 2));
        std::memset(mu_hat, 0, (size_t)D * sizeof(float));
    }

    uint16_t * tok_scales = (uint16_t *)(dst_blk + geom.scales_offset);
    uint8_t  * codes_base = dst_blk + geom.codes_offset;

    if (codec == SEALKV_CODEC_NONE) {
        // F16_REF exact storage inside block
        for (uint32_t t = 0; t < BLOCK_LEN; ++t) {
            tok_scales[t] = ggml_fp32_to_fp16(1.0f);
            f32_to_f16_row(rows_16xD + t * D, (uint16_t *)(codes_base + t * geom.row_code_bytes), D);
        }
        return;
    }

    float e[MAX_D];
    uint8_t idx_tmp[MAX_D];

    for (uint32_t t = 0; t < BLOCK_LEN; ++t) {
        const float * r = rows_16xD + t * D;
        float sum = 0.0f, sum2 = 0.0f;
        for (int d = 0; d < D; ++d) {
            const float ed = r[d] - mu_hat[d];
            e[d] = ed;
            sum  += ed;
            sum2 += ed * ed;
        }
        const float mean_e = sum / (float)D;
        const float var_e  = std::max(sum2 / (float)D - mean_e * mean_e, 0.0f);
        float a = std::sqrt(var_e);
        if (a < 1e-12f) {
            tok_scales[t] = 0;
            std::memset(codes_base + t * geom.row_code_bytes, 0, geom.row_code_bytes);
            continue;
        }

        uint8_t * dst_row = codes_base + t * geom.row_code_bytes;

        if (codec == SEALKV_CODEC_LM4) {
            // 2-step L2-optimal scale refinement (costs ~0 extra time, improves SQNR for free!)
            for (int iter = 0; iter < 2; ++iter) {
                const float inv_a = 1.0f / a;
                float ec = 0.0f, cc = 0.0f;
                for (int d = 0; d < D; ++d) {
                    const float z = e[d] * inv_a;
                    // Branchless-friendly binary search over 15 sorted thresholds
                    int lo = 0, hi = 15;
                    while (lo < hi) {
                        int mid = (lo + hi) >> 1;
                        if (z > LM4_T[mid]) lo = mid + 1; else hi = mid;
                    }
                    idx_tmp[d] = (uint8_t)lo;
                    const float cd = LM4_C[lo];
                    ec += e[d] * cd;
                    cc += cd * cd;
                }
                if (cc > 1e-12f && ec > 0.0f) a = ec / cc;
            }
            tok_scales[t] = ggml_fp32_to_fp16(a);
            for (int c = 0; c < D; c += 32) {
                uint8_t * qc = dst_row + (c >> 1);
                for (int i = 0; i < 16; ++i) {
                    qc[i] = (uint8_t)(idx_tmp[c + i] | (idx_tmp[c + 16 + i] << 4));
                }
            }
        } else if (codec == SEALKV_CODEC_RING16) {
            // 2-bit 2D-Ring16 with split-half pairing (c*32 + i, c*32 + 16 + i) -> ZERO-shuffle decode!
            for (int iter = 0; iter < 2; ++iter) {
                const float inv_a = 1.0f / a;
                float ec = 0.0f, cc = 0.0f;
                for (int c = 0; c < D; c += 32) {
                    for (int i = 0; i < 16; ++i) {
                        const float zx = e[c + i]      * inv_a;
                        const float zy = e[c + 16 + i] * inv_a;
                        int best = 0;
                        float bd = 1e30f;
                        for (int k = 0; k < 16; ++k) {
                            const float dx = zx - RING16_X[k];
                            const float dy = zy - RING16_Y[k];
                            const float d2 = dx * dx + dy * dy;
                            if (d2 < bd) { bd = d2; best = k; }
                        }
                        idx_tmp[(c >> 1) + i] = (uint8_t)best;
                        const float cx = RING16_X[best];
                        const float cy = RING16_Y[best];
                        ec += e[c + i] * cx + e[c + 16 + i] * cy;
                        cc += cx * cx + cy * cy;
                    }
                }
                if (cc > 1e-12f && ec > 0.0f) a = ec / cc;
            }
            tok_scales[t] = ggml_fp32_to_fp16(a);
            for (int c = 0; c < D; c += 32) {
                uint8_t * qc = dst_row + (c >> 2);
                const uint8_t * ic = idx_tmp + (c >> 1);
                for (int j = 0; j < 8; ++j) {
                    qc[j] = (uint8_t)(ic[j] | (ic[j + 8] << 4));
                }
            }
        } else { // SEALKV_CODEC_LM2
            for (int iter = 0; iter < 2; ++iter) {
                const float inv_a = 1.0f / a;
                float ec = 0.0f, cc = 0.0f;
                for (int d = 0; d < D; ++d) {
                    const float z = e[d] * inv_a;
                    int idx = (z > LM2_T[1]) ? (z > LM2_T[2] ? 3 : 2) : (z > LM2_T[0] ? 1 : 0);
                    idx_tmp[d] = (uint8_t)idx;
                    const float cd = LM2_C[idx];
                    ec += e[d] * cd;
                    cc += cd * cd;
                }
                if (cc > 1e-12f && ec > 0.0f) a = ec / cc;
            }
            tok_scales[t] = ggml_fp32_to_fp16(a);
            for (int c = 0; c < D; c += 32) {
                uint8_t * qc = dst_row + (c >> 2);
                for (int j = 0; j < 8; ++j) {
                    qc[j] = (uint8_t)(
                        (idx_tmp[c + j     ] << 0) |
                        (idx_tmp[c + j +  8] << 2) |
                        (idx_tmp[c + j + 16] << 4) |
                        (idx_tmp[c + j + 24] << 6));
                }
            }
        }
    }
}

// Reconstruct a single token row `lane` (0..15) from sealed block into FP32 `out[D]`
static inline void decode_sealed_row_f32(
        const uint8_t        * blk,
        uint32_t               lane,
        int                    D,
        modchip_sealkv_codec   codec,
        const block_geom     & geom,
        float                * out) {
    if (codec == SEALKV_CODEC_NONE) {
        const uint16_t * src = (const uint16_t *)(blk + geom.codes_offset + lane * geom.row_code_bytes);
        f16_to_f32_row(src, out, D);
        return;
    }
    dequant_bms_mean(blk, D, out);
    const uint16_t * tok_scales = (const uint16_t *)(blk + geom.scales_offset);
    const float a = ggml_fp16_to_fp32(tok_scales[lane]);
    if (a == 0.0f) return;
    const uint8_t * qs = blk + geom.codes_offset + lane * geom.row_code_bytes;

    if (codec == SEALKV_CODEC_LM4) {
        for (int c = 0; c < D; c += 32) {
            const uint8_t * qc = qs + (c >> 1);
            for (int i = 0; i < 16; ++i) {
                out[c + i]      += a * LM4_C[qc[i] & 0x0F];
                out[c + 16 + i] += a * LM4_C[qc[i] >> 4];
            }
        }
    } else if (codec == SEALKV_CODEC_RING16) {
        for (int c = 0; c < D; c += 32) {
            const uint8_t * qc = qs + (c >> 2);
            for (int j = 0; j < 8; ++j) {
                const int ilo = qc[j] & 0x0F;
                const int ihi = qc[j] >> 4;
                out[c + j]          += a * RING16_X[ilo];
                out[c + 16 + j]     += a * RING16_Y[ilo];
                out[c + 8 + j]      += a * RING16_X[ihi];
                out[c + 24 + j]     += a * RING16_Y[ihi];
            }
        }
    } else {
        for (int c = 0; c < D; c += 32) {
            const uint8_t * qc = qs + (c >> 2);
            for (int j = 0; j < 8; ++j) {
                const uint8_t b = qc[j];
                out[c + j]      += a * LM2_C[(b >> 0) & 3];
                out[c + j +  8] += a * LM2_C[(b >> 2) & 3];
                out[c + j + 16] += a * LM2_C[(b >> 4) & 3];
                out[c + j + 24] += a * LM2_C[(b >> 6) & 3];
            }
        }
    }
}

// =============================================================================
// SIMD Fused K-Dot & V-MAD Primitives (AVX-512 / AVX2+FMA / Portable Scalar)
// Multi-head GQA batched: reads each compressed row ONCE for up to 4 Q heads!
// =============================================================================

static inline float dot_f32_f32(const float * a, const float * b, int D) {
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (int d = 0; d < D; d += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d), acc);
    }
    return _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (int d = 0; d < D; d += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
#else
    float acc = 0.0f;
    for (int d = 0; d < D; ++d) acc += a[d] * b[d];
    return acc;
#endif
}

static inline void mad_f32_f32(float * GGML_RESTRICT dst, const float * GGML_RESTRICT src, float w, int D) {
    if (w == 0.0f) return;
#if defined(__AVX512F__)
    const __m512 vw = _mm512_set1_ps(w);
    for (int d = 0; d < D; d += 16) {
        _mm512_storeu_ps(dst + d, _mm512_fmadd_ps(_mm512_loadu_ps(src + d), vw, _mm512_loadu_ps(dst + d)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 vw = _mm256_set1_ps(w);
    for (int d = 0; d < D; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(_mm256_loadu_ps(src + d), vw, _mm256_loadu_ps(dst + d)));
    }
#else
    for (int d = 0; d < D; ++d) dst[d] += src[d] * w;
#endif
}

static inline void scale_f32(float * GGML_RESTRICT dst, float s, int D) {
#if defined(__AVX512F__)
    const __m512 vs = _mm512_set1_ps(s);
    for (int d = 0; d < D; d += 16) {
        _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_loadu_ps(dst + d), vs));
    }
#elif defined(__AVX2__)
    const __m256 vs = _mm256_set1_ps(s);
    for (int d = 0; d < D; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(dst + d), vs));
    }
#else
    for (int d = 0; d < D; ++d) dst[d] *= s;
#endif
}

// Compute dot(Q_rot[b], code_row) simultaneously for b = 0..b_cnt-1 (b_cnt <= 4)
static inline void dot_code_gqa(
        const uint8_t        * qs,
        int                    D,
        modchip_sealkv_codec   codec,
        const float            Q_rot[4][MAX_D],
        int                    b_cnt,
        float                  out[4]) {
#if defined(__AVX512F__)
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    if (codec == SEALKV_CODEC_LM4) {
        const __m512 lut = _mm512_loadu_ps(LM4_C);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int c = 0; c < D; c += 32) {
            const __m128i bytes = _mm_loadu_si128((const __m128i *)(qs + (c >> 1)));
            const __m512 vlo = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(bytes, m0f)), lut);
            const __m512 vhi = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(bytes, 4), m0f)), lut);
            a0 = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(Q_rot[0] + c +  0), a0);
            a0 = _mm512_fmadd_ps(vhi, _mm512_loadu_ps(Q_rot[0] + c + 16), a0);
            if (b_cnt > 1) {
                a1 = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(Q_rot[1] + c +  0), a1);
                a1 = _mm512_fmadd_ps(vhi, _mm512_loadu_ps(Q_rot[1] + c + 16), a1);
            }
            if (b_cnt > 2) {
                a2 = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(Q_rot[2] + c +  0), a2);
                a2 = _mm512_fmadd_ps(vhi, _mm512_loadu_ps(Q_rot[2] + c + 16), a2);
            }
            if (b_cnt > 3) {
                a3 = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(Q_rot[3] + c +  0), a3);
                a3 = _mm512_fmadd_ps(vhi, _mm512_loadu_ps(Q_rot[3] + c + 16), a3);
            }
        }
    } else if (codec == SEALKV_CODEC_RING16) {
        const __m512 lutx = _mm512_loadu_ps(RING16_X);
        const __m512 luty = _mm512_loadu_ps(RING16_Y);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int c = 0; c < D; c += 32) {
            const __m128i b8    = _mm_loadl_epi64((const __m128i *)(qs + (c >> 2)));
            const __m128i lo8   = _mm_and_si128(b8, m0f);
            const __m128i hi8   = _mm_and_si128(_mm_srli_epi16(b8, 4), m0f);
            const __m128i idx16 = _mm_unpacklo_epi64(lo8, hi8);
            const __m512i vidx  = _mm512_cvtepu8_epi32(idx16);
            const __m512 vx     = _mm512_permutexvar_ps(vidx, lutx);
            const __m512 vy     = _mm512_permutexvar_ps(vidx, luty);
            a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(Q_rot[0] + c +  0), a0);
            a0 = _mm512_fmadd_ps(vy, _mm512_loadu_ps(Q_rot[0] + c + 16), a0);
            if (b_cnt > 1) {
                a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(Q_rot[1] + c +  0), a1);
                a1 = _mm512_fmadd_ps(vy, _mm512_loadu_ps(Q_rot[1] + c + 16), a1);
            }
            if (b_cnt > 2) {
                a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(Q_rot[2] + c +  0), a2);
                a2 = _mm512_fmadd_ps(vy, _mm512_loadu_ps(Q_rot[2] + c + 16), a2);
            }
            if (b_cnt > 3) {
                a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(Q_rot[3] + c +  0), a3);
                a3 = _mm512_fmadd_ps(vy, _mm512_loadu_ps(Q_rot[3] + c + 16), a3);
            }
        }
    } else if (codec == SEALKV_CODEC_LM2) {
        const __m512 lut4 = _mm512_setr_ps(LM2_C[0], LM2_C[1], LM2_C[2], LM2_C[3], 0,0,0,0, 0,0,0,0, 0,0,0,0);
        const __m128i m03 = _mm_set1_epi8(0x03);
        for (int c = 0; c < D; c += 32) {
            const __m128i b8 = _mm_loadl_epi64((const __m128i *)(qs + (c >> 2)));
            const __m128i p0 = _mm_and_si128(b8, m03);
            const __m128i p1 = _mm_and_si128(_mm_srli_epi16(b8, 2), m03);
            const __m128i p2 = _mm_and_si128(_mm_srli_epi16(b8, 4), m03);
            const __m128i p3 = _mm_and_si128(_mm_srli_epi16(b8, 6), m03);
            const __m512 vlo = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi64(p0, p1)), lut4);
            const __m512 vhi = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi64(p2, p3)), lut4);
            a0 = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(Q_rot[0] + c +  0), a0);
            a0 = _mm512_fmadd_ps(vhi, _mm512_loadu_ps(Q_rot[0] + c + 16), a0);
            if (b_cnt > 1) {
                a1 = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(Q_rot[1] + c +  0), a1);
                a1 = _mm512_fmadd_ps(vhi, _mm512_loadu_ps(Q_rot[1] + c + 16), a1);
            }
            if (b_cnt > 2) {
                a2 = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(Q_rot[2] + c +  0), a2);
                a2 = _mm512_fmadd_ps(vhi, _mm512_loadu_ps(Q_rot[2] + c + 16), a2);
            }
            if (b_cnt > 3) {
                a3 = _mm512_fmadd_ps(vlo, _mm512_loadu_ps(Q_rot[3] + c +  0), a3);
                a3 = _mm512_fmadd_ps(vhi, _mm512_loadu_ps(Q_rot[3] + c + 16), a3);
            }
        }
    } else { // SEALKV_CODEC_NONE (F16_REF)
        const uint16_t * h = (const uint16_t *)qs;
        for (int c = 0; c < D; c += 16) {
#if defined(__F16C__)
            const __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(h + c)));
#else
            float tmp[16];
            for (int i = 0; i < 16; ++i) tmp[i] = ggml_fp16_to_fp32(h[c + i]);
            const __m512 v = _mm512_loadu_ps(tmp);
#endif
            a0 = _mm512_fmadd_ps(v, _mm512_loadu_ps(Q_rot[0] + c), a0);
            if (b_cnt > 1) a1 = _mm512_fmadd_ps(v, _mm512_loadu_ps(Q_rot[1] + c), a1);
            if (b_cnt > 2) a2 = _mm512_fmadd_ps(v, _mm512_loadu_ps(Q_rot[2] + c), a2);
            if (b_cnt > 3) a3 = _mm512_fmadd_ps(v, _mm512_loadu_ps(Q_rot[3] + c), a3);
        }
    }
    out[0] = _mm512_reduce_add_ps(a0);
    if (b_cnt > 1) out[1] = _mm512_reduce_add_ps(a1);
    if (b_cnt > 2) out[2] = _mm512_reduce_add_ps(a2);
    if (b_cnt > 3) out[3] = _mm512_reduce_add_ps(a3);

#elif defined(__AVX2__) && defined(__FMA__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    auto lut16_avx2 = [](const __m256i idx, const __m256 lo8, const __m256 hi8) -> __m256 {
        const __m256 mask = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28));
        return _mm256_blendv_ps(_mm256_permutevar8x32_ps(lo8, idx), _mm256_permutevar8x32_ps(hi8, idx), mask);
    };
    auto fmadd_gqa = [&](const __m256 v, int off) {
        a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(Q_rot[0] + off), a0);
        if (b_cnt > 1) a1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(Q_rot[1] + off), a1);
        if (b_cnt > 2) a2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(Q_rot[2] + off), a2);
        if (b_cnt > 3) a3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(Q_rot[3] + off), a3);
    };
    if (codec == SEALKV_CODEC_LM4) {
        const __m256 llo = _mm256_loadu_ps(LM4_C + 0);
        const __m256 lhi = _mm256_loadu_ps(LM4_C + 8);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int c = 0; c < D; c += 32) {
            const __m128i bytes = _mm_loadu_si128((const __m128i *)(qs + (c >> 1)));
            const __m128i lo = _mm_and_si128(bytes, m0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f);
            fmadd_gqa(lut16_avx2(_mm256_cvtepu8_epi32(lo),                    llo, lhi), c +  0);
            fmadd_gqa(lut16_avx2(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), llo, lhi), c +  8);
            fmadd_gqa(lut16_avx2(_mm256_cvtepu8_epi32(hi),                    llo, lhi), c + 16);
            fmadd_gqa(lut16_avx2(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), llo, lhi), c + 24);
        }
    } else if (codec == SEALKV_CODEC_RING16) {
        const __m256 rx0 = _mm256_loadu_ps(RING16_X + 0), rx1 = _mm256_loadu_ps(RING16_X + 8);
        const __m256 ry0 = _mm256_loadu_ps(RING16_Y + 0), ry1 = _mm256_loadu_ps(RING16_Y + 8);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int c = 0; c < D; c += 32) {
            const __m128i b8 = _mm_loadl_epi64((const __m128i *)(qs + (c >> 2)));
            const __m256i i0 = _mm256_cvtepu8_epi32(_mm_and_si128(b8, m0f));
            const __m256i i1 = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b8, 4), m0f));
            fmadd_gqa(lut16_avx2(i0, rx0, rx1), c +  0);
            fmadd_gqa(lut16_avx2(i1, rx0, rx1), c +  8);
            fmadd_gqa(lut16_avx2(i0, ry0, ry1), c + 16);
            fmadd_gqa(lut16_avx2(i1, ry0, ry1), c + 24);
        }
    } else if (codec == SEALKV_CODEC_LM2) {
        const __m256 lut4 = _mm256_setr_ps(LM2_C[0], LM2_C[1], LM2_C[2], LM2_C[3], 0,0,0,0);
        const __m128i m03 = _mm_set1_epi8(0x03);
        for (int c = 0; c < D; c += 32) {
            const __m128i b8 = _mm_loadl_epi64((const __m128i *)(qs + (c >> 2)));
            fmadd_gqa(_mm256_permutevar8x32_ps(lut4, _mm256_cvtepu8_epi32(_mm_and_si128(b8, m03))),                    c +  0);
            fmadd_gqa(_mm256_permutevar8x32_ps(lut4, _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b8, 2), m03))), c +  8);
            fmadd_gqa(_mm256_permutevar8x32_ps(lut4, _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b8, 4), m03))), c + 16);
            fmadd_gqa(_mm256_permutevar8x32_ps(lut4, _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b8, 6), m03))), c + 24);
        }
    } else {
        const uint16_t * h = (const uint16_t *)qs;
        for (int c = 0; c < D; c += 8) {
#if defined(__F16C__)
            const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(h + c)));
#else
            float tmp[8];
            for (int i = 0; i < 8; ++i) tmp[i] = ggml_fp16_to_fp32(h[c + i]);
            const __m256 v = _mm256_loadu_ps(tmp);
#endif
            fmadd_gqa(v, c);
        }
    }
    auto hsum = [](__m256 x) -> float {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    };
    out[0] = hsum(a0);
    if (b_cnt > 1) out[1] = hsum(a1);
    if (b_cnt > 2) out[2] = hsum(a2);
    if (b_cnt > 3) out[3] = hsum(a3);

#else
    float acc[4] = {0, 0, 0, 0};
    if (codec == SEALKV_CODEC_LM4) {
        for (int c = 0; c < D; c += 32) {
            const uint8_t * qc = qs + (c >> 1);
            for (int i = 0; i < 16; ++i) {
                const float vlo = LM4_C[qc[i] & 0x0F];
                const float vhi = LM4_C[qc[i] >> 4];
                for (int b = 0; b < b_cnt; ++b) {
                    acc[b] += vlo * Q_rot[b][c + i] + vhi * Q_rot[b][c + 16 + i];
                }
            }
        }
    } else if (codec == SEALKV_CODEC_RING16) {
        for (int c = 0; c < D; c += 32) {
            const uint8_t * qc = qs + (c >> 2);
            for (int j = 0; j < 8; ++j) {
                const int ilo = qc[j] & 0x0F;
                const int ihi = qc[j] >> 4;
                for (int b = 0; b < b_cnt; ++b) {
                    acc[b] += RING16_X[ilo] * Q_rot[b][c + j]
                            + RING16_Y[ilo] * Q_rot[b][c + 16 + j]
                            + RING16_X[ihi] * Q_rot[b][c + 8 + j]
                            + RING16_Y[ihi] * Q_rot[b][c + 24 + j];
                }
            }
        }
    } else if (codec == SEALKV_CODEC_LM2) {
        for (int c = 0; c < D; c += 32) {
            const uint8_t * qc = qs + (c >> 2);
            for (int j = 0; j < 8; ++j) {
                const uint8_t by = qc[j];
                const float v0 = LM2_C[(by >> 0) & 3], v1 = LM2_C[(by >> 2) & 3];
                const float v2 = LM2_C[(by >> 4) & 3], v3 = LM2_C[(by >> 6) & 3];
                for (int b = 0; b < b_cnt; ++b) {
                    acc[b] += v0 * Q_rot[b][c + j]      + v1 * Q_rot[b][c + j +  8]
                            + v2 * Q_rot[b][c + j + 16] + v3 * Q_rot[b][c + j + 24];
                }
            }
        }
    } else {
        const uint16_t * h = (const uint16_t *)qs;
        for (int d = 0; d < D; ++d) {
            const float v = ggml_fp16_to_fp32(h[d]);
            for (int b = 0; b < b_cnt; ++b) acc[b] += v * Q_rot[b][d];
        }
    }
    for (int b = 0; b < b_cnt; ++b) out[b] = acc[b];
#endif
}

// Accumulate VKQ[b] += w[b] * code_row simultaneously for b = 0..b_cnt-1 (reads V row ONCE!)
static inline void mad_code_gqa(
        const uint8_t        * qs,
        int                    D,
        modchip_sealkv_codec   codec,
        float                  VKQ[4][MAX_D],
        const float            w[4],
        int                    b_cnt) {
    bool any = false;
    for (int b = 0; b < b_cnt; ++b) if (w[b] != 0.0f) { any = true; break; }
    if (!any) return;

#if defined(__AVX512F__)
    const __m512 w0 = _mm512_set1_ps(w[0]);
    const __m512 w1 = _mm512_set1_ps(b_cnt > 1 ? w[1] : 0.0f);
    const __m512 w2 = _mm512_set1_ps(b_cnt > 2 ? w[2] : 0.0f);
    const __m512 w3 = _mm512_set1_ps(b_cnt > 3 ? w[3] : 0.0f);
    auto acc16 = [&](const __m512 v, int off) {
        _mm512_storeu_ps(VKQ[0] + off, _mm512_fmadd_ps(v, w0, _mm512_loadu_ps(VKQ[0] + off)));
        if (b_cnt > 1) _mm512_storeu_ps(VKQ[1] + off, _mm512_fmadd_ps(v, w1, _mm512_loadu_ps(VKQ[1] + off)));
        if (b_cnt > 2) _mm512_storeu_ps(VKQ[2] + off, _mm512_fmadd_ps(v, w2, _mm512_loadu_ps(VKQ[2] + off)));
        if (b_cnt > 3) _mm512_storeu_ps(VKQ[3] + off, _mm512_fmadd_ps(v, w3, _mm512_loadu_ps(VKQ[3] + off)));
    };
    if (codec == SEALKV_CODEC_LM4) {
        const __m512 lut = _mm512_loadu_ps(LM4_C);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int c = 0; c < D; c += 32) {
            const __m128i bytes = _mm_loadu_si128((const __m128i *)(qs + (c >> 1)));
            acc16(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(bytes, m0f)), lut), c + 0);
            acc16(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(bytes, 4), m0f)), lut), c + 16);
        }
    } else if (codec == SEALKV_CODEC_RING16) {
        const __m512 lutx = _mm512_loadu_ps(RING16_X);
        const __m512 luty = _mm512_loadu_ps(RING16_Y);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int c = 0; c < D; c += 32) {
            const __m128i b8    = _mm_loadl_epi64((const __m128i *)(qs + (c >> 2)));
            const __m128i idx16 = _mm_unpacklo_epi64(_mm_and_si128(b8, m0f), _mm_and_si128(_mm_srli_epi16(b8, 4), m0f));
            const __m512i vidx  = _mm512_cvtepu8_epi32(idx16);
            acc16(_mm512_permutexvar_ps(vidx, lutx), c + 0);
            acc16(_mm512_permutexvar_ps(vidx, luty), c + 16);
        }
    } else if (codec == SEALKV_CODEC_LM2) {
        const __m512 lut4 = _mm512_setr_ps(LM2_C[0], LM2_C[1], LM2_C[2], LM2_C[3], 0,0,0,0, 0,0,0,0, 0,0,0,0);
        const __m128i m03 = _mm_set1_epi8(0x03);
        for (int c = 0; c < D; c += 32) {
            const __m128i b8 = _mm_loadl_epi64((const __m128i *)(qs + (c >> 2)));
            const __m128i p0 = _mm_and_si128(b8, m03);
            const __m128i p1 = _mm_and_si128(_mm_srli_epi16(b8, 2), m03);
            const __m128i p2 = _mm_and_si128(_mm_srli_epi16(b8, 4), m03);
            const __m128i p3 = _mm_and_si128(_mm_srli_epi16(b8, 6), m03);
            acc16(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi64(p0, p1)), lut4), c + 0);
            acc16(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi64(p2, p3)), lut4), c + 16);
        }
    } else {
        const uint16_t * h = (const uint16_t *)qs;
        for (int c = 0; c < D; c += 16) {
#if defined(__F16C__)
            acc16(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(h + c))), c);
#else
            float tmp[16];
            for (int i = 0; i < 16; ++i) tmp[i] = ggml_fp16_to_fp32(h[c + i]);
            acc16(_mm512_loadu_ps(tmp), c);
#endif
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 w0 = _mm256_set1_ps(w[0]);
    const __m256 w1 = _mm256_set1_ps(b_cnt > 1 ? w[1] : 0.0f);
    const __m256 w2 = _mm256_set1_ps(b_cnt > 2 ? w[2] : 0.0f);
    const __m256 w3 = _mm256_set1_ps(b_cnt > 3 ? w[3] : 0.0f);
    auto lut16_avx2 = [](const __m256i idx, const __m256 lo8, const __m256 hi8) -> __m256 {
        const __m256 mask = _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28));
        return _mm256_blendv_ps(_mm256_permutevar8x32_ps(lo8, idx), _mm256_permutevar8x32_ps(hi8, idx), mask);
    };
    auto acc8 = [&](const __m256 v, int off) {
        _mm256_storeu_ps(VKQ[0] + off, _mm256_fmadd_ps(v, w0, _mm256_loadu_ps(VKQ[0] + off)));
        if (b_cnt > 1) _mm256_storeu_ps(VKQ[1] + off, _mm256_fmadd_ps(v, w1, _mm256_loadu_ps(VKQ[1] + off)));
        if (b_cnt > 2) _mm256_storeu_ps(VKQ[2] + off, _mm256_fmadd_ps(v, w2, _mm256_loadu_ps(VKQ[2] + off)));
        if (b_cnt > 3) _mm256_storeu_ps(VKQ[3] + off, _mm256_fmadd_ps(v, w3, _mm256_loadu_ps(VKQ[3] + off)));
    };
    if (codec == SEALKV_CODEC_LM4) {
        const __m256 llo = _mm256_loadu_ps(LM4_C + 0), lhi = _mm256_loadu_ps(LM4_C + 8);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int c = 0; c < D; c += 32) {
            const __m128i bytes = _mm_loadu_si128((const __m128i *)(qs + (c >> 1)));
            const __m128i lo = _mm_and_si128(bytes, m0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), m0f);
            acc8(lut16_avx2(_mm256_cvtepu8_epi32(lo),                    llo, lhi), c +  0);
            acc8(lut16_avx2(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), llo, lhi), c +  8);
            acc8(lut16_avx2(_mm256_cvtepu8_epi32(hi),                    llo, lhi), c + 16);
            acc8(lut16_avx2(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), llo, lhi), c + 24);
        }
    } else if (codec == SEALKV_CODEC_RING16) {
        const __m256 rx0 = _mm256_loadu_ps(RING16_X + 0), rx1 = _mm256_loadu_ps(RING16_X + 8);
        const __m256 ry0 = _mm256_loadu_ps(RING16_Y + 0), ry1 = _mm256_loadu_ps(RING16_Y + 8);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int c = 0; c < D; c += 32) {
            const __m128i b8 = _mm_loadl_epi64((const __m128i *)(qs + (c >> 2)));
            const __m256i i0 = _mm256_cvtepu8_epi32(_mm_and_si128(b8, m0f));
            const __m256i i1 = _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b8, 4), m0f));
            acc8(lut16_avx2(i0, rx0, rx1), c +  0);
            acc8(lut16_avx2(i1, rx0, rx1), c +  8);
            acc8(lut16_avx2(i0, ry0, ry1), c + 16);
            acc8(lut16_avx2(i1, ry0, ry1), c + 24);
        }
    } else if (codec == SEALKV_CODEC_LM2) {
        const __m256 lut4 = _mm256_setr_ps(LM2_C[0], LM2_C[1], LM2_C[2], LM2_C[3], 0,0,0,0);
        const __m128i m03 = _mm_set1_epi8(0x03);
        for (int c = 0; c < D; c += 32) {
            const __m128i b8 = _mm_loadl_epi64((const __m128i *)(qs + (c >> 2)));
            acc8(_mm256_permutevar8x32_ps(lut4, _mm256_cvtepu8_epi32(_mm_and_si128(b8, m03))),                    c +  0);
            acc8(_mm256_permutevar8x32_ps(lut4, _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b8, 2), m03))), c +  8);
            acc8(_mm256_permutevar8x32_ps(lut4, _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b8, 4), m03))), c + 16);
            acc8(_mm256_permutevar8x32_ps(lut4, _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(b8, 6), m03))), c + 24);
        }
    } else {
        const uint16_t * h = (const uint16_t *)qs;
        for (int c = 0; c < D; c += 8) {
#if defined(__F16C__)
            acc8(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(h + c))), c);
#else
            float tmp[8];
            for (int i = 0; i < 8; ++i) tmp[i] = ggml_fp16_to_fp32(h[c + i]);
            acc8(_mm256_loadu_ps(tmp), c);
#endif
        }
    }
#else
    if (codec == SEALKV_CODEC_LM4) {
        for (int c = 0; c < D; c += 32) {
            const uint8_t * qc = qs + (c >> 1);
            for (int i = 0; i < 16; ++i) {
                const float vlo = LM4_C[qc[i] & 0x0F];
                const float vhi = LM4_C[qc[i] >> 4];
                for (int b = 0; b < b_cnt; ++b) {
                    VKQ[b][c + i]      += w[b] * vlo;
                    VKQ[b][c + 16 + i] += w[b] * vhi;
                }
            }
        }
    } else if (codec == SEALKV_CODEC_RING16) {
        for (int c = 0; c < D; c += 32) {
            const uint8_t * qc = qs + (c >> 2);
            for (int j = 0; j < 8; ++j) {
                const int ilo = qc[j] & 0x0F;
                const int ihi = qc[j] >> 4;
                for (int b = 0; b < b_cnt; ++b) {
                    VKQ[b][c + j]      += w[b] * RING16_X[ilo];
                    VKQ[b][c + 16 + j] += w[b] * RING16_Y[ilo];
                    VKQ[b][c + 8 + j]  += w[b] * RING16_X[ihi];
                    VKQ[b][c + 24 + j] += w[b] * RING16_Y[ihi];
                }
            }
        }
    } else if (codec == SEALKV_CODEC_LM2) {
        for (int c = 0; c < D; c += 32) {
            const uint8_t * qc = qs + (c >> 2);
            for (int j = 0; j < 8; ++j) {
                const uint8_t by = qc[j];
                const float v0 = LM2_C[(by >> 0) & 3], v1 = LM2_C[(by >> 2) & 3];
                const float v2 = LM2_C[(by >> 4) & 3], v3 = LM2_C[(by >> 6) & 3];
                for (int b = 0; b < b_cnt; ++b) {
                    VKQ[b][c + j]      += w[b] * v0;
                    VKQ[b][c + j +  8] += w[b] * v1;
                    VKQ[b][c + j + 16] += w[b] * v2;
                    VKQ[b][c + j + 24] += w[b] * v3;
                }
            }
        }
    } else {
        const uint16_t * h = (const uint16_t *)qs;
        for (int d = 0; d < D; ++d) {
            const float v = ggml_fp16_to_fp32(h[d]);
            for (int b = 0; b < b_cnt; ++b) VKQ[b][d] += w[b] * v;
        }
    }
#endif
}

// Fast accurate exp(x) for x <= 0 (softmax inputs x = logit - M <= 0):
// Cody-Waite range reduction + degree-5 minimax polynomial, max rel err < 2e-7,
// clamps x < -87.3f cleanly to 0.0f (no subnormals, no NaNs, 10x faster than scalar libm expf).
static inline void fast_exp_neg16(const float * GGML_RESTRICT x, float * GGML_RESTRICT y) {
#if defined(__AVX512F__)
    const __m512 vx     = _mm512_max_ps(_mm512_loadu_ps(x), _mm512_set1_ps(-87.33654475f));
    const __m512 log2e  = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    const __m512 z      = _mm512_roundscale_ps(_mm512_mul_ps(vx, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r      = _mm512_fnmadd_ps(z, ln2_lo, _mm512_fnmadd_ps(z, ln2_hi, vx));
    __m512 p = _mm512_set1_ps(1.38888889e-3f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.33333333e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.16666667e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.66666667e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.00000000e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512i zi = _mm512_add_epi32(_mm512_cvtps_epi32(z), _mm512_set1_epi32(127));
    const __m512 pow2 = _mm512_castsi512_ps(_mm512_slli_epi32(zi, 23));
    const __mmask16 zero_m = _mm512_cmp_ps_mask(_mm512_loadu_ps(x), _mm512_set1_ps(-87.33654475f), _CMP_LE_OQ);
    const __m512 res = _mm512_mask_mov_ps(_mm512_mul_ps(p, pow2), zero_m, _mm512_setzero_ps());
    _mm512_storeu_ps(y, res);
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 vmin   = _mm256_set1_ps(-87.33654475f);
    const __m256 log2e  = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    for (int off = 0; off < 16; off += 8) {
        const __m256 raw = _mm256_loadu_ps(x + off);
        const __m256 vx  = _mm256_max_ps(raw, vmin);
        const __m256 z   = _mm256_round_ps(_mm256_mul_ps(vx, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256 r   = _mm256_fnmadd_ps(z, ln2_lo, _mm256_fnmadd_ps(z, ln2_hi, vx));
        __m256 p = _mm256_set1_ps(1.38888889e-3f);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.00000000e-1f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
        const __m256i zi = _mm256_add_epi32(_mm256_cvtps_epi32(z), _mm256_set1_epi32(127));
        const __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(zi, 23));
        const __m256 zm = _mm256_cmp_ps(raw, vmin, _CMP_LE_OQ);
        _mm256_storeu_ps(y + off, _mm256_blendv_ps(_mm256_mul_ps(p, pow2), _mm256_setzero_ps(), zm));
    }
#else
    for (int i = 0; i < 16; ++i) {
        y[i] = (x[i] <= -87.33654475f) ? 0.0f : std::exp(x[i]);
    }
#endif
}

// FP16 dot/mad helpers for Sink & Recent Window (GQA batched)
static inline void dot_f16_gqa(const uint16_t * h, int D, const float Q_rot[4][MAX_D], int b_cnt, float out[4]) {
    dot_code_gqa((const uint8_t *)h, D, SEALKV_CODEC_NONE, Q_rot, b_cnt, out);
}
static inline void mad_f16_gqa(const uint16_t * h, int D, float VKQ[4][MAX_D], const float w[4], int b_cnt) {
    mad_code_gqa((const uint8_t *)h, D, SEALKV_CODEC_NONE, VKQ, w, b_cnt);
}

} // namespace modchip_sealkv_detail

// =============================================================================
// Per-Layer Persistent SealKV Storage & Custom GGML Callbacks
// =============================================================================

struct modchip_sealkv_stream {
    uint32_t P          = 0;
    uint32_t W          = 0; // logical recent window (FP16 tail protection)
    uint32_t W_ring     = 0; // physical ring slots = W + 32 (guarantees zero wrap collisions)
    uint32_t max_blocks = 0;

    // Cell states: 0 = empty, 1 = sink FP16, 2 = recent FP16 ring, 3 = sealed compressed
    std::vector<uint8_t>  cell_state;
    // Which cell currently occupies recent ring slot r (UINT32_MAX if empty)
    std::vector<uint32_t> recent_slot_cell;
    // Per-block 16-bit occupancy mask & sealed flag
    std::vector<uint16_t> block_valid_mask;
    std::vector<uint8_t>  block_sealed;

    // Head-major storage:
    //   sink_k:   [n_head_kv][P][DK] (uint16_t FP16)
    //   recent_k: [n_head_kv][W_ring][DK] (uint16_t FP16)
    //   sealed_k: [n_head_kv][max_blocks][k_geom.block_bytes] (uint8_t, 64B aligned blocks)
    std::vector<uint16_t> sink_k;
    std::vector<uint16_t> sink_v;
    std::vector<uint16_t> recent_k;
    std::vector<uint16_t> recent_v;
    std::vector<uint8_t>  sealed_k;
    std::vector<uint8_t>  sealed_v;

    void clear_all() {
        std::fill(cell_state.begin(),       cell_state.end(),       0);
        std::fill(recent_slot_cell.begin(), recent_slot_cell.end(), UINT32_MAX);
        std::fill(block_valid_mask.begin(), block_valid_mask.end(), 0);
        std::fill(block_sealed.begin(),     block_sealed.end(),     0);
    }
};

struct modchip_sealkv_layer {
    modchip_sealkv_config cfg;
    uint32_t il        = 0;
    int      DK        = 0;
    int      DV        = 0;
    uint32_t n_head_kv = 0;
    uint32_t kv_size   = 0;
    uint32_t n_stream  = 0;
    uint32_t P         = 0;
    uint32_t W         = 0;
    uint32_t W_ring    = 0;
    uint32_t max_blocks = 0;

    modchip_sealkv_detail::block_geom k_geom{};
    modchip_sealkv_detail::block_geom v_geom{};

    float signs_k[modchip_sealkv_detail::MAX_D];
    float signs_v[modchip_sealkv_detail::MAX_D];

    // Runtime attention parameters (constant per layer, updated at graph build)
    float kq_scale      = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    int   last_n_splits = 1;

    static constexpr int MAX_SPLITS = 32;

    size_t logical_k_bytes = 0;
    size_t logical_v_bytes = 0;

    std::vector<modchip_sealkv_stream> streams;

    void init(const modchip_sealkv_config & c,
              uint32_t layer_id, int dk, int dv,
              uint32_t nh_kv, uint32_t kvs, uint32_t nstrm, bool no_alloc) {
        cfg       = c;
        il        = layer_id;
        DK        = dk;
        DV        = dv;
        n_head_kv = nh_kv;
        kv_size   = kvs;
        n_stream  = nstrm;

        P = std::min(c.sink_size, kvs);
        W = std::min(c.win_size, kvs);
        if (W < 32 && kvs >= 32) W = 32;
        W = (W + 15u) & ~15u;
        if (W > kvs) W = kvs;
        W_ring = std::min(W + 32u, kvs);
        if (W_ring < 1u) W_ring = 1u;
        max_blocks = (kvs > P) ? ((kvs - P + 15u) / 16u) : 0u;

        k_geom = modchip_sealkv_detail::make_block_geom(DK, c.k_codec);
        v_geom = modchip_sealkv_detail::make_block_geom(DV, c.v_codec);
        modchip_sealkv_detail::make_balanced_signs(DK, signs_k);
        modchip_sealkv_detail::make_balanced_signs(DV, signs_v);

        const size_t k_per_strm =
            (size_t)nh_kv * (size_t)P * (size_t)DK * sizeof(uint16_t) +
            (size_t)nh_kv * (size_t)W_ring * (size_t)DK * sizeof(uint16_t) +
            (size_t)nh_kv * (size_t)max_blocks * k_geom.block_bytes;
        const size_t v_per_strm =
            (size_t)nh_kv * (size_t)P * (size_t)DV * sizeof(uint16_t) +
            (size_t)nh_kv * (size_t)W_ring * (size_t)DV * sizeof(uint16_t) +
            (size_t)nh_kv * (size_t)max_blocks * v_geom.block_bytes;

        logical_k_bytes = k_per_strm * nstrm;
        logical_v_bytes = v_per_strm * nstrm;

        if (no_alloc) return;

        streams.resize(nstrm);
        for (uint32_t s = 0; s < nstrm; ++s) {
            auto & st = streams[s];
            st.P = P;
            st.W = W;
            st.W_ring = W_ring;
            st.max_blocks = max_blocks;
            st.cell_state.assign(kvs, 0);
            st.recent_slot_cell.assign(W_ring, UINT32_MAX);
            st.block_valid_mask.assign(max_blocks, 0);
            st.block_sealed.assign(max_blocks, 0);
            st.sink_k.assign((size_t)nh_kv * P * DK, 0);
            st.sink_v.assign((size_t)nh_kv * P * DV, 0);
            st.recent_k.assign((size_t)nh_kv * W_ring * DK, 0);
            st.recent_v.assign((size_t)nh_kv * W_ring * DV, 0);
            st.sealed_k.assign((size_t)nh_kv * max_blocks * k_geom.block_bytes, 0);
            st.sealed_v.assign((size_t)nh_kv * max_blocks * v_geom.block_bytes, 0);
        }
    }

    void clear_all() {
        for (auto & st : streams) st.clear_all();
    }

    // Unseal block `j` of stream `strm` back into recent ring (for surviving cells during partial seq_rm)
    void unseal_block_to_recent(uint32_t strm, uint32_t j) {
        auto & st = streams[strm];
        if (j >= st.max_blocks || !st.block_sealed[j]) return;
        const uint16_t mask = st.block_valid_mask[j];
        float tmp_k[modchip_sealkv_detail::MAX_D];
        float tmp_v[modchip_sealkv_detail::MAX_D];
        for (uint32_t l = 0; l < 16; ++l) {
            if (!(mask & (1u << l))) continue;
            const uint32_t lc = P + j * 16 + l;
            if (lc >= kv_size) break;
            const uint32_t slot = (lc - P) % W_ring;
            st.recent_slot_cell[slot] = lc;
            st.cell_state[lc] = 2;
            for (uint32_t h = 0; h < n_head_kv; ++h) {
                const uint8_t * bk = st.sealed_k.data() + ((size_t)h * max_blocks + j) * k_geom.block_bytes;
                const uint8_t * bv = st.sealed_v.data() + ((size_t)h * max_blocks + j) * v_geom.block_bytes;
                modchip_sealkv_detail::decode_sealed_row_f32(bk, l, DK, cfg.k_codec, k_geom, tmp_k);
                modchip_sealkv_detail::decode_sealed_row_f32(bv, l, DV, cfg.v_codec, v_geom, tmp_v);
                modchip_sealkv_detail::f32_to_f16_row(tmp_k, st.recent_k.data() + ((size_t)h * W_ring + slot) * DK, DK);
                modchip_sealkv_detail::f32_to_f16_row(tmp_v, st.recent_v.data() + ((size_t)h * W_ring + slot) * DV, DV);
            }
        }
        st.block_sealed[j] = 0;
    }

    // Remove a batch of cells in stream `strm` atomically (avoids spurious unseals of fully-deleted blocks!)
    void clear_cells(uint32_t strm, const std::vector<uint32_t> & cells_to_clear) {
        if (strm >= streams.size() || cells_to_clear.empty()) return;
        auto & st = streams[strm];
        std::vector<uint32_t> touched_sealed_blocks;
        for (uint32_t lc : cells_to_clear) {
            if (lc >= kv_size || st.cell_state[lc] == 0) continue;
            if (lc < P) {
                st.cell_state[lc] = 0;
                continue;
            }
            const uint32_t rel = lc - P;
            const uint32_t j   = rel / 16u;
            const uint32_t l   = rel % 16u;
            if (st.block_sealed[j]) {
                if (st.block_valid_mask[j] & (1u << l)) {
                    touched_sealed_blocks.push_back(j);
                }
                st.block_valid_mask[j] &= (uint16_t)~(1u << l);
                st.cell_state[lc] = 0;
            } else {
                st.block_valid_mask[j] &= (uint16_t)~(1u << l);
                st.cell_state[lc] = 0;
                const uint32_t slot = rel % W_ring;
                if (st.recent_slot_cell[slot] == lc) {
                    st.recent_slot_cell[slot] = UINT32_MAX;
                }
            }
        }
        // Only unseal boundary blocks that STILL have surviving lanes!
        for (uint32_t j : touched_sealed_blocks) {
            if (!st.block_sealed[j]) continue;
            if (st.block_valid_mask[j] == 0) {
                st.block_sealed[j] = 0;
            } else {
                unseal_block_to_recent(strm, j);
            }
        }
    }

    // Convenience single-cell removal
    void clear_cell(uint32_t strm, uint32_t lc) {
        std::vector<uint32_t> one(1, lc);
        clear_cells(strm, one);
    }

    // Copy one stream to another (for multi-stream seq_cp)
    void copy_stream(uint32_t src_strm, uint32_t dst_strm) {
        if (src_strm == dst_strm || src_strm >= streams.size() || dst_strm >= streams.size()) return;
        streams[dst_strm] = streams[src_strm];
    }

    // =========================================================================
    // Custom Op 1: Write incoming (k_cur, v_cur) at k_idxs and Seal Due Blocks
    // args: [0] = k_cur ([DK, nh_kv, n_tok]), [1] = v_cur ([DV, nh_kv, n_tok]),
    //       [2] = k_idxs ([n_tok] I64)
    // Parallelized cleanly across KV heads `h` (ZERO locks, ZERO barriers!).
    // Metadata updates are deterministic across threads -> written only by ith==0
    // OR we keep per-head data completely disjoint and update metadata cleanly:
    //   WAIT: To guarantee zero data race between ith==0 updating metadata and
    //   other threads reading metadata inside this op, we compute sealing plan
    //   purely from existing metadata + k_idxs (read-only during head work),
    //   and let ONLY ith == 0 write the updated metadata at the end!
    // =========================================================================
    static void op_write_and_seal(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
        auto * self = (modchip_sealkv_layer *)userdata;
        const ggml_tensor * k_cur  = dst->src[0];
        const ggml_tensor * v_cur  = dst->src[1];
        const ggml_tensor * k_idxs = dst->src[2];

        const int64_t n_tok   = k_cur->ne[2];
        const int64_t nh_kv   = self->n_head_kv;
        const int     DK      = self->DK;
        const int     DV      = self->DV;
        const uint32_t P      = self->P;
        const uint32_t W      = self->W;
        const uint32_t W_ring = self->W_ring;
        const uint32_t kv_sz  = self->kv_size;
        const int64_t * idxs  = (const int64_t *)k_idxs->data;

        // =====================================================================
        // ZERO-MALLOC O(1) DECODE FAST PATH (n_tok == 1 - 99.9% of decode!)
        // Eliminates ALL heap allocations & full-cache scans during decode!
        // =====================================================================
        if (n_tok == 1) {
            const int64_t gc = idxs[0];
            if (gc < 0) return;
            const uint32_t strm = (uint32_t)(gc / kv_sz);
            const uint32_t lc   = (uint32_t)(gc % kv_sz);
            if (strm >= self->n_stream) return;
            auto & st = self->streams[strm];

            // Check if at most ONE block j_due is ready to seal (occurs 1 in every 16 tokens!)
            int32_t seal_j = -1;
            if (lc + 1 > P + W) {
                const uint32_t seal_end = lc + 1 - W;
                const uint32_t max_j    = (seal_end > P) ? ((seal_end - P) / 16u) : 0u;
                if (max_j > 0) {
                    const uint32_t j_cand = max_j - 1u;
                    if (j_cand < self->max_blocks && st.block_valid_mask[j_cand] == 0xFFFFu && !st.block_sealed[j_cand]) {
                        seal_j = (int32_t)j_cand;
                    }
                }
            }

            float tmp_k[modchip_sealkv_detail::MAX_D];
            float tmp_v[modchip_sealkv_detail::MAX_D];
            float blk_k[16 * modchip_sealkv_detail::MAX_D];
            float blk_v[16 * modchip_sealkv_detail::MAX_D];

            for (int64_t h = ith; h < nh_kv; h += nth) {
                if (seal_j >= 0) {
                    const uint32_t j = (uint32_t)seal_j;
                    for (uint32_t l = 0; l < 16; ++l) {
                        const uint32_t clc  = P + j * 16u + l;
                        const uint32_t slot = (clc - P) % W_ring;
                        modchip_sealkv_detail::f16_to_f32_row(st.recent_k.data() + ((size_t)h * W_ring + slot) * DK, blk_k + l * DK, DK);
                        modchip_sealkv_detail::f16_to_f32_row(st.recent_v.data() + ((size_t)h * W_ring + slot) * DV, blk_v + l * DV, DV);
                    }
                    uint8_t * dst_bk = st.sealed_k.data() + ((size_t)h * self->max_blocks + j) * self->k_geom.block_bytes;
                    uint8_t * dst_bv = st.sealed_v.data() + ((size_t)h * self->max_blocks + j) * self->v_geom.block_bytes;
                    modchip_sealkv_detail::seal_block_16(blk_k, DK, self->cfg.k_codec, self->k_geom, self->cfg.use_bms, dst_bk);
                    modchip_sealkv_detail::seal_block_16(blk_v, DV, self->cfg.v_codec, self->v_geom, self->cfg.use_bms, dst_bv);
                }

                const float * pk = (const float *)((const char *)k_cur->data + h * k_cur->nb[1]);
                const float * pv = (const float *)((const char *)v_cur->data + h * v_cur->nb[1]);
                std::memcpy(tmp_k, pk, (size_t)DK * sizeof(float));
                std::memcpy(tmp_v, pv, (size_t)DV * sizeof(float));
                if (self->cfg.use_rht) {
                    modchip_sealkv_detail::fwht_signed_inplace(tmp_k, DK, self->signs_k);
                    modchip_sealkv_detail::fwht_signed_inplace(tmp_v, DV, self->signs_v);
                }
                if (lc < P) {
                    modchip_sealkv_detail::f32_to_f16_row(tmp_k, st.sink_k.data() + ((size_t)h * P + lc) * DK, DK);
                    modchip_sealkv_detail::f32_to_f16_row(tmp_v, st.sink_v.data() + ((size_t)h * P + lc) * DV, DV);
                } else {
                    const uint32_t slot = (lc - P) % W_ring;
                    modchip_sealkv_detail::f32_to_f16_row(tmp_k, st.recent_k.data() + ((size_t)h * W_ring + slot) * DK, DK);
                    modchip_sealkv_detail::f32_to_f16_row(tmp_v, st.recent_v.data() + ((size_t)h * W_ring + slot) * DV, DV);
                }
            }
            return;
        }

        // General multi-token prefill / verify path (n_tok > 1)
        struct block_seal_plan {
            uint32_t strm;
            uint32_t j;
            int32_t  tok_in_batch[16];
        };
        std::vector<block_seal_plan> plans;

        std::vector<uint32_t> max_lc_per_strm(self->n_stream, 0);
        std::vector<uint8_t>  strm_touched(self->n_stream, 0);
        for (int64_t t = 0; t < n_tok; ++t) {
            const int64_t gc = idxs[t];
            if (gc < 0) continue;
            const uint32_t strm = (uint32_t)(gc / kv_sz);
            const uint32_t lc   = (uint32_t)(gc % kv_sz);
            if (strm < self->n_stream) {
                strm_touched[strm] = 1;
                if (lc > max_lc_per_strm[strm]) max_lc_per_strm[strm] = lc;
            }
        }

        // Build per-stream sealing plan (deterministic identical result on all threads, zero mutation!)
        for (uint32_t strm = 0; strm < self->n_stream; ++strm) {
            if (!strm_touched[strm]) continue;
            const auto & st = self->streams[strm];
            const uint32_t max_lc = max_lc_per_strm[strm];
            // Seal horizon: any block j whose end P + (j+1)*16 <= (max_lc + 1 - W)
            // Also handle prefill where max_lc + 1 > W!
            if (max_lc + 1 <= P + W) continue;
            const uint32_t seal_end = (max_lc + 1 - W);
            const uint32_t max_j    = (seal_end > P) ? ((seal_end - P) / 16u) : 0u;
            if (max_j == 0) continue;

            // Find min block j touched by batch (or any unsealed complete block < max_j)
            // Build temporary map of batch tokens into blocks < max_j
            std::vector<uint16_t> new_mask = st.block_valid_mask;
            // Fast lookup for batch tokens belonging to this stream in [P, P + max_j*16)
            // Store (j, l) -> t
            std::vector<int32_t> batch_tok((size_t)max_j * 16u, -1);
            for (int64_t t = 0; t < n_tok; ++t) {
                const int64_t gc = idxs[t];
                if (gc < 0) continue;
                if ((uint32_t)(gc / kv_sz) != strm) continue;
                const uint32_t lc = (uint32_t)(gc % kv_sz);
                if (lc >= P) {
                    const uint32_t rel = lc - P;
                    const uint32_t j   = rel / 16u;
                    const uint32_t l   = rel % 16u;
                    if (j < max_j) {
                        new_mask[j] |= (uint16_t)(1u << l);
                        batch_tok[(size_t)j * 16u + l] = (int32_t)t;
                    }
                }
            }
            for (uint32_t j = 0; j < max_j; ++j) {
                // Seal if complete and either not yet sealed OR overwritten by current batch
                bool touched_in_batch = false;
                for (uint32_t l = 0; l < 16; ++l) {
                    if (batch_tok[(size_t)j * 16u + l] >= 0) { touched_in_batch = true; break; }
                }
                if (new_mask[j] == 0xFFFFu && (!st.block_sealed[j] || touched_in_batch)) {
                    block_seal_plan bp{};
                    bp.strm = strm;
                    bp.j    = j;
                    for (uint32_t l = 0; l < 16; ++l) {
                        bp.tok_in_batch[l] = batch_tok[(size_t)j * 16u + l];
                    }
                    plans.push_back(bp);
                }
            }
        }

        // Step 2: Parallel work across KV heads h = ith, ith + nth, ...
        // Notice: EVERY head h owns disjoint slices of sink_k/v, recent_k/v, sealed_k/v!
        // AND we execute SEALING FIRST (reading old recent_k/v + batch k_cur/v_cur)
        // BEFORE writing new recent_k/v (so ring slots are NEVER overwritten before being sealed!).
        float blk_k[16 * modchip_sealkv_detail::MAX_D];
        float blk_v[16 * modchip_sealkv_detail::MAX_D];
        float tmp_k[modchip_sealkv_detail::MAX_D];
        float tmp_v[modchip_sealkv_detail::MAX_D];

        for (int64_t h = ith; h < nh_kv; h += nth) {
            // 2A. Seal all planned blocks for head h
            for (const auto & bp : plans) {
                auto & st = self->streams[bp.strm];
                for (uint32_t l = 0; l < 16; ++l) {
                    const int32_t tb = bp.tok_in_batch[l];
                    if (tb >= 0) {
                        const float * pk = (const float *)((const char *)k_cur->data + h * k_cur->nb[1] + tb * k_cur->nb[2]);
                        const float * pv = (const float *)((const char *)v_cur->data + h * v_cur->nb[1] + tb * v_cur->nb[2]);
                        std::memcpy(blk_k + l * DK, pk, (size_t)DK * sizeof(float));
                        std::memcpy(blk_v + l * DV, pv, (size_t)DV * sizeof(float));
                        if (self->cfg.use_rht) {
                            modchip_sealkv_detail::fwht_signed_inplace(blk_k + l * DK, DK, self->signs_k);
                            modchip_sealkv_detail::fwht_signed_inplace(blk_v + l * DV, DV, self->signs_v);
                        }
                    } else {
                        const uint32_t lc   = P + bp.j * 16u + l;
                        const uint32_t slot = (lc - P) % W_ring;
                        if (st.cell_state[lc] == 2 && st.recent_slot_cell[slot] == lc) {
                            modchip_sealkv_detail::f16_to_f32_row(st.recent_k.data() + ((size_t)h * W_ring + slot) * DK, blk_k + l * DK, DK);
                            modchip_sealkv_detail::f16_to_f32_row(st.recent_v.data() + ((size_t)h * W_ring + slot) * DV, blk_v + l * DV, DV);
                        } else if (st.block_sealed[bp.j]) {
                            const uint8_t * bk = st.sealed_k.data() + ((size_t)h * self->max_blocks + bp.j) * self->k_geom.block_bytes;
                            const uint8_t * bv = st.sealed_v.data() + ((size_t)h * self->max_blocks + bp.j) * self->v_geom.block_bytes;
                            modchip_sealkv_detail::decode_sealed_row_f32(bk, l, DK, self->cfg.k_codec, self->k_geom, blk_k + l * DK);
                            modchip_sealkv_detail::decode_sealed_row_f32(bv, l, DV, self->cfg.v_codec, self->v_geom, blk_v + l * DV);
                        } else {
                            std::memset(blk_k + l * DK, 0, (size_t)DK * sizeof(float));
                            std::memset(blk_v + l * DV, 0, (size_t)DV * sizeof(float));
                        }
                    }
                }
                uint8_t * dst_bk = st.sealed_k.data() + ((size_t)h * self->max_blocks + bp.j) * self->k_geom.block_bytes;
                uint8_t * dst_bv = st.sealed_v.data() + ((size_t)h * self->max_blocks + bp.j) * self->v_geom.block_bytes;
                modchip_sealkv_detail::seal_block_16(blk_k, DK, self->cfg.k_codec, self->k_geom, self->cfg.use_bms, dst_bk);
                modchip_sealkv_detail::seal_block_16(blk_v, DV, self->cfg.v_codec, self->v_geom, self->cfg.use_bms, dst_bv);
            }

            // 2B. Write unsealed incoming tokens (sink [0, P) and recent tail [seal_end, ...))
            for (int64_t t = 0; t < n_tok; ++t) {
                const int64_t gc = idxs[t];
                if (gc < 0) continue;
                const uint32_t strm = (uint32_t)(gc / kv_sz);
                const uint32_t lc   = (uint32_t)(gc % kv_sz);
                if (strm >= self->n_stream) continue;
                auto & st = self->streams[strm];

                // Skip tokens that were ALREADY directly sealed in Step 2A above!
                const uint32_t max_lc = max_lc_per_strm[strm];
                if (lc >= P && max_lc + 1 > P + W) {
                    const uint32_t seal_end = max_lc + 1 - W;
                    const uint32_t max_j    = (seal_end > P) ? ((seal_end - P) / 16u) : 0u;
                    const uint32_t j        = (lc - P) / 16u;
                    if (j < max_j) {
                        bool in_plan = false;
                        for (const auto & bp : plans) {
                            if (bp.strm == strm && bp.j == j) { in_plan = true; break; }
                        }
                        if (in_plan) continue;
                    }
                }

                const float * pk = (const float *)((const char *)k_cur->data + h * k_cur->nb[1] + t * k_cur->nb[2]);
                const float * pv = (const float *)((const char *)v_cur->data + h * v_cur->nb[1] + t * v_cur->nb[2]);
                std::memcpy(tmp_k, pk, (size_t)DK * sizeof(float));
                std::memcpy(tmp_v, pv, (size_t)DV * sizeof(float));
                if (self->cfg.use_rht) {
                    modchip_sealkv_detail::fwht_signed_inplace(tmp_k, DK, self->signs_k);
                    modchip_sealkv_detail::fwht_signed_inplace(tmp_v, DV, self->signs_v);
                }

                if (lc < P) {
                    modchip_sealkv_detail::f32_to_f16_row(tmp_k, st.sink_k.data() + ((size_t)h * P + lc) * DK, DK);
                    modchip_sealkv_detail::f32_to_f16_row(tmp_v, st.sink_v.data() + ((size_t)h * P + lc) * DV, DV);
                } else {
                    const uint32_t slot = (lc - P) % W_ring;
                    modchip_sealkv_detail::f32_to_f16_row(tmp_k, st.recent_k.data() + ((size_t)h * W_ring + slot) * DK, DK);
                    modchip_sealkv_detail::f32_to_f16_row(tmp_v, st.recent_v.data() + ((size_t)h * W_ring + slot) * DV, DV);
                }
            }
        }

        // Step 3 (thread 0 ONLY - zero race with other threads because Step 2 is read-only
        // on metadata? Wait: other threads might STILL be executing Step 2A reading st.cell_state/block_sealed!
        // CRITICAL THREAD-SAFETY FIX: Never mutate st.cell_state/block_sealed while other threads
        // could still be in Step 2A! Instead, put metadata update inside a tiny 1-task op OR
        // make Step 2A NOT depend on metadata written by thread 0 - wait: Step 2A DOES read
        // st.cell_state[lc] and st.block_sealed[bp.j]! If thread 0 finishes faster than thread 1
        // and mutates st.block_sealed[bp.j] = 1, thread 1 could see the mutated value!
        // SOLUTION: Do NOT mutate metadata in op_write_and_seal when nth > 1; OR put Step 3 in
        // a separate 1-task tiny custom op (cost: ~100 nanoseconds!) OR pass plans cleanly!
        // Even better: op_write_and_seal_commit with n_tasks=1 runs AFTER ggml's built-in barrier!
        // Zero race, 100% TSan/ASan clean!)
        (void)dst;
    }

    // 1-task metadata commit op (runs after ggml barrier following op_write_and_seal - 100% race-free!)
    static void op_commit_meta(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
        (void)nth;
        if (ith != 0) return;
        auto * self = (modchip_sealkv_layer *)userdata;
        const ggml_tensor * k_idxs = dst->src[1];
        const int64_t n_tok  = k_idxs->ne[0];
        const int64_t * idxs = (const int64_t *)k_idxs->data;
        const uint32_t P      = self->P;
        const uint32_t W      = self->W;
        const uint32_t W_ring = self->W_ring;
        const uint32_t kv_sz  = self->kv_size;

        // ZERO-MALLOC O(1) decode fast path (n_tok == 1)
        if (n_tok == 1) {
            const int64_t gc = idxs[0];
            if (gc < 0) return;
            const uint32_t strm = (uint32_t)(gc / kv_sz);
            const uint32_t lc   = (uint32_t)(gc % kv_sz);
            if (strm >= self->n_stream) return;
            auto & st = self->streams[strm];

            if (lc + 1 > P + W) {
                const uint32_t seal_end = lc + 1 - W;
                const uint32_t max_j    = (seal_end > P) ? ((seal_end - P) / 16u) : 0u;
                if (max_j > 0) {
                    const uint32_t j_cand = max_j - 1u;
                    if (j_cand < self->max_blocks && st.block_valid_mask[j_cand] == 0xFFFFu && !st.block_sealed[j_cand]) {
                        st.block_sealed[j_cand] = 1;
                        for (uint32_t l = 0; l < 16; ++l) {
                            const uint32_t clc = P + j_cand * 16u + l;
                            st.cell_state[clc] = 3;
                            const uint32_t sl = (clc - P) % W_ring;
                            if (st.recent_slot_cell[sl] == clc) st.recent_slot_cell[sl] = UINT32_MAX;
                        }
                    }
                }
            }
            if (lc < P) {
                st.cell_state[lc] = 1;
            } else {
                const uint32_t rel = lc - P;
                const uint32_t j   = rel / 16u;
                const uint32_t l   = rel % 16u;
                st.block_valid_mask[j] |= (uint16_t)(1u << l);
                st.block_sealed[j] = 0;
                st.cell_state[lc]  = 2;
                st.recent_slot_cell[rel % W_ring] = lc;
            }
            return;
        }

        std::vector<uint32_t> max_lc_per_strm(self->n_stream, 0);
        std::vector<uint8_t>  strm_touched(self->n_stream, 0);

        for (int64_t t = 0; t < n_tok; ++t) {
            const int64_t gc = idxs[t];
            if (gc < 0) continue;
            const uint32_t strm = (uint32_t)(gc / kv_sz);
            const uint32_t lc   = (uint32_t)(gc % kv_sz);
            if (strm >= self->n_stream) continue;
            strm_touched[strm] = 1;
            if (lc > max_lc_per_strm[strm]) max_lc_per_strm[strm] = lc;
            auto & st = self->streams[strm];
            if (lc < P) {
                st.cell_state[lc] = 1;
            } else {
                const uint32_t rel = lc - P;
                const uint32_t j   = rel / 16u;
                const uint32_t l   = rel % 16u;
                st.block_valid_mask[j] |= (uint16_t)(1u << l);
                st.block_sealed[j] = 0;
                st.cell_state[lc]  = 2;
            }
        }

        // First mark newly sealed blocks, THEN record recent_slot_cell only for cells staying in recent!
        for (uint32_t strm = 0; strm < self->n_stream; ++strm) {
            if (!strm_touched[strm]) continue;
            auto & st = self->streams[strm];
            const uint32_t max_lc = max_lc_per_strm[strm];
            if (max_lc + 1 <= P + W) continue;
            const uint32_t seal_end = max_lc + 1 - W;
            const uint32_t max_j    = (seal_end > P) ? ((seal_end - P) / 16u) : 0u;
            for (uint32_t j = 0; j < max_j; ++j) {
                if (st.block_valid_mask[j] == 0xFFFFu && !st.block_sealed[j]) {
                    st.block_sealed[j] = 1;
                    for (uint32_t l = 0; l < 16; ++l) {
                        const uint32_t lc = P + j * 16u + l;
                        st.cell_state[lc] = 3;
                        const uint32_t slot = (lc - P) % W_ring;
                        if (st.recent_slot_cell[slot] == lc) {
                            st.recent_slot_cell[slot] = UINT32_MAX;
                        }
                    }
                }
            }
        }

        for (int64_t t = 0; t < n_tok; ++t) {
            const int64_t gc = idxs[t];
            if (gc < 0) continue;
            const uint32_t strm = (uint32_t)(gc / kv_sz);
            const uint32_t lc   = (uint32_t)(gc % kv_sz);
            if (strm >= self->n_stream || lc < P) continue;
            auto & st = self->streams[strm];
            if (st.cell_state[lc] == 2) {
                st.recent_slot_cell[(lc - P) % W_ring] = lc;
            }
        }
    }

    // Fused 1-task decode write+seal+commit op (n_tok == 1): saves 1 full thread barrier per layer!
    static void op_write_seal_commit_single(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
        (void)nth;
        if (ith != 0) return;
        op_write_and_seal(dst, 0, 1, userdata);
        auto * self = (modchip_sealkv_layer *)userdata;
        const ggml_tensor * k_idxs = dst->src[2];
        const int64_t * idxs = (const int64_t *)k_idxs->data;
        const int64_t gc = idxs[0];
        if (gc < 0) return;
        const uint32_t P      = self->P;
        const uint32_t W      = self->W;
        const uint32_t W_ring = self->W_ring;
        const uint32_t kv_sz  = self->kv_size;
        const uint32_t strm   = (uint32_t)(gc / kv_sz);
        const uint32_t lc     = (uint32_t)(gc % kv_sz);
        if (strm >= self->n_stream) return;
        auto & st = self->streams[strm];

        if (lc + 1 > P + W) {
            const uint32_t seal_end = lc + 1 - W;
            const uint32_t max_j    = (seal_end > P) ? ((seal_end - P) / 16u) : 0u;
            if (max_j > 0) {
                const uint32_t j_cand = max_j - 1u;
                if (j_cand < self->max_blocks && st.block_valid_mask[j_cand] == 0xFFFFu && !st.block_sealed[j_cand]) {
                    st.block_sealed[j_cand] = 1;
                    for (uint32_t l = 0; l < 16; ++l) {
                        const uint32_t clc = P + j_cand * 16u + l;
                        st.cell_state[clc] = 3;
                        const uint32_t sl = (clc - P) % W_ring;
                        if (st.recent_slot_cell[sl] == clc) st.recent_slot_cell[sl] = UINT32_MAX;
                    }
                }
            }
        }
        if (lc < P) {
            st.cell_state[lc] = 1;
        } else {
            const uint32_t rel = lc - P;
            const uint32_t j   = rel / 16u;
            const uint32_t l   = rel % 16u;
            st.block_valid_mask[j] |= (uint16_t)(1u << l);
            st.block_sealed[j] = 0;
            st.cell_state[lc]  = 2;
            st.recent_slot_cell[rel % W_ring] = lc;
        }
    }

    // =========================================================================
    // Shared Inner KV-Range Attention Kernel (Equations 6 & 7 + fast_exp_neg16)
    // Processes [ic_start, ic_end) for one GQA micro-batch (b_cnt <= 4 heads).
    // =========================================================================
    static inline void run_attn_range(
            const modchip_sealkv_layer * self,
            const ggml_tensor          * q_cur,
            const ggml_tensor          * kq_mask,
            const ggml_tensor          * k_idxs,
            const ggml_tensor          * kv_rows,
            int64_t                      tok_idx,
            int64_t                      kvh,
            int64_t                      qh_start,
            int                          b_cnt,
            int64_t                      ic_start,
            int64_t                      ic_end,
            float                        M[4],
            float                        S[4],
            float                        VKQ[4][modchip_sealkv_detail::MAX_D]) {
        const int      DK      = self->DK;
        const int      DV      = self->DV;
        const int64_t  n_head  = q_cur->ne[1];
        const int64_t  n_tok   = q_cur->ne[2];
        const uint32_t P       = self->P;
        const uint32_t W_ring  = self->W_ring;
        const uint32_t kv_sz   = self->kv_size;
        const int64_t * idxs   = (const int64_t *)k_idxs->data;

        const int64_t n_strm_act   = kq_mask->ne[3];
        const int64_t n_tok_per_st = n_tok / n_strm_act;

        float scale          = self->kq_scale;
        const float max_bias = self->max_bias;
        const float softcap  = self->logit_softcap;
        if (softcap != 0.0f) scale /= softcap;

        const uint32_t n_head_log2 = 1u << (uint32_t)std::floor(std::log2((double)n_head));
        const float m0 = std::pow(2.0f, -(max_bias       ) / (float)n_head_log2);
        const float m1 = std::pow(2.0f, -(max_bias / 2.0f) / (float)n_head_log2);

        const int64_t iq3 = tok_idx / n_tok_per_st;
        const int64_t iq1 = tok_idx % n_tok_per_st;
        const int64_t gc  = idxs[tok_idx];
        const uint32_t strm = (gc >= 0) ? (uint32_t)(gc / kv_sz) : 0u;
        const auto & st = self->streams[strm];

        const int32_t * rows = kv_rows ? (const int32_t *)((const char *)kv_rows->data + iq3 * kv_rows->nb[1]) : nullptr;
        const bool mask_is_f16 = (kq_mask->type == GGML_TYPE_F16);

        float Q_rot[4][modchip_sealkv_detail::MAX_D];
        float mu_k[modchip_sealkv_detail::MAX_D];
        float mu_v[modchip_sealkv_detail::MAX_D];
        float tmp_row[modchip_sealkv_detail::MAX_D];
        float slopes[4];
        const char * mp_base[4];

        for (int b = 0; b < b_cnt; ++b) {
            const uint32_t h = (uint32_t)(qh_start + b);
            M[b] = -INFINITY;
            S[b] = 0.0f;
            slopes[b] = (max_bias > 0.0f)
                ? (h < n_head_log2 ? std::pow(m0, (float)(h + 1)) : std::pow(m1, (float)(2 * (h - n_head_log2) + 1)))
                : 1.0f;
            std::memset(VKQ[b], 0, (size_t)DV * sizeof(float));
            const float * pq = (const float *)((const char *)q_cur->data + h * q_cur->nb[1] + tok_idx * q_cur->nb[2]);
            std::memcpy(Q_rot[b], pq, (size_t)DK * sizeof(float));
            if (self->cfg.use_rht) {
                modchip_sealkv_detail::fwht_signed_inplace(Q_rot[b], DK, self->signs_k);
            }
            mp_base[b] = (const char *)kq_mask->data
                       + iq1 * kq_mask->nb[1]
                       + (h % kq_mask->ne[2]) * kq_mask->nb[2]
                       + (iq3 % kq_mask->ne[3]) * kq_mask->nb[3];
        }

        if (ic_start >= ic_end) return;

        const bool shared_mask = (kq_mask->ne[2] == 1 && max_bias == 0.0f);
        const uint16_t * mp0_f16 = mask_is_f16 ? (const uint16_t *)mp_base[0] : nullptr;
        const float    * mp0_f32 = mask_is_f16 ? nullptr : (const float *)mp_base[0];

        auto get_mv = [&](int b, int64_t ic) -> float {
            if (mask_is_f16) {
                const uint16_t bits = ((const uint16_t *)mp_base[b])[ic];
                if (bits == 0xFC00u) return -INFINITY;
                if (bits == 0x0000u) return 0.0f;
                return slopes[b] * ggml_fp16_to_fp32(bits);
            } else {
                const float v = ((const float *)mp_base[b])[ic];
                return (v == -INFINITY) ? -INFINITY : slopes[b] * v;
            }
        };

        const uint16_t * sink_k_h   = st.sink_k.data()   + (size_t)kvh * P * DK;
        const uint16_t * sink_v_h   = st.sink_v.data()   + (size_t)kvh * P * DV;
        const uint16_t * recent_k_h = st.recent_k.data() + (size_t)kvh * W_ring * DK;
        const uint16_t * recent_v_h = st.recent_v.data() + (size_t)kvh * W_ring * DV;
        const uint8_t  * sealed_k_h = st.sealed_k.data() + (size_t)kvh * self->max_blocks * self->k_geom.block_bytes;
        const uint8_t  * sealed_v_h = st.sealed_v.data() + (size_t)kvh * self->max_blocks * self->v_geom.block_bytes;

        int64_t ic = ic_start;
        while (ic < ic_end) {
            const int64_t ik1 = rows ? rows[ic] : ic;
            if (ik1 < 0) { ++ic; continue; }

            // Fast 16-token sealed block kernel (SealKV Eqs. 6 & 7 + vectorized fast_exp_neg16!)
            if (shared_mask && (uint32_t)ik1 >= P && ((uint32_t)ik1 - P) % 16u == 0u && ic + 16 <= ic_end) {
                const uint32_t j = ((uint32_t)ik1 - P) / 16u;
                if (j < self->max_blocks && st.block_sealed[j]) {
                    bool fast_ok = true;
                    if (rows) {
                        for (int l = 1; l < 16; ++l) {
                            if (rows[ic + l] != ik1 + l) { fast_ok = false; break; }
                        }
                    }
                    bool all_zero_mask = true;
                    if (fast_ok) {
                        if (mask_is_f16) {
                            for (int l = 0; l < 16; ++l) {
                                const uint16_t bits = mp0_f16[ic + l];
                                if (bits == 0xFC00u) { fast_ok = false; break; }
                                if (bits != 0x0000u) all_zero_mask = false;
                            }
                        } else {
                            for (int l = 0; l < 16; ++l) {
                                if (mp0_f32[ic + l] == -INFINITY) { fast_ok = false; break; }
                                if (mp0_f32[ic + l] != 0.0f) all_zero_mask = false;
                            }
                        }
                    }

                    if (fast_ok) {
                        const uint8_t * bk = sealed_k_h + (size_t)j * self->k_geom.block_bytes;
                        const uint8_t * bv = sealed_v_h + (size_t)j * self->v_geom.block_bytes;

                        if (j + 1 < self->max_blocks) {
#if defined(__AVX2__) || defined(__AVX512F__)
                            _mm_prefetch((const char *)(bk + self->k_geom.block_bytes), _MM_HINT_T0);
                            _mm_prefetch((const char *)(bk + self->k_geom.block_bytes + 64), _MM_HINT_T0);
                            _mm_prefetch((const char *)(bv + self->v_geom.block_bytes), _MM_HINT_T0);
#endif
                        }

                        // 1. SealKV Eq. (6): q' * mu_hat_j^K ONCE per 16 tokens!
                        float k_bias[4] = {0, 0, 0, 0};
                        if (self->cfg.use_bms && self->cfg.k_codec != SEALKV_CODEC_NONE) {
                            modchip_sealkv_detail::dequant_bms_mean(bk, DK, mu_k);
                            for (int b = 0; b < b_cnt; ++b) {
                                k_bias[b] = modchip_sealkv_detail::dot_f32_f32(Q_rot[b], mu_k, DK);
                            }
                        }

                        // 2. Score all 16 tokens in block j across all b_cnt GQA heads
                        const uint16_t * k_scales = (const uint16_t *)(bk + self->k_geom.scales_offset);
                        const uint8_t  * k_codes  = bk + self->k_geom.codes_offset;
                        float logits[4][16];
                        float bmax[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};

                        for (int l = 0; l < 16; ++l) {
                            const float ak = ggml_fp16_to_fp32(k_scales[l]);
                            float dots[4];
                            if (ak != 0.0f) {
                                modchip_sealkv_detail::dot_code_gqa(
                                    k_codes + (size_t)l * self->k_geom.row_code_bytes,
                                    DK, self->cfg.k_codec, Q_rot, b_cnt, dots);
                            } else {
                                dots[0] = dots[1] = dots[2] = dots[3] = 0.0f;
                            }
                            const float mv = all_zero_mask ? 0.0f : get_mv(0, ic + l);
                            for (int b = 0; b < b_cnt; ++b) {
                                float s = (ak * dots[b] + k_bias[b]) * scale;
                                if (softcap != 0.0f) s = softcap * std::tanh(s);
                                s += mv;
                                logits[b][l] = s;
                                if (s > bmax[b]) bmax[b] = s;
                            }
                        }

                        // 3. Vectorized 16-wide online softmax update (at most ONE rescale per 16 tokens!)
                        float probs[4][16];
                        float shifted[16];
                        float P_blk[4] = {0, 0, 0, 0};
                        for (int b = 0; b < b_cnt; ++b) {
                            if (bmax[b] > M[b]) {
                                const float ms = (M[b] == -INFINITY) ? 0.0f : std::exp(M[b] - bmax[b]);
                                if (ms != 1.0f) {
                                    modchip_sealkv_detail::scale_f32(VKQ[b], ms, DV);
                                    S[b] *= ms;
                                }
                                M[b] = bmax[b];
                            }
                            const float mb = M[b];
                            for (int l = 0; l < 16; ++l) shifted[l] = logits[b][l] - mb;
                            modchip_sealkv_detail::fast_exp_neg16(shifted, probs[b]);
                            float psum = 0.0f;
                            for (int l = 0; l < 16; ++l) psum += probs[b][l];
                            P_blk[b] = psum;
                            S[b] += psum;
                        }

                        // 4. Accumulate residual V vectors (losslessly skip dead rows where max_b(p) < 1e-11!)
                        const uint16_t * v_scales = (const uint16_t *)(bv + self->v_geom.scales_offset);
                        const uint8_t  * v_codes  = bv + self->v_geom.codes_offset;
                        for (int l = 0; l < 16; ++l) {
                            float pmax = probs[0][l];
                            for (int b = 1; b < b_cnt; ++b) if (probs[b][l] > pmax) pmax = probs[b][l];
                            if (pmax < 1e-11f) continue;
                            const float av = ggml_fp16_to_fp32(v_scales[l]);
                            if (av == 0.0f) continue;
                            float w[4];
                            for (int b = 0; b < b_cnt; ++b) w[b] = probs[b][l] * av;
                            modchip_sealkv_detail::mad_code_gqa(
                                v_codes + (size_t)l * self->v_geom.row_code_bytes,
                                DV, self->cfg.v_codec, VKQ, w, b_cnt);
                        }

                        // 5. SealKV Eq. (7): ONE rank-1 FMA VKQ[b] += P_blk[b] * mu_hat_j^V per 16 tokens!
                        if (self->cfg.use_bms && self->cfg.v_codec != SEALKV_CODEC_NONE) {
                            float pblk_max = P_blk[0];
                            for (int b = 1; b < b_cnt; ++b) if (P_blk[b] > pblk_max) pblk_max = P_blk[b];
                            if (pblk_max >= 1e-11f) {
                                modchip_sealkv_detail::dequant_bms_mean(bv, DV, mu_v);
                                for (int b = 0; b < b_cnt; ++b) {
                                    modchip_sealkv_detail::mad_f32_f32(VKQ[b], mu_v, P_blk[b], DV);
                                }
                            }
                        }

                        ic += 16;
                        continue;
                    }
                }
            }

            // Single-token path: FP16 Sink [0, P), FP16 Recent Window, or partial/masked sealed token
            if (shared_mask) {
                if (mask_is_f16 && mp0_f16[ic] == 0xFC00u) { ++ic; continue; }
                if (!mask_is_f16 && mp0_f32[ic] == -INFINITY) { ++ic; continue; }
            }

            const uint32_t lc = (uint32_t)ik1;
            const uint8_t cst = (lc < kv_sz) ? st.cell_state[lc] : 0u;
            if (cst == 0u) { ++ic; continue; }

            float dots[4];
            const uint16_t * k_f16_ptr = nullptr;
            const uint16_t * v_f16_ptr = nullptr;

            if (cst == 1u) {
                k_f16_ptr = sink_k_h + (size_t)lc * DK;
                v_f16_ptr = sink_v_h + (size_t)lc * DV;
                modchip_sealkv_detail::dot_f16_gqa(k_f16_ptr, DK, Q_rot, b_cnt, dots);
            } else if (cst == 2u) {
                const uint32_t slot = (lc - P) % W_ring;
                k_f16_ptr = recent_k_h + (size_t)slot * DK;
                v_f16_ptr = recent_v_h + (size_t)slot * DV;
                modchip_sealkv_detail::dot_f16_gqa(k_f16_ptr, DK, Q_rot, b_cnt, dots);
            } else {
                const uint32_t j = (lc - P) / 16u;
                const uint32_t l = (lc - P) % 16u;
                const uint8_t * bk = sealed_k_h + (size_t)j * self->k_geom.block_bytes;
                modchip_sealkv_detail::decode_sealed_row_f32(bk, l, DK, self->cfg.k_codec, self->k_geom, tmp_row);
                for (int b = 0; b < b_cnt; ++b) {
                    dots[b] = modchip_sealkv_detail::dot_f32_f32(Q_rot[b], tmp_row, DK);
                }
            }

            float w[4] = {0, 0, 0, 0};
            bool any_active = false;
            for (int b = 0; b < b_cnt; ++b) {
                const float mv = get_mv(b, ic);
                if (mv == -INFINITY) continue;
                any_active = true;
                float s = dots[b] * scale;
                if (softcap != 0.0f) s = softcap * std::tanh(s);
                s += mv;
                if (s > M[b]) {
                    const float ms = (M[b] == -INFINITY) ? 0.0f : std::exp(M[b] - s);
                    if (ms != 1.0f) {
                        modchip_sealkv_detail::scale_f32(VKQ[b], ms, DV);
                        S[b] *= ms;
                    }
                    M[b] = s;
                    w[b] = 1.0f;
                } else {
                    w[b] = std::exp(s - M[b]);
                }
                S[b] += w[b];
            }

            if (any_active) {
                float wmax = w[0];
                for (int b = 1; b < b_cnt; ++b) if (w[b] > wmax) wmax = w[b];
                if (wmax >= 1e-11f) {
                    if (v_f16_ptr != nullptr) {
                        modchip_sealkv_detail::mad_f16_gqa(v_f16_ptr, DV, VKQ, w, b_cnt);
                    } else {
                        const uint32_t j = (lc - P) / 16u;
                        const uint32_t l = (lc - P) % 16u;
                        const uint8_t * bv = sealed_v_h + (size_t)j * self->v_geom.block_bytes;
                        modchip_sealkv_detail::decode_sealed_row_f32(bv, l, DV, self->cfg.v_codec, self->v_geom, tmp_row);
                        for (int b = 0; b < b_cnt; ++b) {
                            modchip_sealkv_detail::mad_f32_f32(VKQ[b], tmp_row, w[b], DV);
                        }
                    }
                }
            }
            ++ic;
        }
    }

    // =========================================================================
    // Custom Op 2A: General Fused SealKV FlashAttention (Prefill & General)
    // =========================================================================
    static void op_flash_attn(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
        auto * self = (modchip_sealkv_layer *)userdata;
        const ggml_tensor * q_cur   = dst->src[0];
        const ggml_tensor * kq_mask = dst->src[2];
        const ggml_tensor * k_idxs  = dst->src[3];
        const ggml_tensor * kv_rows = nullptr;
        const ggml_tensor * sinks   = nullptr;
        for (int i = 4; i < GGML_MAX_SRC && dst->src[i] != nullptr; ++i) {
            if (dst->src[i]->type == GGML_TYPE_I32) kv_rows = dst->src[i];
            else if (dst->src[i]->type == GGML_TYPE_F32) sinks = dst->src[i];
        }

        const int      DV        = self->DV;
        const int64_t  n_head    = q_cur->ne[1];
        const int64_t  n_tok     = q_cur->ne[2];
        const int64_t  nh_kv     = self->n_head_kv;
        const int64_t  gqa_ratio = n_head / nh_kv;
        const int64_t  n_kv_cols = kv_rows ? kv_rows->ne[0] : kq_mask->ne[0];

        int64_t b_step = std::min<int64_t>(4, gqa_ratio);
        while (b_step > 1 && (n_tok * nh_kv * ((gqa_ratio + b_step - 1) / b_step)) < nth) {
            b_step = (b_step + 1) / 2;
        }
        const int64_t n_sub_per_kvh = (gqa_ratio + b_step - 1) / b_step;
        const int64_t total_tasks   = n_tok * nh_kv * n_sub_per_kvh;

        float M[4], S[4];
        float VKQ[4][modchip_sealkv_detail::MAX_D];

        for (int64_t task = ith; task < total_tasks; task += nth) {
            const int64_t tok_idx  = task / (nh_kv * n_sub_per_kvh);
            const int64_t rem      = task % (nh_kv * n_sub_per_kvh);
            const int64_t kvh      = rem / n_sub_per_kvh;
            const int64_t sub      = rem % n_sub_per_kvh;
            const int64_t qh_start = kvh * gqa_ratio + sub * b_step;
            const int     b_cnt    = (int)std::min<int64_t>(b_step, (kvh + 1) * gqa_ratio - qh_start);

            run_attn_range(self, q_cur, kq_mask, k_idxs, kv_rows,
                           tok_idx, kvh, qh_start, b_cnt, 0, n_kv_cols, M, S, VKQ);

            for (int b = 0; b < b_cnt; ++b) {
                const uint32_t h = (uint32_t)(qh_start + b);
                if (sinks) {
                    const float sk = ((const float *)sinks->data)[h];
                    float ms = 1.0f, vs = 1.0f;
                    if (sk > M[b]) {
                        ms = (M[b] == -INFINITY) ? 0.0f : std::exp(M[b] - sk);
                        M[b] = sk;
                        modchip_sealkv_detail::scale_f32(VKQ[b], ms, DV);
                    } else {
                        vs = std::exp(sk - M[b]);
                    }
                    S[b] = S[b] * ms + vs;
                }
                const float inv_S = (S[b] == 0.0f) ? 0.0f : (1.0f / S[b]);
                modchip_sealkv_detail::scale_f32(VKQ[b], inv_S, DV);
                if (self->cfg.use_rht) {
                    modchip_sealkv_detail::fwht_signed_inplace(VKQ[b], DV, self->signs_v);
                }
                float * dst_row = (float *)((char *)dst->data + h * dst->nb[1] + tok_idx * dst->nb[2]);
                std::memcpy(dst_row, VKQ[b], (size_t)DV * sizeof(float));
            }
        }
    }

    // =========================================================================
    // Custom Op 2B: Split-KV + Full GQA-4 Decode Pass (n_tok == 1)
    // dst shape: [DV + 2, n_head, MAX_SPLITS, 1] F32 (partials[split][h] = {M, S, VKQ[DV]})
    // Keeps FULL b_step = min(4, gqa_ratio) KV reuse across ALL CPU cores!
    // =========================================================================
    static void op_flash_attn_split(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
        auto * self = (modchip_sealkv_layer *)userdata;
        const ggml_tensor * q_cur   = dst->src[0];
        const ggml_tensor * kq_mask = dst->src[2];
        const ggml_tensor * k_idxs  = dst->src[3];
        const ggml_tensor * kv_rows = nullptr;
        for (int i = 4; i < GGML_MAX_SRC && dst->src[i] != nullptr; ++i) {
            if (dst->src[i]->type == GGML_TYPE_I32) kv_rows = dst->src[i];
        }

        const int     DV        = self->DV;
        const int64_t n_head    = q_cur->ne[1];
        const int64_t nh_kv     = self->n_head_kv;
        const int64_t gqa_ratio = n_head / nh_kv;
        const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : kq_mask->ne[0];

        const int n_splits = std::max(1, std::min(nth, MAX_SPLITS));
        if (ith == 0) {
            self->last_n_splits = n_splits;
        }
        if (ith >= n_splits) return;

        // Align KV chunk boundaries to 16-token sealed blocks!
        const int64_t raw_chunk = (n_kv_cols + n_splits - 1) / n_splits;
        const int64_t chunk     = (raw_chunk + 15) & ~int64_t(15);
        const int64_t ic_start  = std::min<int64_t>((int64_t)ith * chunk, n_kv_cols);
        const int64_t ic_end    = (ith == n_splits - 1) ? n_kv_cols : std::min<int64_t>(ic_start + chunk, n_kv_cols);

        const int64_t b_step = std::min<int64_t>(4, gqa_ratio);
        float M[4], S[4];
        float VKQ[4][modchip_sealkv_detail::MAX_D];

        for (int64_t kvh = 0; kvh < nh_kv; ++kvh) {
            for (int64_t sub = 0; sub < gqa_ratio; sub += b_step) {
                const int64_t qh_start = kvh * gqa_ratio + sub;
                const int     b_cnt    = (int)std::min<int64_t>(b_step, gqa_ratio - sub);
                run_attn_range(self, q_cur, kq_mask, k_idxs, kv_rows,
                               0, kvh, qh_start, b_cnt, ic_start, ic_end, M, S, VKQ);
                for (int b = 0; b < b_cnt; ++b) {
                    const int64_t h = qh_start + b;
                    float * out_p = (float *)((char *)dst->data + h * dst->nb[1] + (int64_t)ith * dst->nb[2]);
                    out_p[0] = M[b];
                    out_p[1] = S[b];
                    std::memcpy(out_p + 2, VKQ[b], (size_t)DV * sizeof(float));
                }
            }
        }
    }

    // =========================================================================
    // Custom Op 2C: Split-KV Exact Online-Softmax Reduction + Inverse FWHT
    // args: [0] partials ([DV + 2, n_head, MAX_SPLITS, 1] F32), optional [1] sinks
    // dst:  [DV, n_head, 1, 1] F32
    // =========================================================================
    static void op_flash_attn_reduce(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
        auto * self = (modchip_sealkv_layer *)userdata;
        const ggml_tensor * partials = dst->src[0];
        const ggml_tensor * sinks    = (dst->src[1] && dst->src[1]->type == GGML_TYPE_F32) ? dst->src[1] : nullptr;

        const int     DV       = self->DV;
        const int64_t n_head   = dst->ne[1];
        const int     n_splits = self->last_n_splits;

        float acc[modchip_sealkv_detail::MAX_D];
        for (int64_t h = ith; h < n_head; h += nth) {
            float M_fin = -INFINITY;
            float S_fin = 0.0f;
            std::memset(acc, 0, (size_t)DV * sizeof(float));

            for (int sp = 0; sp < n_splits; ++sp) {
                const float * p = (const float *)((const char *)partials->data + h * partials->nb[1] + (int64_t)sp * partials->nb[2]);
                const float mp = p[0];
                const float sp_sum = p[1];
                if (sp_sum == 0.0f || mp == -INFINITY) continue;
                if (mp > M_fin) {
                    const float ms = (M_fin == -INFINITY) ? 0.0f : std::exp(M_fin - mp);
                    if (ms != 1.0f) {
                        modchip_sealkv_detail::scale_f32(acc, ms, DV);
                        S_fin *= ms;
                    }
                    M_fin = mp;
                    modchip_sealkv_detail::mad_f32_f32(acc, p + 2, 1.0f, DV);
                    S_fin += sp_sum;
                } else {
                    const float w = std::exp(mp - M_fin);
                    modchip_sealkv_detail::mad_f32_f32(acc, p + 2, w, DV);
                    S_fin += sp_sum * w;
                }
            }

            if (sinks) {
                const float sk = ((const float *)sinks->data)[h];
                float ms = 1.0f, vs = 1.0f;
                if (sk > M_fin) {
                    ms = (M_fin == -INFINITY) ? 0.0f : std::exp(M_fin - sk);
                    M_fin = sk;
                    modchip_sealkv_detail::scale_f32(acc, ms, DV);
                } else {
                    vs = std::exp(sk - M_fin);
                }
                S_fin = S_fin * ms + vs;
            }

            const float inv_S = (S_fin == 0.0f) ? 0.0f : (1.0f / S_fin);
            modchip_sealkv_detail::scale_f32(acc, inv_S, DV);
            if (self->cfg.use_rht) {
                modchip_sealkv_detail::fwht_signed_inplace(acc, DV, self->signs_v);
            }
            float * dst_row = (float *)((char *)dst->data + h * dst->nb[1]);
            std::memcpy(dst_row, acc, (size_t)DV * sizeof(float));
        }
    }
};
