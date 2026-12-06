#pragma once

// =============================================================================
// Modchip Inkling-2 Bounded-Error AVX-512 Graph Fusion (`llama-inkling2-fused.h`)
// Eliminates ~4,300+ cross-CCD threadpool barriers & intermediate DRAM passes
// per token on Inkling-2-Mini (48 logical layers), bounded-error (<1 ULP) &
// empirically parity-verified:
//   1. Fused SiTU activation (`LLM_FFN_SITU`):   9 nodes  -> 1 node  (-384/tok)
//   2. Fused L2 row clip (+scale +tau):          7-10     -> 1 node  (-1,008/tok)
//   3. Fused depth attention `mix()`:            10-16    -> 1 node  (-1,220/tok)
//   4. Fused shortconv (+4-lag dynamic +res+sc): 3-23     -> 1 node  (-864/tok)
//   5. Fused loop control dual-RMS + mix:        10 nodes -> 2 nodes (-768/tok)
//   6. Fused gated attention `cur * sigmoid(g)`: 2 nodes  -> 1 node  (-48/tok)
//   7. Fused relative-bias gather (`kq_b`):      7 nodes  -> 1 node  (-288/tok)
//   8. Fused final logit softcap + unpad:        4 nodes  -> 1 node  (-3/tok)
// Uses GCC/Clang function multiversioning `__attribute__((target("avx512f,fma")))`
// with runtime `__builtin_cpu_supports("avx512f")` dispatch so `libllama.so`
// emits full 512-bit ZMM instructions even when built without global `-mavx512f`.
// Env toggles:
//   MODCHIP_INK2_FUSE=0         disables all Inkling-2 graph fusion for A/B parity testing.
//   MODCHIP_INK2_FUSE_MASK=0x.. bitmask selecting individual fusion stages (default 0xEFF):
//     bit  0 (0x001): Fused SiTU activation (`LLM_FFN_SITU`)
//     bit  1 (0x002): Fused L2 row clip (+scale +tau)
//     bit  2 (0x004): Fused depth attention `mix()`
//     bit  3 (0x008): Fused shortconv (+4-lag dynamic +res+sc)
//     bit  4 (0x010): Fused loop control dual-RMS concat + control mix (N > 8 / fallback)
//     bit  5 (0x020): Fused relative-bias gather (`kq_b`)
//     bit  6 (0x040): Fused gated attention `cur * sigmoid(g)`
//     bit  7 (0x080): Fused final logit softcap + unpad
//     bit  8 (0x100): Fused RMS norm + mul (OFF by default: upstream ggml path is faster)
//     bit  9 (0x200): Fused loop control Down + Apply (AVX-512F, N <= 8)
//     bit 10 (0x400): Fused multi-output Q8_0 attention & lm_head GEMV (AVX-512 VNNI, N == 1)
//     bit 11 (0x800): Fused N=1 MoE pipeline (router+topk+gate_up_SiTU+down_sum, AVX-512 VNNI)
// =============================================================================

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <vector>
#include <mutex>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(MODCHIP_INK2_DISABLE_AVX512)
#define MODCHIP_INK2_HAS_AVX512_TARGET 1
#define MODCHIP_AVX512_FN __attribute__((target("avx512f,avx512dq,fma"), noinline))
#define MODCHIP_AVX512_INLINE __attribute__((target("avx512f,avx512dq,fma"), always_inline)) static inline
#include <cpuid.h>
#include <immintrin.h>
#else
#define MODCHIP_INK2_HAS_AVX512_TARGET 0
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(MODCHIP_INK2_DISABLE_AVX2)
#define MODCHIP_INK2_HAS_AVX2_TARGET 1
#define MODCHIP_AVX2_FN     __attribute__((target("avx2,fma,f16c"), noinline))
#define MODCHIP_AVX2_INLINE __attribute__((target("avx2,fma,f16c"), always_inline)) static inline
#if !defined(MODCHIP_INK2_DISABLE_AVXVNNI) && ((defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && __GNUC__ >= 11))
#define MODCHIP_INK2_HAS_AVXVNNI_TARGET 1
#define MODCHIP_AVXVNNI_FN     __attribute__((target("avx2,avxvnni,f16c,fma"), noinline))
#define MODCHIP_AVXVNNI_INLINE __attribute__((target("avx2,avxvnni,f16c,fma"), always_inline)) static inline
#else
#define MODCHIP_INK2_HAS_AVXVNNI_TARGET 0
#endif
#if !MODCHIP_INK2_HAS_AVX512_TARGET
#include <cpuid.h>
#include <immintrin.h>
#endif
#else
#define MODCHIP_INK2_HAS_AVX2_TARGET 0
#define MODCHIP_INK2_HAS_AVXVNNI_TARGET 0
#endif

namespace modchip_ink2 {

inline int fusion_mask() {
    static const int mask = []() {
        const char * env_f = std::getenv("MODCHIP_INK2_FUSE");
        if (env_f && std::atoi(env_f) == 0) {
            return 0;
        }
        const char * env_m = std::getenv("MODCHIP_INK2_FUSE_MASK");
        return (env_m && env_m[0]) ? (int) std::strtol(env_m, nullptr, 0) : 0xEFF;
    }();
    return mask;
}

inline bool fusion_enabled(int bit = -1) {
    const int m = fusion_mask();
    return (bit < 0) ? (m != 0) : ((m & (1 << bit)) != 0);
}

inline bool moe_prune_env_active() {
    auto is_set = [](const char * name) {
        const char * v = std::getenv(name);
        return v != nullptr && v[0] != '\0';
    };
    return is_set("LLAMA_MOE_TOP_K") || is_set("DSV4_MOE_CFG_PATH") || is_set("DSV4_MOE_TOPK") || is_set("DSV4_MOE_MIN_W");
}

inline bool tensor_on_cpu(const struct ggml_tensor * t) {
    while (t && !t->buffer && t->view_src) {
        t = t->view_src;
    }
    if (!t || !t->buffer) {
        return true;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return !dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

// Strict layout check for fused ops that directly dereference raw block layouts
// (Q8_0, IQ4_NL, MXFP4, F32 weights). Rejects CPU_REPACK (LLAMA_REPACK_MOE=1),
// AMX, KleidiAI, and AArch64 repacked buffers (which have extra != nullptr and/or
// non-host buffer types).
inline bool tensor_is_plain_cpu(const struct ggml_tensor * t) {
    while (t && !t->buffer && t->view_src) {
        t = t->view_src;
    }
    if (!t) {
        return false;
    }
    if (t->extra != nullptr) {
        return false;
    }
    if (!t->buffer) {
        return true;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    if (!ggml_backend_buft_is_host(buft)) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return !dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

inline bool has_avx512f() {
#if MODCHIP_INK2_HAS_AVX512_TARGET
    static const int cached = []() {
        const char * no_simd = std::getenv("MODCHIP_INK2_NO_SIMD");
        if (no_simd && std::atoi(no_simd) > 0) {
            return 0;
        }
        return (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("fma")) ? 1 : 0;
    }();
    return cached != 0;
#else
    return false;
#endif
}

inline bool has_avx512_vnni() {
#if MODCHIP_INK2_HAS_AVX512_TARGET
    static const int cached = []() {
        const char * no_simd = std::getenv("MODCHIP_INK2_NO_SIMD");
        if (no_simd && std::atoi(no_simd) > 0) {
            return 0;
        }
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        const bool has_f16c = (__get_cpuid(1, &eax, &ebx, &ecx, &edx) != 0) && ((ecx & (1u << 29)) != 0);
        return (__builtin_cpu_supports("avx512f") &&
                __builtin_cpu_supports("avx512bw") &&
                __builtin_cpu_supports("avx512dq") &&
                __builtin_cpu_supports("avx512vnni") &&
                has_f16c &&
                __builtin_cpu_supports("fma")) ? 1 : 0;
    }();
    return cached != 0;
#else
    return false;
#endif
}

inline bool has_avx2_fma() {
#if MODCHIP_INK2_HAS_AVX2_TARGET
    static const int cached = []() {
        const char * no_simd = std::getenv("MODCHIP_INK2_NO_SIMD");
        if (no_simd && std::atoi(no_simd) > 0) {
            return 0;
        }
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        const bool has_f16c = (__get_cpuid(1, &eax, &ebx, &ecx, &edx) != 0) && ((ecx & (1u << 29)) != 0);
        return (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && has_f16c) ? 1 : 0;
    }();
    return cached != 0;
#else
    return false;
#endif
}

inline bool has_avx_vnni() {
#if MODCHIP_INK2_HAS_AVXVNNI_TARGET
    static const int cached = []() {
        const char * no_simd = std::getenv("MODCHIP_INK2_NO_SIMD");
        if (no_simd && std::atoi(no_simd) > 0) {
            return 0;
        }
        if (!has_avx2_fma()) {
            return 0;
        }
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx) == 0) {
            return 0;
        }
        return ((eax & (1u << 4)) != 0) ? 1 : 0;
    }();
    return cached != 0;
#else
    return false;
#endif
}

inline bool nt_stream_enabled() {
    static const int cached = []() {
        const char * env = std::getenv("LLAMA_NT_STREAM_MM");
        if (env && env[0]) {
            return (std::atoi(env) == 0) ? 0 : 1;
        }
        // Non-temporal stores/prefetches hurt L3 reuse on <=16 MB L3 CPUs (e.g. i7-1255U)
        return has_avx512f() ? 1 : 0;
    }();
    return cached != 0;
}



inline int choose_n_tasks(int64_t total_elems, int64_t parallel_units) {
    if (total_elems < 16384 || parallel_units <= 1) {
        return 1;
    }
    return (parallel_units < 16) ? (int) parallel_units : GGML_N_TASKS_MAX;
}

#if MODCHIP_INK2_HAS_AVX2_TARGET
// modchip: dynamic row chunks for custom ops on hybrid hosts, where a static split waits for the slowest (E) core.
// MODCHIP_INK2_DYN=0 keeps the static split; unset or 1: on for hosts without AVX-512, 2: everywhere. The chunk counter
// lives in op_params[14..15] of the node, unused by custom ops; the last thread to finish resets it before the barrier
// after the node. Every row is computed the same way in any chunk, so the results do not change.
static_assert(GGML_MAX_OP_PARAMS >= 16 * sizeof(int32_t) && GGML_INTERNAL_OP_PARAMS <= 14,
              "op_params too small for the chunk counter");
inline bool dyn_chunks_enabled(int nth) {
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_DYN");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v == 2 || (v == 1 && !has_avx512f());
    }();
    return en && nth > 1;
}
inline int32_t * dyn_counter(struct ggml_tensor * dst) {
    return (int32_t *) dst->op_params + 14;
}
// first row of the next chunk
inline int64_t dyn_next(int32_t * ctr, int64_t chunk) {
    return (int64_t) __atomic_fetch_add(ctr, 1, __ATOMIC_RELAXED) * chunk;
}
inline void dyn_done(int32_t * ctr, int nth) {
    if (__atomic_add_fetch(&ctr[1], 1, __ATOMIC_ACQ_REL) == nth) {
        __atomic_store_n(&ctr[0], 0, __ATOMIC_RELAXED);
        __atomic_store_n(&ctr[1], 0, __ATOMIC_RELEASE);
    }
}
// fn(q0, q1) over the n rows of dst: chunks of up to 16 rows from the counter, or the static split by thread
template <typename F>
inline void dyn_rows_run(struct ggml_tensor * dst, int ith, int nth, int64_t n, F && fn) {
    if (dyn_chunks_enabled(nth) && n >= 4 * (int64_t) nth) {
        int32_t * ctr = dyn_counter(dst);
        const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(16, n / (8 * (int64_t) nth)));
        for (int64_t q0; (q0 = dyn_next(ctr, chunk)) < n; ) {
            fn(q0, std::min<int64_t>(n, q0 + chunk));
        }
        dyn_done(ctr, nth);
        return;
    }
    const int64_t d  = (n + nth - 1) / nth;
    const int64_t q0 = d * ith;
    const int64_t q1 = std::min<int64_t>(n, q0 + d);
    if (q0 < q1) {
        fn(q0, q1);
    }
}
#endif

// =============================================================================
// Parameter Interning (mutex-guarded append-only std::deque, pointer-stable)
// =============================================================================
template <typename T, typename EqPred>
inline void * intern_append_only(std::mutex & mtx, std::deque<T> & slots, const T & cand, EqPred same) {
    std::lock_guard<std::mutex> lock(mtx);
    for (auto & item : slots) {
        if (same(item, cand)) {
            return &item;
        }
    }
    slots.push_back(cand);
    return &slots.back();
}

struct SituParams {
    float beta;
    float inv_beta;
    float lb;
    float inv_lb;
};

inline void * intern_situ_params(float beta, float lb) {
    static std::mutex mtx;
    static std::deque<SituParams> slots;
    const SituParams cand{
        beta,
        (beta != 0.0f) ? (1.0f / beta) : 0.0f,
        lb,
        (lb > 0.0f) ? (1.0f / lb) : 0.0f,
    };
    return intern_append_only(mtx, slots, cand, [](const SituParams & a, const SituParams & b) {
        return a.beta == b.beta && a.lb == b.lb;
    });
}

struct ClipParams {
    float threshold;
    int   scale_idx; // -1 if none
    int   tau_idx;   // -1 if none
};

inline void * intern_clip_params(float threshold, int scale_idx, int tau_idx) {
    static std::mutex mtx;
    static std::deque<ClipParams> slots;
    const ClipParams cand{ threshold, scale_idx, tau_idx };
    return intern_append_only(mtx, slots, cand, [](const ClipParams & a, const ClipParams & b) {
        return a.threshold == b.threshold && a.scale_idx == b.scale_idx && a.tau_idx == b.tau_idx;
    });
}

struct MixParams {
    int   n_states;
    float inv_sqrt_d;
};

inline void * intern_mix_params(int n_states, float inv_sqrt_d) {
    static std::mutex mtx;
    static std::deque<MixParams> slots;
    const MixParams cand{ n_states, inv_sqrt_d };
    return intern_append_only(mtx, slots, cand, [](const MixParams & a, const MixParams & b) {
        return a.n_states == b.n_states && a.inv_sqrt_d == b.inv_sqrt_d;
    });
}

struct ConvParams {
    int64_t n_conv;
    int64_t n_seq_tokens;
    int64_t n_seqs;
    int     has_dynamic;
    float   inv_sqrt;
    int     cur_taps; // taps read from the rows of cur, x holds the past columns and a tail (see conv_cur_taps_ok)
    int     dec;      // one token: src[1] is the past view, src[3] the state cell, src[4] dynamic (see conv_dec_ok)
};

inline void * intern_conv_params(int64_t n_conv, int64_t n_seq_tokens, int64_t n_seqs, int has_dynamic, float inv_sqrt,
                                 int cur_taps = 0, int dec = 0) {
    static std::mutex mtx;
    static std::deque<ConvParams> slots;
    const ConvParams cand{ n_conv, n_seq_tokens, n_seqs, has_dynamic, inv_sqrt, cur_taps, dec };
    return intern_append_only(mtx, slots, cand, [](const ConvParams & a, const ConvParams & b) {
        return a.n_conv == b.n_conv &&
               a.n_seq_tokens == b.n_seq_tokens &&
               a.n_seqs == b.n_seqs &&
               a.has_dynamic == b.has_dynamic &&
               a.inv_sqrt == b.inv_sqrt &&
               a.cur_taps == b.cur_taps &&
               a.dec == b.dec;
    });
}

inline void * intern_float_param(float v) {
    static std::mutex mtx;
    static std::deque<float> slots;
    return intern_append_only(mtx, slots, v, [](const float & a, const float & b) {
        return a == b;
    });
}

// =============================================================================
// AVX-512 Bounded-Error (<1 ULP) Math Helpers + Targeted Kernel Implementations
// =============================================================================
#if MODCHIP_INK2_HAS_AVX512_TARGET

MODCHIP_AVX512_INLINE __m512 fast_exp_ps(__m512 x) {
    const __mmask16 m_nan = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
    const __m512 lo = _mm512_set1_ps(-87.0f);
    const __m512 hi = _mm512_set1_ps(88.0f);
    const __m512 ovf = _mm512_set1_ps(88.7228f);
    const __mmask16 mask_nonzero = _mm512_cmp_ps_mask(x, lo, _CMP_GT_OQ);
    const __mmask16 mask_inf     = _mm512_cmp_ps_mask(x, ovf, _CMP_GT_OQ);
    const __m512 xc = _mm512_min_ps(_mm512_max_ps(x, lo), hi);

    const __m512 log2e  = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);

    const __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(xc, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, xc);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);

    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.0f / 5040.0f), r, _mm512_set1_ps(1.0f / 720.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));

    const __m512i k = _mm512_cvtps_epi32(fx);
    const __m512 pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(k, _mm512_set1_epi32(127)), 23));
    const __m512 res = _mm512_mask_blend_ps(mask_inf, _mm512_maskz_mul_ps(mask_nonzero, p, pow2k), _mm512_set1_ps(INFINITY));
    return _mm512_mask_blend_ps(m_nan, res, x);
}

MODCHIP_AVX512_INLINE __m512 fast_tanh_ps(__m512 x) {
    const __mmask16 m_nan = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
    const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x80000000));
    const __m512 sign = _mm512_and_ps(x, sign_mask);
    const __m512 ax   = _mm512_andnot_ps(sign_mask, x);

    const __mmask16 m_small = _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.125f), _CMP_LT_OQ);

    const __m512 x2 = _mm512_mul_ps(x, x);
    __m512 ts = _mm512_fmadd_ps(x2, _mm512_set1_ps(-17.0f / 315.0f), _mm512_set1_ps(2.0f / 15.0f));
    ts = _mm512_fmadd_ps(x2, ts, _mm512_set1_ps(-1.0f / 3.0f));
    ts = _mm512_fmadd_ps(_mm512_mul_ps(x, x2), ts, x);

    const __m512 e   = fast_exp_ps(_mm512_mul_ps(_mm512_set1_ps(-2.0f), ax));
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 tb  = _mm512_or_ps(_mm512_div_ps(_mm512_sub_ps(one, e), _mm512_add_ps(one, e)), sign);

    return _mm512_mask_blend_ps(m_nan, _mm512_mask_blend_ps(m_small, tb, ts), x);
}

MODCHIP_AVX512_INLINE __m512 fast_sigmoid_ps(__m512 x) {
    const __mmask16 m_nan = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
    const __m512 sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x80000000));
    const __m512 ax  = _mm512_andnot_ps(sign_mask, x);
    const __mmask16 m_neg = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ);
    const __m512 e   = fast_exp_ps(_mm512_sub_ps(_mm512_setzero_ps(), ax));
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 inv = _mm512_div_ps(one, _mm512_add_ps(one, e));
    return _mm512_mask_blend_ps(m_nan, _mm512_mask_mul_ps(inv, m_neg, e, inv), x);
}

MODCHIP_AVX512_INLINE float fast_tanh_scalar_avx512(float x) {
    return _mm512_cvtss_f32(fast_tanh_ps(_mm512_set1_ps(x)));
}

MODCHIP_AVX512_INLINE float fast_sigmoid_scalar_avx512(float x) {
    return _mm512_cvtss_f32(fast_sigmoid_ps(_mm512_set1_ps(x)));
}

MODCHIP_AVX512_FN inline void fused_situ_avx512(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int ith, int nth, const SituParams p) {
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const int64_t dr = (nrows + nth - 1) / nth;
    const int64_t r0 = dr * ith;
    const int64_t r1 = (r0 + dr < nrows) ? (r0 + dr) : nrows;
    const bool has_lb = (p.lb > 0.0f);

    const __m512 vbeta    = _mm512_set1_ps(p.beta);
    const __m512 vinvbeta = _mm512_set1_ps(p.inv_beta);
    const __m512 vlb      = _mm512_set1_ps(p.lb);
    const __m512 vinvlb   = _mm512_set1_ps(p.inv_lb);

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1  = r % ne1;
        const int64_t rem = r / ne1;
        const int64_t i2  = rem % ne2;
        const int64_t i3  = rem / ne2;

        const float * ga = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        const float * up = (const float *) ((const char *) b->data + i1 * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3]);
        float       * dy = (float *)       ((char *) dst->data     + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);

        int64_t i0 = 0;
        if (has_lb) {
            for (; i0 + 15 < ne0; i0 += 16) {
                const __m512 vg  = _mm512_loadu_ps(ga + i0);
                const __m512 vu  = _mm512_loadu_ps(up + i0);
                const __m512 act = _mm512_mul_ps(_mm512_mul_ps(vbeta, fast_tanh_ps(_mm512_mul_ps(vg, vinvbeta))), fast_sigmoid_ps(vg));
                const __m512 us  = _mm512_mul_ps(vlb, fast_tanh_ps(_mm512_mul_ps(vu, vinvlb)));
                _mm512_storeu_ps(dy + i0, _mm512_mul_ps(act, us));
            }
            for (; i0 < ne0; ++i0) {
                const float g = ga[i0], u = up[i0];
                dy[i0] = (p.beta * std::tanh(g * p.inv_beta)) / (1.0f + std::exp(-g)) * (p.lb * std::tanh(u * p.inv_lb));
            }
        } else {
            for (; i0 + 15 < ne0; i0 += 16) {
                const __m512 vg  = _mm512_loadu_ps(ga + i0);
                const __m512 vu  = _mm512_loadu_ps(up + i0);
                const __m512 act = _mm512_mul_ps(_mm512_mul_ps(vbeta, fast_tanh_ps(_mm512_mul_ps(vg, vinvbeta))), fast_sigmoid_ps(vg));
                _mm512_storeu_ps(dy + i0, _mm512_mul_ps(act, vu));
            }
            for (; i0 < ne0; ++i0) {
                const float g = ga[i0];
                dy[i0] = (p.beta * std::tanh(g * p.inv_beta)) / (1.0f + std::exp(-g)) * up[i0];
            }
        }
    }
}

MODCHIP_AVX512_FN inline void fused_clip_avx512(
        struct ggml_tensor * dst, int ith, int nth, const ClipParams p) {
    const struct ggml_tensor * a     = dst->src[0];
    const struct ggml_tensor * scale = (p.scale_idx >= 0) ? dst->src[p.scale_idx] : nullptr;
    const struct ggml_tensor * tau   = (p.tau_idx   >= 0) ? dst->src[p.tau_idx]   : nullptr;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const int64_t dr = (nrows + nth - 1) / nth;
    const int64_t r0 = dr * ith;
    const int64_t r1 = (r0 + dr < nrows) ? (r0 + dr) : nrows;

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1  = r % ne1;
        const int64_t rem = r / ne1;
        const int64_t i2  = rem % ne2;
        const int64_t i3  = rem / ne2;

        const float * x = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        float       * y = (float *)       ((char *) dst->data     + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);

        float sum_sq = 0.0f;
        if (scale) {
            const int64_t b1 = i1 % scale->ne[1], b2 = i2 % scale->ne[2], b3 = i3 % scale->ne[3];
            const float * s = (const float *) ((const char *) scale->data + b1 * scale->nb[1] + b2 * scale->nb[2] + b3 * scale->nb[3]);
            int64_t i0 = 0;
            __m512 vacc = _mm512_setzero_ps();
            for (; i0 + 15 < ne0; i0 += 16) {
                const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + i0), _mm512_loadu_ps(s + i0));
                _mm512_storeu_ps(y + i0, v);
                vacc = _mm512_fmadd_ps(v, v, vacc);
            }
            sum_sq = _mm512_reduce_add_ps(vacc);
            for (; i0 < ne0; ++i0) {
                const float v = x[i0] * s[i0];
                y[i0] = v;
                sum_sq += v * v;
            }
        } else {
            int64_t i0 = 0;
            __m512 vacc = _mm512_setzero_ps();
            for (; i0 + 15 < ne0; i0 += 16) {
                const __m512 v = _mm512_loadu_ps(x + i0);
                vacc = _mm512_fmadd_ps(v, v, vacc);
            }
            sum_sq = _mm512_reduce_add_ps(vacc);
            for (; i0 < ne0; ++i0) {
                sum_sq += x[i0] * x[i0];
            }
        }

        const float norm = std::sqrt(sum_sq) + 1e-6f;
        float factor = p.threshold / norm;
        if (factor > 1.0f) factor = 1.0f;
        if (factor < 0.0f) factor = 0.0f;

        if (tau) {
            const int64_t t2 = i2 % tau->ne[2];
            factor *= *((const float *) ((const char *) tau->data + t2 * tau->nb[2]));
        }

        const __m512 vf = _mm512_set1_ps(factor);
        if (scale) {
            if (factor != 1.0f) {
                int64_t i0 = 0;
                for (; i0 + 15 < ne0; i0 += 16) {
                    _mm512_storeu_ps(y + i0, _mm512_mul_ps(_mm512_loadu_ps(y + i0), vf));
                }
                for (; i0 < ne0; ++i0) y[i0] *= factor;
            }
        } else {
            int64_t i0 = 0;
            for (; i0 + 15 < ne0; i0 += 16) {
                _mm512_storeu_ps(y + i0, _mm512_mul_ps(_mm512_loadu_ps(x + i0), vf));
            }
            for (; i0 < ne0; ++i0) y[i0] = x[i0] * factor;
        }
    }
}

MODCHIP_AVX512_FN inline void fused_mix_avx512(
        struct ggml_tensor * dst, int ith, int nth, const MixParams p) {
    const struct ggml_tensor * query = dst->src[0];
    const int M = p.n_states;
    const int64_t n_embd = dst->ne[0], n_q = dst->ne[1], n_tokens = dst->ne[2];
    const float inv_n_embd = 1.0f / (float) n_embd;

    const int64_t dt = (n_tokens + nth - 1) / nth;
    const int64_t t0 = dt * ith;
    const int64_t t1 = (t0 + dt < n_tokens) ? (t0 + dt) : n_tokens;

    const float * q_ptrs[8];
    for (int64_t q = 0; q < n_q; ++q) {
        q_ptrs[q] = (const float *) ((const char *) query->data + q * query->nb[1]);
    }

    for (int64_t t = t0; t < t1; ++t) {
        const float * s_ptrs[GGML_MAX_SRC];
        float rms_inv[GGML_MAX_SRC];
        float scores[8][GGML_MAX_SRC];

        for (int m = 0; m < M; ++m) {
            const struct ggml_tensor * st = dst->src[1 + m];
            const float * sp = (const float *) ((const char *) st->data + t * st->nb[1]);
            s_ptrs[m] = sp;

            float sum_sq = 0.0f;
            float dots[8] = { 0.0f };
            int64_t i = 0;
            __m512 vsq = _mm512_setzero_ps();
            if (n_q == 1) {
                __m512 vd0 = _mm512_setzero_ps();
                const float * q0 = q_ptrs[0];
                for (; i + 15 < n_embd; i += 16) {
                    const __m512 vs = _mm512_loadu_ps(sp + i);
                    vsq = _mm512_fmadd_ps(vs, vs, vsq);
                    vd0 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(q0 + i), vd0);
                }
                sum_sq  = _mm512_reduce_add_ps(vsq);
                dots[0] = _mm512_reduce_add_ps(vd0);
            } else if (n_q == 3) {
                __m512 vd0 = _mm512_setzero_ps(), vd1 = _mm512_setzero_ps(), vd2 = _mm512_setzero_ps();
                const float * q0 = q_ptrs[0], * q1 = q_ptrs[1], * q2 = q_ptrs[2];
                for (; i + 15 < n_embd; i += 16) {
                    const __m512 vs = _mm512_loadu_ps(sp + i);
                    vsq = _mm512_fmadd_ps(vs, vs, vsq);
                    vd0 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(q0 + i), vd0);
                    vd1 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(q1 + i), vd1);
                    vd2 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(q2 + i), vd2);
                }
                sum_sq  = _mm512_reduce_add_ps(vsq);
                dots[0] = _mm512_reduce_add_ps(vd0);
                dots[1] = _mm512_reduce_add_ps(vd1);
                dots[2] = _mm512_reduce_add_ps(vd2);
            } else if (n_q == 4) {
                __m512 vd0 = _mm512_setzero_ps(), vd1 = _mm512_setzero_ps(), vd2 = _mm512_setzero_ps(), vd3 = _mm512_setzero_ps();
                const float * q0 = q_ptrs[0], * q1 = q_ptrs[1], * q2 = q_ptrs[2], * q3 = q_ptrs[3];
                for (; i + 15 < n_embd; i += 16) {
                    const __m512 vs = _mm512_loadu_ps(sp + i);
                    vsq = _mm512_fmadd_ps(vs, vs, vsq);
                    vd0 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(q0 + i), vd0);
                    vd1 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(q1 + i), vd1);
                    vd2 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(q2 + i), vd2);
                    vd3 = _mm512_fmadd_ps(vs, _mm512_loadu_ps(q3 + i), vd3);
                }
                sum_sq  = _mm512_reduce_add_ps(vsq);
                dots[0] = _mm512_reduce_add_ps(vd0);
                dots[1] = _mm512_reduce_add_ps(vd1);
                dots[2] = _mm512_reduce_add_ps(vd2);
                dots[3] = _mm512_reduce_add_ps(vd3);
            } else {
                for (; i + 15 < n_embd; i += 16) {
                    const __m512 vs = _mm512_loadu_ps(sp + i);
                    vsq = _mm512_fmadd_ps(vs, vs, vsq);
                }
                sum_sq = _mm512_reduce_add_ps(vsq);
                for (; i < n_embd; ++i) {
                    const float v = sp[i];
                    sum_sq += v * v;
                }
                for (int64_t q = 0; q < n_q; ++q) {
                    __m512 vdq = _mm512_setzero_ps();
                    const float * qp = q_ptrs[q];
                    int64_t j = 0;
                    for (; j + 15 < n_embd; j += 16) vdq = _mm512_fmadd_ps(_mm512_loadu_ps(sp + j), _mm512_loadu_ps(qp + j), vdq);
                    dots[q] = _mm512_reduce_add_ps(vdq);
                    for (; j < n_embd; ++j) dots[q] += sp[j] * qp[j];
                }
                i = n_embd;
            }
            for (; i < n_embd; ++i) {
                const float v = sp[i];
                sum_sq += v * v;
                for (int64_t q = 0; q < n_q; ++q) dots[q] += v * q_ptrs[q][i];
            }

            const float ri = 1.0f / std::sqrt(sum_sq * inv_n_embd + 1e-6f);
            rms_inv[m] = ri;
            const float sc = ri * p.inv_sqrt_d;
            for (int64_t q = 0; q < n_q; ++q) scores[q][m] = dots[q] * sc;
        }

        float eff_w[8][GGML_MAX_SRC];
        for (int64_t q = 0; q < n_q; ++q) {
            float smax = scores[q][0];
            for (int m = 1; m < M; ++m) if (scores[q][m] > smax) smax = scores[q][m];
            float ssum = 0.0f, exps[GGML_MAX_SRC];
            for (int m = 0; m < M; ++m) {
                exps[m] = std::exp(scores[q][m] - smax);
                ssum += exps[m];
            }
            const float inv_ssum = 1.0f / ssum;
            for (int m = 0; m < M; ++m) eff_w[q][m] = (exps[m] * inv_ssum) * rms_inv[m];
        }

        for (int64_t q = 0; q < n_q; ++q) {
            float * out = (float *) ((char *) dst->data + q * dst->nb[1] + t * dst->nb[2]);
            int64_t i = 0;
            __m512 vw[GGML_MAX_SRC];
            for (int m = 0; m < M; ++m) vw[m] = _mm512_set1_ps(eff_w[q][m]);
            for (; i + 15 < n_embd; i += 16) {
                __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(s_ptrs[0] + i), vw[0]);
                for (int m = 1; m < M; ++m) {
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(s_ptrs[m] + i), vw[m], acc);
                }
                _mm512_storeu_ps(out + i, acc);
            }
            for (; i < n_embd; ++i) {
                float acc = s_ptrs[0][i] * eff_w[q][0];
                for (int m = 1; m < M; ++m) acc += s_ptrs[m][i] * eff_w[q][m];
                out[i] = acc;
            }
        }
    }
}

MODCHIP_AVX512_FN inline void fused_dual_rms_concat_avx512(
        struct ggml_tensor * dst, int ith, int nth) {
    const struct ggml_tensor * a = dst->src[0];
    const struct ggml_tensor * b = dst->src[1];
    const int64_t n_embd = a->ne[0], n_tokens = dst->ne[1];
    const float inv_n = 1.0f / (float) n_embd;
    const int64_t dt = (n_tokens + nth - 1) / nth;
    const int64_t t0 = dt * ith;
    const int64_t t1 = (t0 + dt < n_tokens) ? (t0 + dt) : n_tokens;

    for (int64_t t = t0; t < t1; ++t) {
        const float * xa = (const float *) ((const char *) a->data + t * a->nb[1]);
        const float * xb = (const float *) ((const char *) b->data + t * b->nb[1]);
        float       * y0 = (float *)       ((char *) dst->data     + t * dst->nb[1]);
        float       * y1 = y0 + n_embd;

        __m512 va = _mm512_setzero_ps(), vb = _mm512_setzero_ps();
        int64_t i = 0;
        for (; i + 15 < n_embd; i += 16) {
            const __m512 sa = _mm512_loadu_ps(xa + i);
            const __m512 sb = _mm512_loadu_ps(xb + i);
            va = _mm512_fmadd_ps(sa, sa, va);
            vb = _mm512_fmadd_ps(sb, sb, vb);
        }
        float sqa = _mm512_reduce_add_ps(va);
        float sqb = _mm512_reduce_add_ps(vb);
        for (; i < n_embd; ++i) { sqa += xa[i] * xa[i]; sqb += xb[i] * xb[i]; }

        const float ra = 1.0f / std::sqrt(sqa * inv_n + 1e-6f);
        const float rb = 1.0f / std::sqrt(sqb * inv_n + 1e-6f);
        const __m512 vra = _mm512_set1_ps(ra), vrb = _mm512_set1_ps(rb);
        i = 0;
        for (; i + 15 < n_embd; i += 16) {
            _mm512_storeu_ps(y0 + i, _mm512_mul_ps(_mm512_loadu_ps(xa + i), vra));
            _mm512_storeu_ps(y1 + i, _mm512_mul_ps(_mm512_loadu_ps(xb + i), vrb));
        }
        for (; i < n_embd; ++i) { y0[i] = xa[i] * ra; y1[i] = xb[i] * rb; }
    }
}

MODCHIP_AVX512_FN inline void fused_control_mix_avx512(
        struct ggml_tensor * dst, int ith, int nth) {
    const struct ggml_tensor * a_cur = dst->src[0];
    const struct ggml_tensor * a_msg = dst->src[1];
    const struct ggml_tensor * a_fgt = dst->src[2];
    const struct ggml_tensor * a_gn  = dst->src[3];
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1];
    const int64_t dt = (ne1 + nth - 1) / nth;
    const int64_t t0 = dt * ith;
    const int64_t t1 = (t0 + dt < ne1) ? (t0 + dt) : ne1;

    for (int64_t t = t0; t < t1; ++t) {
        const float * xc = (const float *) ((const char *) a_cur->data + t * a_cur->nb[1]);
        const float * xm = (const float *) ((const char *) a_msg->data + t * a_msg->nb[1]);
        const float * xf = (const float *) ((const char *) a_fgt->data + t * a_fgt->nb[1]);
        const float * xg = (const float *) ((const char *) a_gn->data  + t * a_gn->nb[1]);
        float       * y  = (float *)       ((char *) dst->data         + t * dst->nb[1]);

        int64_t i = 0;
        for (; i + 15 < ne0; i += 16) {
            const __m512 vc = _mm512_loadu_ps(xc + i);
            const __m512 vm = _mm512_loadu_ps(xm + i);
            const __m512 vf = fast_tanh_ps(_mm512_loadu_ps(xf + i));
            const __m512 vg = fast_tanh_ps(_mm512_loadu_ps(xg + i));
            _mm512_storeu_ps(y + i, _mm512_fmadd_ps(vg, vm, _mm512_fnmadd_ps(vf, vc, vc)));
        }
        for (; i < ne0; ++i) {
            const float c = xc[i];
            y[i] = (c - std::tanh(xf[i]) * c) + std::tanh(xg[i]) * xm[i];
        }
    }
}

MODCHIP_AVX512_FN inline void fused_mul_sigmoid_avx512(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int ith, int nth) {
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const int64_t dr = (nrows + nth - 1) / nth;
    const int64_t r0 = dr * ith;
    const int64_t r1 = (r0 + dr < nrows) ? (r0 + dr) : nrows;

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1, rem = r / ne1, i2 = rem % ne2, i3 = rem / ne2;
        const float * xa = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        const float * xb = (const float *) ((const char *) b->data + i1 * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3]);
        float       * y  = (float *)       ((char *) dst->data     + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);

        int64_t i0 = 0;
        for (; i0 + 15 < ne0; i0 += 16) {
            _mm512_storeu_ps(y + i0, _mm512_mul_ps(_mm512_loadu_ps(xa + i0), fast_sigmoid_ps(_mm512_loadu_ps(xb + i0))));
        }
        for (; i0 < ne0; ++i0) y[i0] = xa[i0] / (1.0f + std::exp(-xb[i0]));
    }
}

MODCHIP_AVX512_FN inline void fused_rel_bias_gather_avx512(
        struct ggml_tensor * dst, int ith, int nth) {
    const struct ggml_tensor * bias    = dst->src[0];
    const struct ggml_tensor * rcur    = dst->src[1];
    const struct ggml_tensor * sinks   = dst->src[2];
    const struct ggml_tensor * rel_pos = dst->src[3];

    const int64_t n_kv = dst->ne[0], n_tps = dst->ne[1], n_head = dst->ne[2], n_stream = dst->ne[3];
    const int64_t n_rel = bias->ne[0], n_extent = bias->ne[1];
    const int64_t total_ht = n_head * n_tps * n_stream;
    const int64_t d_ht = (total_ht + nth - 1) / nth;
    const int64_t j0 = d_ht * ith;
    const int64_t j1 = (j0 + d_ht < total_ht) ? (j0 + d_ht) : total_ht;

    for (int64_t j = j0; j < j1; ++j) {
        const int64_t ih = j % n_head, rem = j / n_head, it_s = rem % n_tps, is = rem / n_tps;
        const int64_t tok = it_s + is * n_tps;
        const float   * r_row = (const float *)   ((const char *) rcur->data    + ih * rcur->nb[1] + tok * rcur->nb[2]);
        const float     sink  = ((const float *)  ((const char *) sinks->data   + tok * sinks->nb[1]))[ih];
        const int32_t * rp    = (const int32_t *) ((const char *) rel_pos->data + tok * rel_pos->nb[1]);
        float         * out   = (float *)         ((char *) dst->data           + it_s * dst->nb[1] + ih * dst->nb[2] + is * dst->nb[3]);
        const float neg_sink  = -sink;

        if (n_rel == 16) {
            const __m512  vr        = _mm512_loadu_ps(r_row);
            const __m512  vneg_sink = _mm512_set1_ps(neg_sink);
            const __m512i vextent   = _mm512_set1_epi32((int32_t) n_extent);
            int64_t ikv = 0;
            for (; ikv + 15 < n_kv; ikv += 16) {
                const __m512i vd = _mm512_loadu_si512((const __m512i *) (rp + ikv));
                const __mmask16 oob = _mm512_cmpge_epu32_mask(vd, vextent);
                if (oob == 0xFFFFu) {
                    _mm512_storeu_ps(out + ikv, vneg_sink);
                } else {
                    for (int64_t k = 0; k < 16; ++k) {
                        const int32_t d = rp[ikv + k];
                        if ((uint32_t) d >= (uint32_t) n_extent) {
                            out[ikv + k] = neg_sink;
                        } else {
                            const float * bp = (const float *) ((const char *) bias->data + (int64_t) d * bias->nb[1]);
                            out[ikv + k] = _mm512_reduce_add_ps(_mm512_mul_ps(vr, _mm512_loadu_ps(bp))) - sink;
                        }
                    }
                }
            }
            for (; ikv < n_kv; ++ikv) {
                const int32_t d = rp[ikv];
                if ((uint32_t) d >= (uint32_t) n_extent) {
                    out[ikv] = neg_sink;
                } else {
                    const float * bp = (const float *) ((const char *) bias->data + (int64_t) d * bias->nb[1]);
                    out[ikv] = _mm512_reduce_add_ps(_mm512_mul_ps(vr, _mm512_loadu_ps(bp))) - sink;
                }
            }
        } else {
            for (int64_t ikv = 0; ikv < n_kv; ++ikv) {
                const int32_t d = rp[ikv];
                if ((uint32_t) d >= (uint32_t) n_extent) {
                    out[ikv] = neg_sink;
                } else {
                    const float * bp = (const float *) ((const char *) bias->data + (int64_t) d * bias->nb[1]);
                    float sum = 0.0f;
                    for (int64_t k = 0; k < n_rel; ++k) sum += r_row[k] * bp[k];
                    out[ikv] = sum - sink;
                }
            }
        }
    }
}

MODCHIP_AVX512_FN inline void fused_softcap_unpad_avx512(
        struct ggml_tensor * dst, int ith, int nth, const float cap) {
    const float inv_cap = (cap != 0.0f) ? (1.0f / cap) : 0.0f;
    const struct ggml_tensor * src = dst->src[0];
    const int64_t n_unpad = dst->ne[0], n_out = dst->ne[1];
    const int64_t chunk = (n_unpad + nth - 1) / nth;
    const int64_t c0 = chunk * ith;
    const int64_t c1 = (c0 + chunk < n_unpad) ? (c0 + chunk) : n_unpad;

    const __m512 vcap    = _mm512_set1_ps(cap);
    const __m512 vinvcap = _mm512_set1_ps(inv_cap);
    for (int64_t r = 0; r < n_out; ++r) {
        const float * x = (const float *) ((const char *) src->data + r * src->nb[1]);
        float       * y = (float *)       ((char *) dst->data       + r * dst->nb[1]);
        if (cap != 0.0f) {
            int64_t i = c0;
            for (; i + 15 < c1; i += 16) {
                _mm512_storeu_ps(y + i, _mm512_mul_ps(vcap, fast_tanh_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), vinvcap))));
            }
            for (; i < c1; ++i) y[i] = cap * std::tanh(x[i] * inv_cap);
        } else if (c1 > c0) {
            std::memcpy(y + c0, x + c0, (size_t) (c1 - c0) * sizeof(float));
        }
    }
}

#endif // MODCHIP_INK2_HAS_AVX512_TARGET

#if MODCHIP_INK2_HAS_AVX2_TARGET

MODCHIP_AVX2_INLINE float hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}

MODCHIP_AVX2_INLINE float hmax256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

// modchip: fast_tanh_ps_avx2 returns the series alone when all 8 lanes are below 0.125 (no NaN then), skipping the exp
// and the division; the blend would pick the series in every lane, so the values do not change.
// MODCHIP_INK2_TANH_SERIES=0 off; unset or 1: on for hosts without AVX-512; 2: everywhere.
inline bool tanh_series_enabled() {
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_TANH_SERIES");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v == 2 || (v == 1 && !has_avx512f());
    }();
    return en;
}

// modchip: exp for x <= 0 (the only use: fast_tanh_ps_avx2 and fast_sigmoid_ps_avx2, with -2|x| and -|x|). There the
// clamp at 88, the overflow to inf and the NaN pass-through of the general version never change a lane the callers keep
// (they put x back in the NaN lanes), so they are left out; checked bit for bit on all 2^32 inputs of both callers.
MODCHIP_AVX2_INLINE __m256 fast_exp_nonpos_ps_avx2(__m256 x) {
    const __m256 lo           = _mm256_set1_ps(-87.0f);
    const __m256 mask_nonzero = _mm256_cmp_ps(x, lo, _CMP_GT_OQ);
    const __m256 xc           = _mm256_max_ps(x, lo);

    const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    const __m256 fx = _mm256_round_ps(_mm256_mul_ps(xc, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_hi, xc);
    r = _mm256_fnmadd_ps(fx, ln2_lo, r);

    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(1.0f / 5040.0f), r, _mm256_set1_ps(1.0f / 720.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    const __m256i k = _mm256_cvtps_epi32(fx);
    const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23));
    return _mm256_and_ps(_mm256_mul_ps(p, pow2k), mask_nonzero);
}

MODCHIP_AVX2_INLINE __m256 fast_tanh_ps_avx2(__m256 x) {
    const __m256 m_nan     = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x80000000));
    const __m256 sign      = _mm256_and_ps(x, sign_mask);
    const __m256 ax        = _mm256_andnot_ps(sign_mask, x);
    const __m256 m_small   = _mm256_cmp_ps(ax, _mm256_set1_ps(0.125f), _CMP_LT_OQ);

    const __m256 x2 = _mm256_mul_ps(x, x);
    __m256 ts = _mm256_fmadd_ps(x2, _mm256_set1_ps(-17.0f / 315.0f), _mm256_set1_ps(2.0f / 15.0f));
    ts = _mm256_fmadd_ps(x2, ts, _mm256_set1_ps(-1.0f / 3.0f));
    ts = _mm256_fmadd_ps(_mm256_mul_ps(x, x2), ts, x);
    if (tanh_series_enabled() && _mm256_movemask_ps(m_small) == 0xFF) {
        return ts;
    }

    const __m256 e   = fast_exp_nonpos_ps_avx2(_mm256_mul_ps(_mm256_set1_ps(-2.0f), ax));
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 tb  = _mm256_or_ps(_mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e)), sign);

    return _mm256_blendv_ps(_mm256_blendv_ps(tb, ts, m_small), x, m_nan);
}

MODCHIP_AVX2_INLINE __m256 fast_sigmoid_ps_avx2(__m256 x) {
    const __m256 m_nan     = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x80000000));
    const __m256 ax        = _mm256_andnot_ps(sign_mask, x);
    const __m256 m_neg     = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
    const __m256 e         = fast_exp_nonpos_ps_avx2(_mm256_sub_ps(_mm256_setzero_ps(), ax));
    const __m256 one       = _mm256_set1_ps(1.0f);
    const __m256 inv       = _mm256_div_ps(one, _mm256_add_ps(one, e));
    const __m256 res       = _mm256_blendv_ps(inv, _mm256_mul_ps(e, inv), m_neg);
    return _mm256_blendv_ps(res, x, m_nan);
}

MODCHIP_AVX2_INLINE float fast_tanh_scalar_avx2(float x) {
    return _mm256_cvtss_f32(fast_tanh_ps_avx2(_mm256_set1_ps(x)));
}

MODCHIP_AVX2_INLINE float fast_sigmoid_scalar_avx2(float x) {
    return _mm256_cvtss_f32(fast_sigmoid_ps_avx2(_mm256_set1_ps(x)));
}

MODCHIP_AVX2_FN inline void fused_situ_avx2_rows(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int64_t r0, int64_t r1, const SituParams p) {
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2];
    const bool has_lb = (p.lb > 0.0f);

    const __m256 vbeta    = _mm256_set1_ps(p.beta);
    const __m256 vinvbeta = _mm256_set1_ps(p.inv_beta);
    const __m256 vlb      = _mm256_set1_ps(p.lb);
    const __m256 vinvlb   = _mm256_set1_ps(p.inv_lb);

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1  = r % ne1;
        const int64_t rem = r / ne1;
        const int64_t i2  = rem % ne2;
        const int64_t i3  = rem / ne2;

        const float * ga = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        const float * up = (const float *) ((const char *) b->data + i1 * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3]);
        float       * dy = (float *)       ((char *) dst->data     + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);

        int64_t i0 = 0;
        if (has_lb) {
            for (; i0 + 7 < ne0; i0 += 8) {
                const __m256 vg  = _mm256_loadu_ps(ga + i0);
                const __m256 vu  = _mm256_loadu_ps(up + i0);
                const __m256 act = _mm256_mul_ps(_mm256_mul_ps(vbeta, fast_tanh_ps_avx2(_mm256_mul_ps(vg, vinvbeta))), fast_sigmoid_ps_avx2(vg));
                const __m256 us  = _mm256_mul_ps(vlb, fast_tanh_ps_avx2(_mm256_mul_ps(vu, vinvlb)));
                _mm256_storeu_ps(dy + i0, _mm256_mul_ps(act, us));
            }
            for (; i0 < ne0; ++i0) {
                const float g = ga[i0], u = up[i0];
                dy[i0] = (p.beta * std::tanh(g * p.inv_beta)) / (1.0f + std::exp(-g)) * (p.lb * std::tanh(u * p.inv_lb));
            }
        } else {
            for (; i0 + 7 < ne0; i0 += 8) {
                const __m256 vg  = _mm256_loadu_ps(ga + i0);
                const __m256 vu  = _mm256_loadu_ps(up + i0);
                const __m256 act = _mm256_mul_ps(_mm256_mul_ps(vbeta, fast_tanh_ps_avx2(_mm256_mul_ps(vg, vinvbeta))), fast_sigmoid_ps_avx2(vg));
                _mm256_storeu_ps(dy + i0, _mm256_mul_ps(act, vu));
            }
            for (; i0 < ne0; ++i0) {
                const float g = ga[i0];
                dy[i0] = (p.beta * std::tanh(g * p.inv_beta)) / (1.0f + std::exp(-g)) * up[i0];
            }
        }
    }
}

inline void fused_situ_avx2(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int ith, int nth, const SituParams p) {
    dyn_rows_run(dst, ith, nth, dst->ne[1] * dst->ne[2] * dst->ne[3], [&](int64_t q0, int64_t q1) {
        fused_situ_avx2_rows(dst, a, b, q0, q1, p);
    });
}

MODCHIP_AVX2_FN inline void fused_clip_avx2_rows(
        struct ggml_tensor * dst, int64_t q0, int64_t q1, const ClipParams p) {
    const struct ggml_tensor * a     = dst->src[0];
    const struct ggml_tensor * scale = (p.scale_idx >= 0) ? dst->src[p.scale_idx] : nullptr;
    const struct ggml_tensor * tau   = (p.tau_idx   >= 0) ? dst->src[p.tau_idx]   : nullptr;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2];
    const int64_t r0 = q0, r1 = q1;

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1  = r % ne1;
        const int64_t rem = r / ne1;
        const int64_t i2  = rem % ne2;
        const int64_t i3  = rem / ne2;

        const float * x = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        float       * y = (float *)       ((char *) dst->data     + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);

        float sum_sq = 0.0f;
        if (scale) {
            const int64_t b1 = i1 % scale->ne[1], b2 = i2 % scale->ne[2], b3 = i3 % scale->ne[3];
            const float * s = (const float *) ((const char *) scale->data + b1 * scale->nb[1] + b2 * scale->nb[2] + b3 * scale->nb[3]);
            int64_t i0 = 0;
            __m256 vacc0 = _mm256_setzero_ps(), vacc1 = _mm256_setzero_ps();
            for (; i0 + 15 < ne0; i0 += 16) {
                const __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(x + i0 + 0), _mm256_loadu_ps(s + i0 + 0));
                const __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(x + i0 + 8), _mm256_loadu_ps(s + i0 + 8));
                _mm256_storeu_ps(y + i0 + 0, v0);
                _mm256_storeu_ps(y + i0 + 8, v1);
                vacc0 = _mm256_fmadd_ps(v0, v0, vacc0);
                vacc1 = _mm256_fmadd_ps(v1, v1, vacc1);
            }
            for (; i0 + 7 < ne0; i0 += 8) {
                const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i0), _mm256_loadu_ps(s + i0));
                _mm256_storeu_ps(y + i0, v);
                vacc0 = _mm256_fmadd_ps(v, v, vacc0);
            }
            sum_sq = hsum256_ps(_mm256_add_ps(vacc0, vacc1));
            for (; i0 < ne0; ++i0) {
                const float v = x[i0] * s[i0];
                y[i0] = v;
                sum_sq += v * v;
            }
        } else {
            int64_t i0 = 0;
            __m256 vacc0 = _mm256_setzero_ps(), vacc1 = _mm256_setzero_ps();
            for (; i0 + 15 < ne0; i0 += 16) {
                const __m256 v0 = _mm256_loadu_ps(x + i0 + 0);
                const __m256 v1 = _mm256_loadu_ps(x + i0 + 8);
                vacc0 = _mm256_fmadd_ps(v0, v0, vacc0);
                vacc1 = _mm256_fmadd_ps(v1, v1, vacc1);
            }
            for (; i0 + 7 < ne0; i0 += 8) {
                const __m256 v = _mm256_loadu_ps(x + i0);
                vacc0 = _mm256_fmadd_ps(v, v, vacc0);
            }
            sum_sq = hsum256_ps(_mm256_add_ps(vacc0, vacc1));
            for (; i0 < ne0; ++i0) {
                sum_sq += x[i0] * x[i0];
            }
        }

        const float norm = std::sqrt(sum_sq) + 1e-6f;
        float factor = p.threshold / norm;
        if (factor > 1.0f) factor = 1.0f;
        if (factor < 0.0f) factor = 0.0f;

        if (tau) {
            const int64_t t2 = i2 % tau->ne[2];
            factor *= *((const float *) ((const char *) tau->data + t2 * tau->nb[2]));
        }

        const __m256 vf = _mm256_set1_ps(factor);
        if (scale) {
            if (factor != 1.0f) {
                int64_t i0 = 0;
                for (; i0 + 7 < ne0; i0 += 8) {
                    _mm256_storeu_ps(y + i0, _mm256_mul_ps(_mm256_loadu_ps(y + i0), vf));
                }
                for (; i0 < ne0; ++i0) y[i0] *= factor;
            }
        } else if (factor == 1.0f && y == x) {
            // in place: x*1 == x, the row stays as it is
        } else {
            int64_t i0 = 0;
            for (; i0 + 7 < ne0; i0 += 8) {
                _mm256_storeu_ps(y + i0, _mm256_mul_ps(_mm256_loadu_ps(x + i0), vf));
            }
            for (; i0 < ne0; ++i0) y[i0] = x[i0] * factor;
        }
    }
}

inline void fused_clip_avx2(
        struct ggml_tensor * dst, int ith, int nth, const ClipParams p) {
    dyn_rows_run(dst, ith, nth, dst->ne[1] * dst->ne[2] * dst->ne[3], [&](int64_t q0, int64_t q1) {
        fused_clip_avx2_rows(dst, q0, q1, p);
    });
}

MODCHIP_AVX2_FN inline void fused_mix_avx2_rows(
        struct ggml_tensor * dst, int64_t q0, int64_t q1, const MixParams p) {
    const struct ggml_tensor * query = dst->src[0];
    const int M = p.n_states;
    const int64_t n_embd = dst->ne[0], n_q = dst->ne[1];
    const float inv_n_embd = 1.0f / (float) n_embd;

    const int64_t t0 = q0, t1 = q1;

    const float * q_ptrs[8];
    for (int64_t q = 0; q < n_q; ++q) {
        q_ptrs[q] = (const float *) ((const char *) query->data + q * query->nb[1]);
    }

    for (int64_t t = t0; t < t1; ++t) {
        const float * s_ptrs[GGML_MAX_SRC];
        float rms_inv[GGML_MAX_SRC];
        float scores[8][GGML_MAX_SRC];

        for (int m = 0; m < M; ++m) {
            const struct ggml_tensor * st = dst->src[1 + m];
            const float * sp = (const float *) ((const char *) st->data + t * st->nb[1]);
            s_ptrs[m] = sp;

            float sum_sq = 0.0f;
            float dots[8] = { 0.0f };
            int64_t i = 0;
            __m256 vsq = _mm256_setzero_ps();
            if (n_q == 1) {
                __m256 vd0 = _mm256_setzero_ps();
                const float * q0 = q_ptrs[0];
                for (; i + 7 < n_embd; i += 8) {
                    const __m256 vs = _mm256_loadu_ps(sp + i);
                    vsq = _mm256_fmadd_ps(vs, vs, vsq);
                    vd0 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(q0 + i), vd0);
                }
                sum_sq  = hsum256_ps(vsq);
                dots[0] = hsum256_ps(vd0);
            } else if (n_q == 3) {
                __m256 vd0 = _mm256_setzero_ps(), vd1 = _mm256_setzero_ps(), vd2 = _mm256_setzero_ps();
                const float * q0 = q_ptrs[0], * q1 = q_ptrs[1], * q2 = q_ptrs[2];
                for (; i + 7 < n_embd; i += 8) {
                    const __m256 vs = _mm256_loadu_ps(sp + i);
                    vsq = _mm256_fmadd_ps(vs, vs, vsq);
                    vd0 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(q0 + i), vd0);
                    vd1 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(q1 + i), vd1);
                    vd2 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(q2 + i), vd2);
                }
                sum_sq  = hsum256_ps(vsq);
                dots[0] = hsum256_ps(vd0);
                dots[1] = hsum256_ps(vd1);
                dots[2] = hsum256_ps(vd2);
            } else if (n_q == 4) {
                __m256 vd0 = _mm256_setzero_ps(), vd1 = _mm256_setzero_ps(), vd2 = _mm256_setzero_ps(), vd3 = _mm256_setzero_ps();
                const float * q0 = q_ptrs[0], * q1 = q_ptrs[1], * q2 = q_ptrs[2], * q3 = q_ptrs[3];
                for (; i + 7 < n_embd; i += 8) {
                    const __m256 vs = _mm256_loadu_ps(sp + i);
                    vsq = _mm256_fmadd_ps(vs, vs, vsq);
                    vd0 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(q0 + i), vd0);
                    vd1 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(q1 + i), vd1);
                    vd2 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(q2 + i), vd2);
                    vd3 = _mm256_fmadd_ps(vs, _mm256_loadu_ps(q3 + i), vd3);
                }
                sum_sq  = hsum256_ps(vsq);
                dots[0] = hsum256_ps(vd0);
                dots[1] = hsum256_ps(vd1);
                dots[2] = hsum256_ps(vd2);
                dots[3] = hsum256_ps(vd3);
            } else {
                for (; i + 7 < n_embd; i += 8) {
                    const __m256 vs = _mm256_loadu_ps(sp + i);
                    vsq = _mm256_fmadd_ps(vs, vs, vsq);
                }
                sum_sq = hsum256_ps(vsq);
                for (; i < n_embd; ++i) {
                    const float v = sp[i];
                    sum_sq += v * v;
                }
                for (int64_t q = 0; q < n_q; ++q) {
                    __m256 vdq = _mm256_setzero_ps();
                    const float * qp = q_ptrs[q];
                    int64_t j = 0;
                    for (; j + 7 < n_embd; j += 8) vdq = _mm256_fmadd_ps(_mm256_loadu_ps(sp + j), _mm256_loadu_ps(qp + j), vdq);
                    dots[q] = hsum256_ps(vdq);
                    for (; j < n_embd; ++j) dots[q] += sp[j] * qp[j];
                }
                i = n_embd;
            }
            for (; i < n_embd; ++i) {
                const float v = sp[i];
                sum_sq += v * v;
                for (int64_t q = 0; q < n_q; ++q) dots[q] += v * q_ptrs[q][i];
            }

            const float ri = 1.0f / std::sqrt(sum_sq * inv_n_embd + 1e-6f);
            rms_inv[m] = ri;
            const float sc = ri * p.inv_sqrt_d;
            for (int64_t q = 0; q < n_q; ++q) scores[q][m] = dots[q] * sc;
        }

        float eff_w[8][GGML_MAX_SRC];
        for (int64_t q = 0; q < n_q; ++q) {
            float smax = scores[q][0];
            for (int m = 1; m < M; ++m) if (scores[q][m] > smax) smax = scores[q][m];
            float ssum = 0.0f, exps[GGML_MAX_SRC];
            for (int m = 0; m < M; ++m) {
                exps[m] = std::exp(scores[q][m] - smax);
                ssum += exps[m];
            }
            const float inv_ssum = 1.0f / ssum;
            for (int m = 0; m < M; ++m) eff_w[q][m] = (exps[m] * inv_ssum) * rms_inv[m];
        }

        for (int64_t q = 0; q < n_q; ++q) {
            float * out = (float *) ((char *) dst->data + q * dst->nb[1] + t * dst->nb[2]);
            int64_t i = 0;
            __m256 vw[GGML_MAX_SRC];
            for (int m = 0; m < M; ++m) vw[m] = _mm256_set1_ps(eff_w[q][m]);
            for (; i + 7 < n_embd; i += 8) {
                __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(s_ptrs[0] + i), vw[0]);
                for (int m = 1; m < M; ++m) {
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(s_ptrs[m] + i), vw[m], acc);
                }
                _mm256_storeu_ps(out + i, acc);
            }
            for (; i < n_embd; ++i) {
                float acc = s_ptrs[0][i] * eff_w[q][0];
                for (int m = 1; m < M; ++m) acc += s_ptrs[m][i] * eff_w[q][m];
                out[i] = acc;
            }
        }
    }
}

inline void fused_mix_avx2(
        struct ggml_tensor * dst, int ith, int nth, const MixParams p) {
    dyn_rows_run(dst, ith, nth, dst->ne[2], [&](int64_t q0, int64_t q1) {
        fused_mix_avx2_rows(dst, q0, q1, p);
    });
}

// [rms_norm(xa); rms_norm(xb)] of one token into y0, y1 (n_embd floats each)
MODCHIP_AVX2_INLINE void dual_rms_row_avx2(const float * xa, const float * xb, float * y0, float * y1, int64_t n_embd,
                                           float inv_n) {
    {
        __m256 va = _mm256_setzero_ps(), vb = _mm256_setzero_ps();
        int64_t i = 0;
        for (; i + 7 < n_embd; i += 8) {
            const __m256 sa = _mm256_loadu_ps(xa + i);
            const __m256 sb = _mm256_loadu_ps(xb + i);
            va = _mm256_fmadd_ps(sa, sa, va);
            vb = _mm256_fmadd_ps(sb, sb, vb);
        }
        float sqa = hsum256_ps(va);
        float sqb = hsum256_ps(vb);
        for (; i < n_embd; ++i) { sqa += xa[i] * xa[i]; sqb += xb[i] * xb[i]; }

        const float ra = 1.0f / std::sqrt(sqa * inv_n + 1e-6f);
        const float rb = 1.0f / std::sqrt(sqb * inv_n + 1e-6f);
        const __m256 vra = _mm256_set1_ps(ra), vrb = _mm256_set1_ps(rb);
        i = 0;
        for (; i + 7 < n_embd; i += 8) {
            _mm256_storeu_ps(y0 + i, _mm256_mul_ps(_mm256_loadu_ps(xa + i), vra));
            _mm256_storeu_ps(y1 + i, _mm256_mul_ps(_mm256_loadu_ps(xb + i), vrb));
        }
        for (; i < n_embd; ++i) { y0[i] = xa[i] * ra; y1[i] = xb[i] * rb; }
    }
}

MODCHIP_AVX2_FN inline void fused_dual_rms_concat_avx2_rows(
        struct ggml_tensor * dst, int64_t q0, int64_t q1) {
    const struct ggml_tensor * a = dst->src[0];
    const struct ggml_tensor * b = dst->src[1];
    const int64_t n_embd = a->ne[0];
    const float inv_n = 1.0f / (float) n_embd;
    for (int64_t t = q0; t < q1; ++t) {
        const float * xa = (const float *) ((const char *) a->data + t * a->nb[1]);
        const float * xb = (const float *) ((const char *) b->data + t * b->nb[1]);
        float       * y0 = (float *)       ((char *) dst->data     + t * dst->nb[1]);
        dual_rms_row_avx2(xa, xb, y0, y0 + n_embd, n_embd, inv_n);
    }
}

inline void fused_dual_rms_concat_avx2(
        struct ggml_tensor * dst, int ith, int nth) {
    dyn_rows_run(dst, ith, nth, dst->ne[1], [&](int64_t q0, int64_t q1) {
        fused_dual_rms_concat_avx2_rows(dst, q0, q1);
    });
}

MODCHIP_AVX2_FN inline void fused_control_mix_avx2_rows(
        struct ggml_tensor * dst, int64_t q0, int64_t q1) {
    const struct ggml_tensor * a_cur = dst->src[0];
    const struct ggml_tensor * a_msg = dst->src[1];
    const struct ggml_tensor * a_fgt = dst->src[2];
    const struct ggml_tensor * a_gn  = dst->src[3];
    const int64_t ne0 = dst->ne[0];
    const int64_t t0 = q0, t1 = q1;

    for (int64_t t = t0; t < t1; ++t) {
        const float * xc = (const float *) ((const char *) a_cur->data + t * a_cur->nb[1]);
        const float * xm = (const float *) ((const char *) a_msg->data + t * a_msg->nb[1]);
        const float * xf = (const float *) ((const char *) a_fgt->data + t * a_fgt->nb[1]);
        const float * xg = (const float *) ((const char *) a_gn->data  + t * a_gn->nb[1]);
        float       * y  = (float *)       ((char *) dst->data         + t * dst->nb[1]);

        int64_t i = 0;
        for (; i + 7 < ne0; i += 8) {
            const __m256 vc = _mm256_loadu_ps(xc + i);
            const __m256 vm = _mm256_loadu_ps(xm + i);
            const __m256 vf = fast_tanh_ps_avx2(_mm256_loadu_ps(xf + i));
            const __m256 vg = fast_tanh_ps_avx2(_mm256_loadu_ps(xg + i));
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(vg, vm, _mm256_fnmadd_ps(vf, vc, vc)));
        }
        for (; i < ne0; ++i) {
            const float c = xc[i];
            y[i] = (c - std::tanh(xf[i]) * c) + std::tanh(xg[i]) * xm[i];
        }
    }
}

inline void fused_control_mix_avx2(
        struct ggml_tensor * dst, int ith, int nth) {
    dyn_rows_run(dst, ith, nth, dst->ne[1], [&](int64_t q0, int64_t q1) {
        fused_control_mix_avx2_rows(dst, q0, q1);
    });
}

MODCHIP_AVX2_FN inline void fused_mul_sigmoid_avx2_rows(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int64_t q0, int64_t q1) {
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2];
    const int64_t r0 = q0, r1 = q1;

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1, rem = r / ne1, i2 = rem % ne2, i3 = rem / ne2;
        const float * xa = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        const float * xb = (const float *) ((const char *) b->data + i1 * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3]);
        float       * y  = (float *)       ((char *) dst->data     + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);

        int64_t i0 = 0;
        for (; i0 + 7 < ne0; i0 += 8) {
            _mm256_storeu_ps(y + i0, _mm256_mul_ps(_mm256_loadu_ps(xa + i0), fast_sigmoid_ps_avx2(_mm256_loadu_ps(xb + i0))));
        }
        for (; i0 < ne0; ++i0) y[i0] = xa[i0] / (1.0f + std::exp(-xb[i0]));
    }
}

inline void fused_mul_sigmoid_avx2(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int ith, int nth) {
    dyn_rows_run(dst, ith, nth, dst->ne[1] * dst->ne[2] * dst->ne[3], [&](int64_t q0, int64_t q1) {
        fused_mul_sigmoid_avx2_rows(dst, a, b, q0, q1);
    });
}

MODCHIP_AVX2_FN inline void fused_rel_bias_gather_avx2(
        struct ggml_tensor * dst, int ith, int nth) {
    const struct ggml_tensor * bias    = dst->src[0];
    const struct ggml_tensor * rcur    = dst->src[1];
    const struct ggml_tensor * sinks   = dst->src[2];
    const struct ggml_tensor * rel_pos = dst->src[3];

    const int64_t n_kv = dst->ne[0], n_tps = dst->ne[1], n_head = dst->ne[2], n_stream = dst->ne[3];
    const int64_t n_rel = bias->ne[0], n_extent = bias->ne[1];
    const int64_t total_ht = n_head * n_tps * n_stream;
    const int64_t d_ht = (total_ht + nth - 1) / nth;
    const int64_t j0 = d_ht * ith;
    const int64_t j1 = (j0 + d_ht < total_ht) ? (j0 + d_ht) : total_ht;

    for (int64_t j = j0; j < j1; ++j) {
        const int64_t ih = j % n_head, rem = j / n_head, it_s = rem % n_tps, is = rem / n_tps;
        const int64_t tok = it_s + is * n_tps;
        const float   * r_row = (const float *)   ((const char *) rcur->data    + ih * rcur->nb[1] + tok * rcur->nb[2]);
        const float     sink  = ((const float *)  ((const char *) sinks->data   + tok * sinks->nb[1]))[ih];
        const int32_t * rp    = (const int32_t *) ((const char *) rel_pos->data + tok * rel_pos->nb[1]);
        float         * out   = (float *)         ((char *) dst->data           + it_s * dst->nb[1] + ih * dst->nb[2] + is * dst->nb[3]);
        const float neg_sink  = -sink;

        if (n_rel == 16) {
            const __m256 vr0 = _mm256_loadu_ps(r_row + 0);
            const __m256 vr1 = _mm256_loadu_ps(r_row + 8);
            const __m256 vneg_sink = _mm256_set1_ps(neg_sink);
            int64_t ikv = 0;
            for (; ikv + 7 < n_kv; ikv += 8) {
                bool all_oob = true;
                for (int k = 0; k < 8; ++k) {
                    if ((uint32_t) rp[ikv + k] < (uint32_t) n_extent) {
                        all_oob = false;
                        break;
                    }
                }
                if (all_oob) {
                    _mm256_storeu_ps(out + ikv, vneg_sink);
                } else {
                    for (int k = 0; k < 8; ++k) {
                        const int32_t d = rp[ikv + k];
                        if ((uint32_t) d >= (uint32_t) n_extent) {
                            out[ikv + k] = neg_sink;
                        } else {
                            const float * bp = (const float *) ((const char *) bias->data + (int64_t) d * bias->nb[1]);
                            const __m256 acc = _mm256_fmadd_ps(vr1, _mm256_loadu_ps(bp + 8), _mm256_mul_ps(vr0, _mm256_loadu_ps(bp + 0)));
                            out[ikv + k] = hsum256_ps(acc) - sink;
                        }
                    }
                }
            }
            for (; ikv < n_kv; ++ikv) {
                const int32_t d = rp[ikv];
                if ((uint32_t) d >= (uint32_t) n_extent) {
                    out[ikv] = neg_sink;
                } else {
                    const float * bp = (const float *) ((const char *) bias->data + (int64_t) d * bias->nb[1]);
                    const __m256 acc = _mm256_fmadd_ps(vr1, _mm256_loadu_ps(bp + 8), _mm256_mul_ps(vr0, _mm256_loadu_ps(bp + 0)));
                    out[ikv] = hsum256_ps(acc) - sink;
                }
            }
        } else {
            for (int64_t ikv = 0; ikv < n_kv; ++ikv) {
                const int32_t d = rp[ikv];
                if ((uint32_t) d >= (uint32_t) n_extent) {
                    out[ikv] = neg_sink;
                } else {
                    const float * bp = (const float *) ((const char *) bias->data + (int64_t) d * bias->nb[1]);
                    float sum = 0.0f;
                    for (int64_t k = 0; k < n_rel; ++k) sum += r_row[k] * bp[k];
                    out[ikv] = sum - sink;
                }
            }
        }
    }
}

MODCHIP_AVX2_FN inline void fused_softcap_unpad_avx2(
        struct ggml_tensor * dst, int ith, int nth, const float cap) {
    const float inv_cap = (cap != 0.0f) ? (1.0f / cap) : 0.0f;
    const struct ggml_tensor * src = dst->src[0];
    const int64_t n_unpad = dst->ne[0], n_out = dst->ne[1];
    const int64_t chunk = (n_unpad + nth - 1) / nth;
    const int64_t c0 = chunk * ith;
    const int64_t c1 = (c0 + chunk < n_unpad) ? (c0 + chunk) : n_unpad;

    const __m256 vcap    = _mm256_set1_ps(cap);
    const __m256 vinvcap = _mm256_set1_ps(inv_cap);
    for (int64_t r = 0; r < n_out; ++r) {
        const float * x = (const float *) ((const char *) src->data + r * src->nb[1]);
        float       * y = (float *)       ((char *) dst->data       + r * dst->nb[1]);
        if (cap != 0.0f) {
            int64_t i = c0;
            for (; i + 7 < c1; i += 8) {
                _mm256_storeu_ps(y + i, _mm256_mul_ps(vcap, fast_tanh_ps_avx2(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinvcap))));
            }
            for (; i < c1; ++i) y[i] = cap * std::tanh(x[i] * inv_cap);
        } else if (c1 > c0) {
            std::memcpy(y + c0, x + c0, (size_t) (c1 - c0) * sizeof(float));
        }
    }
}

#endif // MODCHIP_INK2_HAS_AVX2_TARGET

// =============================================================================
// Public GGML Custom Op Callbacks (auto-dispatch AVX-512 vs portable scalar)
// =============================================================================

inline void fused_situ_op(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int ith, int nth, void * userdata) {
    const SituParams p = *static_cast<const SituParams *>(userdata);
#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512f()) {
        fused_situ_avx512(dst, a, b, ith, nth, p);
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
    if (has_avx2_fma()) {
        fused_situ_avx2(dst, a, b, ith, nth, p);
        return;
    }
#endif
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const int64_t dr = (nrows + nth - 1) / nth;
    const int64_t r0 = dr * ith, r1 = (r0 + dr < nrows) ? (r0 + dr) : nrows;
    const bool has_lb = (p.lb > 0.0f);
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1, rem = r / ne1, i2 = rem % ne2, i3 = rem / ne2;
        const float * ga = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        const float * up = (const float *) ((const char *) b->data + i1 * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3]);
        float       * dy = (float *)       ((char *) dst->data     + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        for (int64_t i0 = 0; i0 < ne0; ++i0) {
            const float g = ga[i0];
            const float act = (p.beta * std::tanh(g * p.inv_beta)) / (1.0f + std::exp(-g));
            dy[i0] = has_lb ? (act * (p.lb * std::tanh(up[i0] * p.inv_lb))) : (act * up[i0]);
        }
    }
}

inline void fused_clip_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ClipParams p = *static_cast<const ClipParams *>(userdata);
#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512f()) {
        fused_clip_avx512(dst, ith, nth, p);
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
    if (has_avx2_fma()) {
        fused_clip_avx2(dst, ith, nth, p);
        return;
    }
#endif
    const struct ggml_tensor * a     = dst->src[0];
    const struct ggml_tensor * scale = (p.scale_idx >= 0) ? dst->src[p.scale_idx] : nullptr;
    const struct ggml_tensor * tau   = (p.tau_idx   >= 0) ? dst->src[p.tau_idx]   : nullptr;
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const int64_t dr = (nrows + nth - 1) / nth;
    const int64_t r0 = dr * ith, r1 = (r0 + dr < nrows) ? (r0 + dr) : nrows;
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1, rem = r / ne1, i2 = rem % ne2, i3 = rem / ne2;
        const float * x = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        float       * y = (float *)       ((char *) dst->data     + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        float sum_sq = 0.0f;
        if (scale) {
            const float * s = (const float *) ((const char *) scale->data + (i1 % scale->ne[1]) * scale->nb[1] + (i2 % scale->ne[2]) * scale->nb[2] + (i3 % scale->ne[3]) * scale->nb[3]);
            for (int64_t i0 = 0; i0 < ne0; ++i0) { const float v = x[i0] * s[i0]; y[i0] = v; sum_sq += v * v; }
        } else {
            for (int64_t i0 = 0; i0 < ne0; ++i0) sum_sq += x[i0] * x[i0];
        }
        float factor = p.threshold / (std::sqrt(sum_sq) + 1e-6f);
        if (factor > 1.0f) factor = 1.0f;
        if (factor < 0.0f) factor = 0.0f;
        if (tau) factor *= *((const float *) ((const char *) tau->data + (i2 % tau->ne[2]) * tau->nb[2]));
        if (scale) { for (int64_t i0 = 0; i0 < ne0; ++i0) y[i0] *= factor; }
        else       { for (int64_t i0 = 0; i0 < ne0; ++i0) y[i0] = x[i0] * factor; }
    }
}

inline void fused_mix_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const MixParams p = *static_cast<const MixParams *>(userdata);
#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512f()) {
        fused_mix_avx512(dst, ith, nth, p);
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
    if (has_avx2_fma()) {
        fused_mix_avx2(dst, ith, nth, p);
        return;
    }
#endif
    const struct ggml_tensor * query = dst->src[0];
    const int M = p.n_states;
    const int64_t n_embd = dst->ne[0], n_q = dst->ne[1], n_tokens = dst->ne[2];
    const float inv_n_embd = 1.0f / (float) n_embd;
    const int64_t dt = (n_tokens + nth - 1) / nth;
    const int64_t t0 = dt * ith, t1 = (t0 + dt < n_tokens) ? (t0 + dt) : n_tokens;
    const float * q_ptrs[8];
    for (int64_t q = 0; q < n_q; ++q) q_ptrs[q] = (const float *) ((const char *) query->data + q * query->nb[1]);
    for (int64_t t = t0; t < t1; ++t) {
        const float * s_ptrs[GGML_MAX_SRC];
        float rms_inv[GGML_MAX_SRC], scores[8][GGML_MAX_SRC], eff_w[8][GGML_MAX_SRC];
        for (int m = 0; m < M; ++m) {
            const struct ggml_tensor * st = dst->src[1 + m];
            const float * sp = (const float *) ((const char *) st->data + t * st->nb[1]);
            s_ptrs[m] = sp;
            float sum_sq = 0.0f, dots[8] = {0.0f};
            for (int64_t i = 0; i < n_embd; ++i) {
                const float v = sp[i]; sum_sq += v * v;
                for (int64_t q = 0; q < n_q; ++q) dots[q] += v * q_ptrs[q][i];
            }
            rms_inv[m] = 1.0f / std::sqrt(sum_sq * inv_n_embd + 1e-6f);
            for (int64_t q = 0; q < n_q; ++q) scores[q][m] = dots[q] * rms_inv[m] * p.inv_sqrt_d;
        }
        for (int64_t q = 0; q < n_q; ++q) {
            float smax = scores[q][0]; for (int m = 1; m < M; ++m) if (scores[q][m] > smax) smax = scores[q][m];
            float ssum = 0.0f, exps[GGML_MAX_SRC];
            for (int m = 0; m < M; ++m) { exps[m] = std::exp(scores[q][m] - smax); ssum += exps[m]; }
            for (int m = 0; m < M; ++m) eff_w[q][m] = (exps[m] / ssum) * rms_inv[m];
            float * out = (float *) ((char *) dst->data + q * dst->nb[1] + t * dst->nb[2]);
            for (int64_t i = 0; i < n_embd; ++i) {
                float acc = s_ptrs[0][i] * eff_w[q][0];
                for (int m = 1; m < M; ++m) acc += s_ptrs[m][i] * eff_w[q][m];
                out[i] = acc;
            }
        }
    }
}

#if MODCHIP_INK2_HAS_AVX2_TARGET
MODCHIP_AVX2_FN inline void fused_convolve_avx2_rows(
        struct ggml_tensor * dst, int64_t q0, int64_t q1, const ConvParams & p) {
    const struct ggml_tensor * cur     = dst->src[0];
    const struct ggml_tensor * x       = dst->src[1];
    const struct ggml_tensor * weight  = dst->src[2];
    const struct ggml_tensor * dynamic = p.has_dynamic ? dst->src[3] : nullptr;

    const int64_t n_channels   = dst->ne[0];
    const int64_t n_conv       = p.n_conv;
    const int64_t n_seq_tokens = p.n_seq_tokens;
    const float   inv_sqrt     = p.inv_sqrt;

    const int64_t n_heads  = dynamic ? (dynamic->ne[0] / n_conv) : 0;
    const int64_t head_dim = dynamic ? (n_channels / n_heads) : 1;

    const int64_t t0 = q0, t1 = q1;

    const size_t x_nb1 = x->nb[1];
    const size_t w_nb1 = weight->nb[1];
    const char * w_base = (const char *) weight->data;
    const __m256 v_inv8 = _mm256_set1_ps(inv_sqrt);
    const __m128 v_inv4 = _mm_set1_ps(inv_sqrt);

    for (int64_t tok = t0; tok < t1; ++tok) {
        const int64_t is = tok / n_seq_tokens;
        const int64_t it = tok % n_seq_tokens;

        const float * cur_row = (const float *) ((const char *) cur->data + tok * cur->nb[1]);
        float       * dst_row = (float *)       ((char *) dst->data       + tok * dst->nb[1]);
        const char  * x_seq   = (const char *) x->data + is * x->nb[2];
        const float * dyn_row = dynamic ? (const float *) ((const char *) dynamic->data + tok * dynamic->nb[1]) : nullptr;

        if (n_conv == 4) {
            if (!dynamic) {
                int64_t ic = 0;
                if (x_nb1 == 16 && w_nb1 == 16) {
                    const float * xp_base = (const float *) x_seq + it;
                    const float * wp_base = (const float *) w_base;
                    for (; ic + 7 < n_channels; ic += 8) {
                        const float * xp = xp_base + ic * 4;
                        const float * wp = wp_base + ic * 4;
                        const __m256 p01 = _mm256_mul_ps(_mm256_loadu_ps(xp +  0), _mm256_loadu_ps(wp +  0));
                        const __m256 p23 = _mm256_mul_ps(_mm256_loadu_ps(xp +  8), _mm256_loadu_ps(wp +  8));
                        const __m256 p45 = _mm256_mul_ps(_mm256_loadu_ps(xp + 16), _mm256_loadu_ps(wp + 16));
                        const __m256 p67 = _mm256_mul_ps(_mm256_loadu_ps(xp + 24), _mm256_loadu_ps(wp + 24));
                        const __m256 sA  = _mm256_hadd_ps(p01, p23);
                        const __m256 sB  = _mm256_hadd_ps(p45, p67);
                        const __m128 ev  = _mm_hadd_ps(_mm256_castps256_ps128(sA), _mm256_castps256_ps128(sB));
                        const __m128 od  = _mm_hadd_ps(_mm256_extractf128_ps(sA, 1), _mm256_extractf128_ps(sB, 1));
                        const __m256 out8 = _mm256_set_m128(_mm_unpackhi_ps(ev, od), _mm_unpacklo_ps(ev, od));
                        _mm256_storeu_ps(dst_row + ic, _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(cur_row + ic), out8), v_inv8));
                    }
                }
                for (; ic + 3 < n_channels; ic += 4) {
                    const float * x0 = (const float *) (x_seq + (ic + 0) * x_nb1) + it;
                    const float * x1 = (const float *) (x_seq + (ic + 1) * x_nb1) + it;
                    const float * x2 = (const float *) (x_seq + (ic + 2) * x_nb1) + it;
                    const float * x3 = (const float *) (x_seq + (ic + 3) * x_nb1) + it;
                    const float * w0 = (const float *) (w_base + (ic + 0) * w_nb1);
                    const float * w1 = (const float *) (w_base + (ic + 1) * w_nb1);
                    const float * w2 = (const float *) (w_base + (ic + 2) * w_nb1);
                    const float * w3 = (const float *) (w_base + (ic + 3) * w_nb1);
                    const __m128 p0 = _mm_mul_ps(_mm_loadu_ps(x0), _mm_loadu_ps(w0));
                    const __m128 p1 = _mm_mul_ps(_mm_loadu_ps(x1), _mm_loadu_ps(w1));
                    const __m128 p2 = _mm_mul_ps(_mm_loadu_ps(x2), _mm_loadu_ps(w2));
                    const __m128 p3 = _mm_mul_ps(_mm_loadu_ps(x3), _mm_loadu_ps(w3));
                    const __m128 out4 = _mm_hadd_ps(_mm_hadd_ps(p0, p1), _mm_hadd_ps(p2, p3));
                    _mm_storeu_ps(dst_row + ic, _mm_mul_ps(_mm_add_ps(_mm_loadu_ps(cur_row + ic), out4), v_inv4));
                }
                for (; ic < n_channels; ++ic) {
                    const float * xp = (const float *) (x_seq + ic * x_nb1) + it;
                    const float * wp = (const float *) (w_base + ic * w_nb1);
                    const float out = xp[0] * wp[0] + xp[1] * wp[1] + xp[2] * wp[2] + xp[3] * wp[3];
                    dst_row[ic] = (cur_row[ic] + out) * inv_sqrt;
                }
            } else {
                for (int64_t h = 0; h < n_heads; ++h) {
                    const float d0 = dyn_row[h * 4 + 0], d1 = dyn_row[h * 4 + 1], d2 = dyn_row[h * 4 + 2], d3 = dyn_row[h * 4 + 3];
                    const __m128 wd_rev = _mm_set_ps(d0, d1, d2, d3);
                    const int64_t c0 = h * head_dim, c1 = c0 + head_dim;
                    int64_t ic = c0;
                    for (; ic + 3 < c1; ic += 4) {
                        const float * x0 = (const float *) (x_seq + (ic + 0) * x_nb1) + it;
                        const float * x1 = (const float *) (x_seq + (ic + 1) * x_nb1) + it;
                        const float * x2 = (const float *) (x_seq + (ic + 2) * x_nb1) + it;
                        const float * x3 = (const float *) (x_seq + (ic + 3) * x_nb1) + it;
                        const float * w0 = (const float *) (w_base + (ic + 0) * w_nb1);
                        const float * w1 = (const float *) (w_base + (ic + 1) * w_nb1);
                        const float * w2 = (const float *) (w_base + (ic + 2) * w_nb1);
                        const float * w3 = (const float *) (w_base + (ic + 3) * w_nb1);
                        const __m128 p0 = _mm_mul_ps(_mm_loadu_ps(x0), _mm_add_ps(_mm_loadu_ps(w0), wd_rev));
                        const __m128 p1 = _mm_mul_ps(_mm_loadu_ps(x1), _mm_add_ps(_mm_loadu_ps(w1), wd_rev));
                        const __m128 p2 = _mm_mul_ps(_mm_loadu_ps(x2), _mm_add_ps(_mm_loadu_ps(w2), wd_rev));
                        const __m128 p3 = _mm_mul_ps(_mm_loadu_ps(x3), _mm_add_ps(_mm_loadu_ps(w3), wd_rev));
                        const __m128 out4 = _mm_hadd_ps(_mm_hadd_ps(p0, p1), _mm_hadd_ps(p2, p3));
                        _mm_storeu_ps(dst_row + ic, _mm_mul_ps(_mm_add_ps(_mm_loadu_ps(cur_row + ic), out4), v_inv4));
                    }
                    for (; ic < c1; ++ic) {
                        const float * xp = (const float *) (x_seq + ic * x_nb1) + it;
                        const float * wp = (const float *) (w_base + ic * w_nb1);
                        float out = xp[0] * (wp[0] + d3) + xp[1] * (wp[1] + d2) + xp[2] * (wp[2] + d1) + xp[3] * (wp[3] + d0);
                        dst_row[ic] = (cur_row[ic] + out) * inv_sqrt;
                    }
                }
            }
        } else {
            for (int64_t ic = 0; ic < n_channels; ++ic) {
                const float * xp = (const float *) (x_seq + ic * x_nb1) + it;
                const float * wp = (const float *) (w_base + ic * w_nb1);
                float out = 0.0f;
                for (int64_t k = 0; k < n_conv; ++k) out += xp[k] * wp[k];
                if (dynamic) {
                    const float * dp = dyn_row + (ic / head_dim) * n_conv;
                    for (int64_t lag = 0; lag < n_conv; ++lag) out += xp[n_conv - 1 - lag] * dp[lag];
                }
                dst_row[ic] = (cur_row[ic] + out) * inv_sqrt;
            }
        }
    }
}

// modchip: 8 channels of the 4-tap conv: (cur + ((x0*w0 + x1*w1) + (x2*w2 + x3*w3))) * inv, each product rounded, the
// order of the hadd path above
MODCHIP_AVX2_INLINE __m256 conv4_taps8_avx2(__m256 x0, __m256 x1, __m256 x2, __m256 x3,
                                            __m256 w0, __m256 w1, __m256 w2, __m256 w3, __m256 vc, __m256 vinv) {
    __m256 p0 = _mm256_mul_ps(x0, w0);
    __m256 p1 = _mm256_mul_ps(x1, w1);
    __m256 p2 = _mm256_mul_ps(x2, w2);
    __m256 p3 = _mm256_mul_ps(x3, w3);
    __asm__("" : "+x"(p0), "+x"(p1), "+x"(p2), "+x"(p3)); // no FMA contraction
    return _mm256_mul_ps(_mm256_add_ps(vc, _mm256_add_ps(_mm256_add_ps(p0, p1), _mm256_add_ps(p2, p3))), vinv);
}

// one token: tap k of channel c is xr[k][c], wt the taps transposed ([4][C]); DYN adds the tap d[3 - k] of the head
// (hd channels) to w[k], as wd_rev above
template <bool DYN>
MODCHIP_AVX2_INLINE void conv4_cur_row_avx2(const float * const * xr, const float * wt, int64_t C, int64_t hd,
                                            const float * dyn, const float * cr, float * y, __m256 vinv) {
    for (int64_t c0 = 0; c0 < C; c0 += hd) {
        __m256 d0 = _mm256_setzero_ps(), d1 = d0, d2 = d0, d3 = d0;
        if (DYN) {
            const float * dh = dyn + (c0 / hd) * 4;
            d0 = _mm256_set1_ps(dh[3]);
            d1 = _mm256_set1_ps(dh[2]);
            d2 = _mm256_set1_ps(dh[1]);
            d3 = _mm256_set1_ps(dh[0]);
        }
        for (int64_t c = c0; c < c0 + hd; c += 8) {
            __m256 w0 = _mm256_loadu_ps(wt + c);
            __m256 w1 = _mm256_loadu_ps(wt + C + c);
            __m256 w2 = _mm256_loadu_ps(wt + 2*C + c);
            __m256 w3 = _mm256_loadu_ps(wt + 3*C + c);
            if (DYN) {
                w0 = _mm256_add_ps(w0, d0);
                w1 = _mm256_add_ps(w1, d1);
                w2 = _mm256_add_ps(w2, d2);
                w3 = _mm256_add_ps(w3, d3);
            }
            _mm256_storeu_ps(y + c, conv4_taps8_avx2(_mm256_loadu_ps(xr[0] + c), _mm256_loadu_ps(xr[1] + c),
                                                     _mm256_loadu_ps(xr[2] + c), _mm256_loadu_ps(xr[3] + c),
                                                     w0, w1, w2, w3, _mm256_loadu_ps(cr + c), vinv));
        }
    }
}

// modchip: the conv of tokens q0..q1 with the taps read from cur: token it of a sequence reads the rows it-3..it, or
// for it < 3 the past columns of x (gathered into past, 3 rows of C). Same values as fused_convolve_avx2_rows.
MODCHIP_AVX2_FN inline void fused_convolve_cur_avx2_rows(
        struct ggml_tensor * dst, int64_t q0, int64_t q1, const ConvParams & p, const float * wt, float * past) {
    const struct ggml_tensor * cur     = dst->src[0];
    const struct ggml_tensor * x       = dst->src[1];
    const struct ggml_tensor * dynamic = p.has_dynamic ? dst->src[3] : nullptr;
    const int64_t C   = dst->ne[0];
    const int64_t nst = p.n_seq_tokens;
    const int64_t hd  = dynamic ? C / (dynamic->ne[0] / 4) : C;
    const __m256 vinv = _mm256_set1_ps(p.inv_sqrt);
    for (int64_t tok = q0; tok < q1; ++tok) {
        const int64_t it = tok % nst;
        const float * xr[4];
        for (int k = 0; k < 4; ++k) {
            if (it + k >= 3) {
                xr[k] = (const float *) ((const char *) cur->data + (tok + k - 3)*cur->nb[1]);
            } else {
                const char * xs = (const char *) x->data + (tok / nst)*x->nb[2] + (it + k)*x->nb[0];
                float * row = past + k*C;
                for (int64_t c = 0; c < C; ++c) {
                    row[c] = *(const float *) (xs + c*x->nb[1]);
                }
                xr[k] = row;
            }
        }
        const float * cr = (const float *) ((const char *) cur->data + tok*cur->nb[1]);
        float       * y  = (float *) ((char *) dst->data + tok*dst->nb[1]);
        if (dynamic) {
            conv4_cur_row_avx2<true>(xr, wt, C, hd, (const float *) ((const char *) dynamic->data + tok*dynamic->nb[1]),
                                     cr, y, vinv);
        } else {
            conv4_cur_row_avx2<false>(xr, wt, C, C, nullptr, cr, y, vinv);
        }
    }
}

// modchip: channels [c0, c1) of the conv of one token of one sequence, without the concat and state store
// nodes: x (the 4 taps of each channel 16 bytes apart, the layout the CONCAT wrote) is built in buf from the
// state view (src[1], 3 past taps per channel) and cur, fused_convolve_avx2_rows runs on those channels (same
// function, same data per channel), then taps 1..3 go to the state cell (src[3]) as the CPY of
// build_conv_state_store wrote them. A channel's cell is written from buf after its past was read; cell and
// past of different channels never overlap.
MODCHIP_AVX2_FN inline void fused_convolve_dec_avx2(struct ggml_tensor * dst, const ConvParams & p, float * buf,
                                                    int64_t c0, int64_t c1) {
    const struct ggml_tensor * cur     = dst->src[0];
    const struct ggml_tensor * past    = dst->src[1];
    const struct ggml_tensor * weight  = dst->src[2];
    const struct ggml_tensor * dynamic = p.has_dynamic ? dst->src[4] : nullptr;
    const int64_t C  = dst->ne[0];
    const int64_t n  = c1 - c0;
    const float * cr = (const float *) cur->data;
    const char  * pb = (const char *) past->data;
    const size_t  pn = past->nb[1];
    int64_t c = c0;
    if (pn == 3*sizeof(float)) {
        // taps 0..2 and the next channel's tap 0 in one load, then cur into lane 3; the last channel of the
        // range below (the next one may belong to another thread)
        for (; c + 1 < c1; ++c) {
            const __m128 v = _mm_loadu_ps((const float *) (pb + c*pn));
            _mm_storeu_ps(buf + 4*(c - c0), _mm_insert_ps(v, _mm_load_ss(cr + c), 0x30));
        }
    }
    for (; c < c1; ++c) {
        const float * pc = (const float *) (pb + c*pn);
        float       * b  = buf + 4*(c - c0);
        b[0] = pc[0];
        b[1] = pc[1];
        b[2] = pc[2];
        b[3] = cr[c];
    }

    // channels c0..c1 as a conv of n channels (heads are not split: c0 and n are multiples of the head size)
    struct ggml_tensor xt = *past;
    xt.data  = buf;
    xt.ne[0] = 4;
    xt.ne[1] = n;
    xt.ne[2] = 1;
    xt.ne[3] = 1;
    xt.nb[0] = sizeof(float);
    xt.nb[1] = 4*sizeof(float);
    xt.nb[2] = 4*sizeof(float)*n;
    xt.nb[3] = xt.nb[2];
    struct ggml_tensor ct = *cur;
    ct.data  = (char *) cur->data + c0*sizeof(float);
    ct.ne[0] = n;
    struct ggml_tensor wt = *weight;
    wt.data  = (char *) weight->data + c0*weight->nb[1];
    wt.ne[1] = n;
    struct ggml_tensor yt = *weight;
    if (dynamic) {
        const int64_t hd = C / (dynamic->ne[0] / 4);
        yt = *dynamic;
        yt.data  = (char *) dynamic->data + (c0 / hd)*4*sizeof(float);
        yt.ne[0] = (n / hd)*4;
    }
    struct ggml_tensor dt = *dst;
    dt.data   = (char *) dst->data + c0*sizeof(float);
    dt.ne[0]  = n;
    dt.src[0] = &ct;
    dt.src[1] = &xt;
    dt.src[2] = &wt;
    dt.src[3] = dynamic ? &yt : nullptr;
    ConvParams pr = p;
    pr.dec = 0;
    fused_convolve_avx2_rows(&dt, 0, 1, pr);

    float * cs = (float *) dst->src[3]->data;
    for (c = c0; c + 1 < c1; ++c) {
        // taps 1..3; the 4th float lands on the next channel's slot of this range, written by the next store
        _mm_storeu_ps(cs + 3*c, _mm_loadu_ps(buf + 4*(c - c0) + 1));
    }
    const float * b = buf + 4*(c - c0);
    cs[3*c + 0] = b[1];
    cs[3*c + 1] = b[2];
    cs[3*c + 2] = b[3];
}

inline void fused_convolve_avx2(
        struct ggml_tensor * dst, int ith, int nth, const ConvParams & p) {
    if (p.dec) {
        // channels split by thread in blocks of whole heads (8 channels without dynamic taps)
        const int64_t C    = dst->ne[0];
        const int64_t blk  = p.has_dynamic ? std::max<int64_t>(8, C / (dst->src[4]->ne[0] / 4)) : 8;
        const int64_t nblk = C / blk;
        const int64_t per  = (nblk + nth - 1) / nth;
        const int64_t c0   = std::min<int64_t>(nblk, per*ith)*blk;
        const int64_t c1   = std::min<int64_t>(nblk, per*(ith + 1))*blk;
        if (c0 < c1) {
            static thread_local std::vector<float> tl_dec;
            if (tl_dec.size() < (size_t) (4*(c1 - c0))) {
                tl_dec.resize(4*(c1 - c0));
            }
            fused_convolve_dec_avx2(dst, p, tl_dec.data(), c0, c1);
        }
        return;
    }
    if (p.cur_taps) {
        // per thread: the taps transposed [4][C], then 3 rows for the past taps
        static thread_local std::vector<float> tl_buf;
        const struct ggml_tensor * w = dst->src[2];
        const int64_t C = dst->ne[0];
        if (tl_buf.size() < (size_t) (7*C)) {
            tl_buf.resize(7*C);
        }
        float * wt = tl_buf.data();
        for (int64_t c = 0; c < C; ++c) {
            const float * wc = (const float *) ((const char *) w->data + c*w->nb[1]);
            for (int k = 0; k < 4; ++k) {
                wt[k*C + c] = wc[k];
            }
        }
        dyn_rows_run(dst, ith, nth, dst->ne[1], [&](int64_t q0, int64_t q1) {
            fused_convolve_cur_avx2_rows(dst, q0, q1, p, wt, wt + 4*C);
        });
        return;
    }
    dyn_rows_run(dst, ith, nth, dst->ne[1], [&](int64_t q0, int64_t q1) {
        fused_convolve_avx2_rows(dst, q0, q1, p);
    });
}
#endif

inline void fused_convolve_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ConvParams p = *static_cast<const ConvParams *>(userdata);
#if MODCHIP_INK2_HAS_AVX2_TARGET
    if (p.cur_taps || p.dec || (!has_avx512f() && has_avx2_fma())) {
        fused_convolve_avx2(dst, ith, nth, p);
        return;
    }
#endif
    GGML_ASSERT(!p.cur_taps && !p.dec);
    const struct ggml_tensor * cur     = dst->src[0];
    const struct ggml_tensor * x       = dst->src[1];
    const struct ggml_tensor * weight  = dst->src[2];
    const struct ggml_tensor * dynamic = p.has_dynamic ? dst->src[3] : nullptr;

    const int64_t n_channels   = dst->ne[0];
    const int64_t n_tokens     = dst->ne[1];
    const int64_t n_conv       = p.n_conv;
    const int64_t n_seq_tokens = p.n_seq_tokens;
    const float   inv_sqrt     = p.inv_sqrt;

    const int64_t n_heads  = dynamic ? (dynamic->ne[0] / n_conv) : 0;
    const int64_t head_dim = dynamic ? (n_channels / n_heads) : 1;

    const int64_t dt = (n_tokens + nth - 1) / nth;
    const int64_t t0 = dt * ith;
    const int64_t t1 = (t0 + dt < n_tokens) ? (t0 + dt) : n_tokens;

    for (int64_t tok = t0; tok < t1; ++tok) {
        const int64_t is = tok / n_seq_tokens;
        const int64_t it = tok % n_seq_tokens;

        const float * cur_row = (const float *) ((const char *) cur->data + tok * cur->nb[1]);
        float       * dst_row = (float *)       ((char *) dst->data       + tok * dst->nb[1]);
        const char  * x_seq   = (const char *) x->data + is * x->nb[2];
        const float * dyn_row = dynamic ? (const float *) ((const char *) dynamic->data + tok * dynamic->nb[1]) : nullptr;

        if (n_conv == 4) {
            if (!dynamic) {
                for (int64_t ic = 0; ic < n_channels; ++ic) {
                    const float * xp = (const float *) (x_seq + ic * x->nb[1]) + it;
                    const float * wp = (const float *) ((const char *) weight->data + ic * weight->nb[1]);
                    const float out = xp[0] * wp[0] + xp[1] * wp[1] + xp[2] * wp[2] + xp[3] * wp[3];
                    dst_row[ic] = (cur_row[ic] + out) * inv_sqrt;
                }
            } else {
                for (int64_t h = 0; h < n_heads; ++h) {
                    const float d0 = dyn_row[h * 4 + 0], d1 = dyn_row[h * 4 + 1], d2 = dyn_row[h * 4 + 2], d3 = dyn_row[h * 4 + 3];
                    const int64_t c0 = h * head_dim, c1 = c0 + head_dim;
                    for (int64_t ic = c0; ic < c1; ++ic) {
                        const float * xp = (const float *) (x_seq + ic * x->nb[1]) + it;
                        const float * wp = (const float *) ((const char *) weight->data + ic * weight->nb[1]);
                        float out = xp[0] * wp[0] + xp[1] * wp[1] + xp[2] * wp[2] + xp[3] * wp[3];
                        out += xp[3] * d0 + xp[2] * d1 + xp[1] * d2 + xp[0] * d3;
                        dst_row[ic] = (cur_row[ic] + out) * inv_sqrt;
                    }
                }
            }
        } else {
            for (int64_t ic = 0; ic < n_channels; ++ic) {
                const float * xp = (const float *) (x_seq + ic * x->nb[1]) + it;
                const float * wp = (const float *) ((const char *) weight->data + ic * weight->nb[1]);
                float out = 0.0f;
                for (int64_t k = 0; k < n_conv; ++k) out += xp[k] * wp[k];
                if (dynamic) {
                    const float * dp = dyn_row + (ic / head_dim) * n_conv;
                    for (int64_t lag = 0; lag < n_conv; ++lag) out += xp[n_conv - 1 - lag] * dp[lag];
                }
                dst_row[ic] = (cur_row[ic] + out) * inv_sqrt;
            }
        }
    }
}

inline void fused_dual_rms_concat_op(struct ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512f()) {
        fused_dual_rms_concat_avx512(dst, ith, nth);
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
    if (has_avx2_fma()) {
        fused_dual_rms_concat_avx2(dst, ith, nth);
        return;
    }
#endif
    const struct ggml_tensor * a = dst->src[0], * b = dst->src[1];
    const int64_t n_embd = a->ne[0], n_tokens = dst->ne[1];
    const float inv_n = 1.0f / (float) n_embd;
    const int64_t dt = (n_tokens + nth - 1) / nth;
    const int64_t t0 = dt * ith, t1 = (t0 + dt < n_tokens) ? (t0 + dt) : n_tokens;
    for (int64_t t = t0; t < t1; ++t) {
        const float * xa = (const float *) ((const char *) a->data + t * a->nb[1]);
        const float * xb = (const float *) ((const char *) b->data + t * b->nb[1]);
        float * y0 = (float *) ((char *) dst->data + t * dst->nb[1]), * y1 = y0 + n_embd;
        float sqa = 0.0f, sqb = 0.0f;
        for (int64_t i = 0; i < n_embd; ++i) { sqa += xa[i] * xa[i]; sqb += xb[i] * xb[i]; }
        const float ra = 1.0f / std::sqrt(sqa * inv_n + 1e-6f);
        const float rb = 1.0f / std::sqrt(sqb * inv_n + 1e-6f);
        for (int64_t i = 0; i < n_embd; ++i) { y0[i] = xa[i] * ra; y1[i] = xb[i] * rb; }
    }
}

inline void fused_control_mix_op(struct ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512f()) {
        fused_control_mix_avx512(dst, ith, nth);
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
    if (has_avx2_fma()) {
        fused_control_mix_avx2(dst, ith, nth);
        return;
    }
#endif
    const struct ggml_tensor * a_cur = dst->src[0], * a_msg = dst->src[1], * a_fgt = dst->src[2], * a_gn = dst->src[3];
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1];
    const int64_t dt = (ne1 + nth - 1) / nth;
    const int64_t t0 = dt * ith, t1 = (t0 + dt < ne1) ? (t0 + dt) : ne1;
    for (int64_t t = t0; t < t1; ++t) {
        const float * xc = (const float *) ((const char *) a_cur->data + t * a_cur->nb[1]);
        const float * xm = (const float *) ((const char *) a_msg->data + t * a_msg->nb[1]);
        const float * xf = (const float *) ((const char *) a_fgt->data + t * a_fgt->nb[1]);
        const float * xg = (const float *) ((const char *) a_gn->data  + t * a_gn->nb[1]);
        float       * y  = (float *)       ((char *) dst->data         + t * dst->nb[1]);
        for (int64_t i = 0; i < ne0; ++i) {
            const float c = xc[i];
            y[i] = (c - std::tanh(xf[i]) * c) + std::tanh(xg[i]) * xm[i];
        }
    }
}

inline void fused_mul_sigmoid_op(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int ith, int nth, void * /*userdata*/) {
#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512f()) {
        fused_mul_sigmoid_avx512(dst, a, b, ith, nth);
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
    if (has_avx2_fma()) {
        fused_mul_sigmoid_avx2(dst, a, b, ith, nth);
        return;
    }
#endif
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const int64_t dr = (nrows + nth - 1) / nth;
    const int64_t r0 = dr * ith, r1 = (r0 + dr < nrows) ? (r0 + dr) : nrows;
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1, rem = r / ne1, i2 = rem % ne2, i3 = rem / ne2;
        const float * xa = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        const float * xb = (const float *) ((const char *) b->data + i1 * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3]);
        float       * y  = (float *)       ((char *) dst->data     + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        for (int64_t i0 = 0; i0 < ne0; ++i0) y[i0] = xa[i0] / (1.0f + std::exp(-xb[i0]));
    }
}

inline void fused_rel_bias_gather_op(struct ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512f()) {
        fused_rel_bias_gather_avx512(dst, ith, nth);
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
    if (has_avx2_fma()) {
        fused_rel_bias_gather_avx2(dst, ith, nth);
        return;
    }
#endif
    const struct ggml_tensor * bias = dst->src[0], * rcur = dst->src[1], * sinks = dst->src[2], * rel_pos = dst->src[3];
    const int64_t n_kv = dst->ne[0], n_tps = dst->ne[1], n_head = dst->ne[2], n_stream = dst->ne[3];
    const int64_t n_rel = bias->ne[0], n_extent = bias->ne[1];
    const int64_t total_ht = n_head * n_tps * n_stream;
    const int64_t d_ht = (total_ht + nth - 1) / nth;
    const int64_t j0 = d_ht * ith, j1 = (j0 + d_ht < total_ht) ? (j0 + d_ht) : total_ht;
    for (int64_t j = j0; j < j1; ++j) {
        const int64_t ih = j % n_head, rem = j / n_head, it_s = rem % n_tps, is = rem / n_tps;
        const int64_t tok = it_s + is * n_tps;
        const float * r_row = (const float *) ((const char *) rcur->data + ih * rcur->nb[1] + tok * rcur->nb[2]);
        const float sink = ((const float *) ((const char *) sinks->data + tok * sinks->nb[1]))[ih];
        const int32_t * rp = (const int32_t *) ((const char *) rel_pos->data + tok * rel_pos->nb[1]);
        float * out = (float *) ((char *) dst->data + it_s * dst->nb[1] + ih * dst->nb[2] + is * dst->nb[3]);
        for (int64_t ikv = 0; ikv < n_kv; ++ikv) {
            const int32_t d = rp[ikv];
            if ((uint32_t) d >= (uint32_t) n_extent) { out[ikv] = -sink; }
            else {
                const float * bp = (const float *) ((const char *) bias->data + (int64_t) d * bias->nb[1]);
                float sum = 0.0f;
                for (int64_t k = 0; k < n_rel; ++k) sum += r_row[k] * bp[k];
                out[ikv] = sum - sink;
            }
        }
    }
}

inline void fused_softcap_unpad_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const float cap = *static_cast<const float *>(userdata);
#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512f()) {
        fused_softcap_unpad_avx512(dst, ith, nth, cap);
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
    if (has_avx2_fma()) {
        fused_softcap_unpad_avx2(dst, ith, nth, cap);
        return;
    }
#endif
    const float inv_cap = (cap != 0.0f) ? (1.0f / cap) : 0.0f;
    const struct ggml_tensor * src = dst->src[0];
    const int64_t n_unpad = dst->ne[0], n_out = dst->ne[1];
    const int64_t chunk = (n_unpad + nth - 1) / nth;
    const int64_t c0 = chunk * ith, c1 = (c0 + chunk < n_unpad) ? (c0 + chunk) : n_unpad;
    for (int64_t r = 0; r < n_out; ++r) {
        const float * x = (const float *) ((const char *) src->data + r * src->nb[1]);
        float       * y = (float *)       ((char *) dst->data       + r * dst->nb[1]);
        if (cap != 0.0f) { for (int64_t i = c0; i < c1; ++i) y[i] = cap * std::tanh(x[i] * inv_cap); }
        else if (c1 > c0) { std::memcpy(y + c0, x + c0, (size_t) (c1 - c0) * sizeof(float)); }
    }
}

// =============================================================================
// 9. Fused RMSNorm + per-channel weight multiply (`rms_norm(x, eps) * w`)
//    Replaces 2 nodes (ggml_rms_norm + ggml_mul) -> 1 node (-138 barriers/tok)
// =============================================================================
#if MODCHIP_INK2_HAS_AVX512_TARGET
MODCHIP_AVX512_FN inline void fused_rms_norm_mul_avx512(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * w,
        int ith, int nth, const float eps) {
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const float inv_n = 1.0f / (float) ne0;
    const int64_t dr = (nrows + nth - 1) / nth;
    const int64_t r0 = dr * ith;
    const int64_t r1 = (r0 + dr < nrows) ? (r0 + dr) : nrows;
    const float * wp = (const float *) w->data;

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1, rem = r / ne1, i2 = rem % ne2, i3 = rem / ne2;
        const float * x = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        float       * y = (float *)       ((char *) dst->data     + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);

        __m512 vsq = _mm512_setzero_ps();
        int64_t i0 = 0;
        for (; i0 + 15 < ne0; i0 += 16) {
            const __m512 vx = _mm512_loadu_ps(x + i0);
            vsq = _mm512_fmadd_ps(vx, vx, vsq);
        }
        float sum_sq = _mm512_reduce_add_ps(vsq);
        for (; i0 < ne0; ++i0) sum_sq += x[i0] * x[i0];

        const float scale = 1.0f / std::sqrt(sum_sq * inv_n + eps);
        const __m512 vs = _mm512_set1_ps(scale);
        i0 = 0;
        for (; i0 + 15 < ne0; i0 += 16) {
            const __m512 vx = _mm512_loadu_ps(x + i0);
            const __m512 vw = _mm512_loadu_ps(wp + i0);
            _mm512_storeu_ps(y + i0, _mm512_mul_ps(_mm512_mul_ps(vx, vs), vw));
        }
        for (; i0 < ne0; ++i0) y[i0] = (x[i0] * scale) * wp[i0];
    }
}
#endif

#if MODCHIP_INK2_HAS_AVX2_TARGET
MODCHIP_AVX2_FN inline void fused_rms_norm_mul_avx2(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * w,
        int ith, int nth, const float eps) {
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const float inv_n = 1.0f / (float) ne0;
    const int64_t dr = (nrows + nth - 1) / nth;
    const int64_t r0 = dr * ith;
    const int64_t r1 = (r0 + dr < nrows) ? (r0 + dr) : nrows;
    const float * wp = (const float *) w->data;

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1, rem = r / ne1, i2 = rem % ne2, i3 = rem / ne2;
        const float * x = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        float       * y = (float *)       ((char *) dst->data     + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);

        __m256 vsq = _mm256_setzero_ps();
        int64_t i0 = 0;
        for (; i0 + 7 < ne0; i0 += 8) {
            const __m256 vx = _mm256_loadu_ps(x + i0);
            vsq = _mm256_fmadd_ps(vx, vx, vsq);
        }
        float sum_sq = hsum256_ps(vsq);
        for (; i0 < ne0; ++i0) sum_sq += x[i0] * x[i0];

        const float scale = 1.0f / std::sqrt(sum_sq * inv_n + eps);
        const __m256 vs = _mm256_set1_ps(scale);
        i0 = 0;
        for (; i0 + 7 < ne0; i0 += 8) {
            const __m256 vx = _mm256_loadu_ps(x + i0);
            const __m256 vw = _mm256_loadu_ps(wp + i0);
            _mm256_storeu_ps(y + i0, _mm256_mul_ps(_mm256_mul_ps(vx, vs), vw));
        }
        for (; i0 < ne0; ++i0) y[i0] = (x[i0] * scale) * wp[i0];
    }
}
#endif

inline void fused_rms_norm_mul_op(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * w,
        int ith, int nth, void * userdata) {
    const float eps = *static_cast<const float *>(userdata);
#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512f()) {
        fused_rms_norm_mul_avx512(dst, a, w, ith, nth, eps);
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
    if (has_avx2_fma()) {
        fused_rms_norm_mul_avx2(dst, a, w, ith, nth, eps);
        return;
    }
#endif
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t nrows = ne1 * ne2 * ne3;
    const float inv_n = 1.0f / (float) ne0;
    const int64_t dr = (nrows + nth - 1) / nth;
    const int64_t r0 = dr * ith, r1 = (r0 + dr < nrows) ? (r0 + dr) : nrows;
    const float * wp = (const float *) w->data;
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i1 = r % ne1, rem = r / ne1, i2 = rem % ne2, i3 = rem / ne2;
        const float * x = (const float *) ((const char *) a->data + i1 * a->nb[1] + i2 * a->nb[2] + i3 * a->nb[3]);
        float       * y = (float *)       ((char *) dst->data     + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        float sum_sq = 0.0f;
        for (int64_t i0 = 0; i0 < ne0; ++i0) sum_sq += x[i0] * x[i0];
        const float scale = 1.0f / std::sqrt(sum_sq * inv_n + eps);
        for (int64_t i0 = 0; i0 < ne0; ++i0) y[i0] = (x[i0] * scale) * wp[i0];
    }
}

// =============================================================================
// 10. Fused MoE Router Top-K + Weight Normalize + Scale (for Sigmoid Gating)
//     Replaces add(bias) + argsort_top_k + get_rows + sum_rows + scale_bias + div + scale
//     (7 nodes -> 2 tiny ops, -240 barriers/tok; preserves router `probs` tensor)
// =============================================================================
struct MoeRouterWParams {
    int   norm_w;
    float norm_eps;
    float w_scale;
};

inline void * intern_moe_router_w_params(int norm_w, float norm_eps, float w_scale) {
    static std::mutex mtx;
    static std::deque<MoeRouterWParams> slots;
    const MoeRouterWParams cand{ norm_w, norm_eps, w_scale };
    return intern_append_only(mtx, slots, cand, [](const MoeRouterWParams & a, const MoeRouterWParams & b) {
        return a.norm_w == b.norm_w && a.norm_eps == b.norm_eps && a.w_scale == b.w_scale;
    });
}

// dst->src[0] = probs [n_expert, n_tokens], optional dst->src[1] = exp_probs_b [n_expert]
// dst = selected_experts [n_expert_used, n_tokens] (I32)
inline void fused_moe_probs_topk_idx_op(struct ggml_tensor * dst, int ith, int nth, void * /*userdata*/) {
    const struct ggml_tensor * probs = dst->src[0];
    const struct ggml_tensor * bias  = dst->src[1];
    const int64_t n_expert = probs->ne[0];
    const int64_t k_used   = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
    const float * bp = bias ? (const float *) bias->data : nullptr;

    const int64_t dt = (n_tokens + nth - 1) / nth;
    const int64_t t0 = dt * ith;
    const int64_t t1 = (t0 + dt < n_tokens) ? (t0 + dt) : n_tokens;

    const int K = (k_used > 0 && n_expert > 0)
        ? (int) std::min<int64_t>(k_used, std::min<int64_t>(n_expert, 64))
        : 0;

    auto is_better = [](float a, float b) -> bool {
        if (std::isnan(a)) {
            return false;
        }
        if (std::isnan(b)) {
            return true;
        }
        return a > b;
    };

    for (int64_t t = t0; t < t1; ++t) {
        const float * pr  = (const float *) ((const char *) probs->data + t * probs->nb[1]);
        int32_t     * out = (int32_t *)     ((char *) dst->data         + t * dst->nb[1]);

        if (k_used <= 0) {
            continue;
        }
        if (K == 0) {
            for (int64_t j = 0; j < k_used; ++j) {
                out[j] = 0;
            }
            continue;
        }

        float   top_v[64];
        int32_t top_i[64];
        for (int j = 0; j < 64; ++j) {
            top_v[j] = -INFINITY;
            top_i[j] = 0;
        }
        int filled = 0;

        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            const float v = bp ? (pr[e] + bp[e]) : pr[e];
            if (filled < K) {
                int pos = filled++;
                while (pos > 0 && is_better(v, top_v[pos - 1])) {
                    top_v[pos] = top_v[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    --pos;
                }
                top_v[pos] = v;
                top_i[pos] = e;
            } else if (is_better(v, top_v[K - 1])) {
                int pos = K - 1;
                while (pos > 0 && is_better(v, top_v[pos - 1])) {
                    top_v[pos] = top_v[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    --pos;
                }
                top_v[pos] = v;
                top_i[pos] = e;
            }
        }
        for (int j = 0; j < K; ++j) {
            out[j] = top_i[j];
        }
        for (int64_t j = K; j < k_used; ++j) {
            out[j] = 0;
        }
    }
}

// dst->src[0] = probs [n_expert, n_tokens], dst->src[1] = selected_experts [k, n_tokens] (I32)
// dst = weights [1, k, n_tokens] (F32)
inline void fused_moe_topk_norm_w_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const MoeRouterWParams p = *static_cast<const MoeRouterWParams *>(userdata);
    const struct ggml_tensor * probs = dst->src[0];
    const struct ggml_tensor * ids   = dst->src[1];
    const int64_t n_expert = probs->ne[0];
    const int64_t k_used   = dst->ne[1];
    const int64_t n_tokens = dst->ne[2];
    const int64_t K        = std::min<int64_t>(k_used, 64);

    const int64_t dt = (n_tokens + nth - 1) / nth;
    const int64_t t0 = dt * ith;
    const int64_t t1 = (t0 + dt < n_tokens) ? (t0 + dt) : n_tokens;

    for (int64_t t = t0; t < t1; ++t) {
        const float   * pr  = (const float *)   ((const char *) probs->data + t * probs->nb[1]);
        const int32_t * id  = (const int32_t *) ((const char *) ids->data   + t * ids->nb[1]);
        float         * out = (float *)         ((char *) dst->data         + t * dst->nb[2]);

        float vals[64];
        float sum = 0.0f;
        for (int64_t j = 0; j < K; ++j) {
            const int32_t eid = id[j];
            const float w = (eid >= 0 && eid < n_expert) ? pr[eid] : 0.0f;
            vals[j] = w;
            sum += w;
        }
        float mul = 1.0f;
        if (p.norm_w) {
            const float denom = (p.norm_eps > 0.0f)
                ? (sum + p.norm_eps)
                : ((sum > 6.103515625e-5f) ? sum : 6.103515625e-5f);
            mul = 1.0f / denom;
        }
        if (p.w_scale != 0.0f && p.w_scale != 1.0f) {
            mul *= p.w_scale;
        }
        for (int64_t j = 0; j < K; ++j) {
            out[j] = vals[j] * mul;
        }
        for (int64_t j = K; j < k_used; ++j) {
            out[j] = 0.0f;
        }
    }
}


// =============================================================================
// 10. Fused Loop Controller Down (inline dual RMSNorm + [2*D -> R] F32 GEMV)
//     and Apply ([R -> D] gain + forget + fast_sigmoid + (1-f)*cur + g*msg)
// =============================================================================
#if MODCHIP_INK2_HAS_AVX512_TARGET
MODCHIP_AVX512_FN
static inline float dot_f32_avx512(const float * a, const float * b, int64_t n) {
    __m512 s0 = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 15 < n; i += 16) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    }
    float res = _mm512_reduce_add_ps(s0);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

MODCHIP_AVX512_FN
static inline void fused_loop_ctrl_down_rows_avx512(
        const float * cur, const float * msg, const char * w_base, size_t w_nb1,
        float * out, int64_t d, int64_t r0, int64_t r1, float inv_c, float inv_m, bool nt_pf) {
    int64_t r = r0;
    for (; r + 3 < r1; r += 4) {
        const float * w0 = (const float *) (w_base + (r + 0) * w_nb1);
        const float * w1 = (const float *) (w_base + (r + 1) * w_nb1);
        const float * w2 = (const float *) (w_base + (r + 2) * w_nb1);
        const float * w3 = (const float *) (w_base + (r + 3) * w_nb1);
        __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
        __m512 m0 = _mm512_setzero_ps(), m1 = _mm512_setzero_ps(), m2 = _mm512_setzero_ps(), m3 = _mm512_setzero_ps();
        int64_t i = 0;
        for (; i + 15 < d; i += 16) {
            if (nt_pf && i + 64 < d) {
                _mm_prefetch((const char *) (w0 + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w1 + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w2 + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w3 + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w0 + d + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w1 + d + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w2 + d + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w3 + d + i + 64), _MM_HINT_NTA);
            }
            const __m512 vc = _mm512_loadu_ps(cur + i);
            c0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + i), vc, c0);
            c1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + i), vc, c1);
            c2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + i), vc, c2);
            c3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + i), vc, c3);
            const __m512 vm = _mm512_loadu_ps(msg + i);
            m0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + d + i), vm, m0);
            m1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + d + i), vm, m1);
            m2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + d + i), vm, m2);
            m3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + d + i), vm, m3);
        }
        float sc0 = _mm512_reduce_add_ps(c0), sc1 = _mm512_reduce_add_ps(c1), sc2 = _mm512_reduce_add_ps(c2), sc3 = _mm512_reduce_add_ps(c3);
        float sm0 = _mm512_reduce_add_ps(m0), sm1 = _mm512_reduce_add_ps(m1), sm2 = _mm512_reduce_add_ps(m2), sm3 = _mm512_reduce_add_ps(m3);
        for (; i < d; ++i) {
            sc0 += w0[i] * cur[i]; sm0 += w0[d + i] * msg[i];
            sc1 += w1[i] * cur[i]; sm1 += w1[d + i] * msg[i];
            sc2 += w2[i] * cur[i]; sm2 += w2[d + i] * msg[i];
            sc3 += w3[i] * cur[i]; sm3 += w3[d + i] * msg[i];
        }
        out[r + 0] = sc0 * inv_c + sm0 * inv_m;
        out[r + 1] = sc1 * inv_c + sm1 * inv_m;
        out[r + 2] = sc2 * inv_c + sm2 * inv_m;
        out[r + 3] = sc3 * inv_c + sm3 * inv_m;
    }
    // Identical inline 16-lane reduction + scalar tail as 4-row loop -> bit-exact across thread counts!
    for (; r < r1; ++r) {
        const float * w0 = (const float *) (w_base + r * w_nb1);
        __m512 c0 = _mm512_setzero_ps();
        __m512 m0 = _mm512_setzero_ps();
        int64_t i = 0;
        for (; i + 15 < d; i += 16) {
            c0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + i),     _mm512_loadu_ps(cur + i), c0);
            m0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + d + i), _mm512_loadu_ps(msg + i), m0);
        }
        float sc0 = _mm512_reduce_add_ps(c0);
        float sm0 = _mm512_reduce_add_ps(m0);
        for (; i < d; ++i) {
            sc0 += w0[i] * cur[i];
            sm0 += w0[d + i] * msg[i];
        }
        out[r] = sc0 * inv_c + sm0 * inv_m;
    }
}

MODCHIP_AVX512_FN
static inline void fused_loop_ctrl_apply_rows_avx512(
        const float * cur, const float * msg, const float * gate,
        const char * wg_base, size_t wg_nb1,
        const char * wf_base, size_t wf_nb1,
        float * out, int64_t rank, int64_t c0, int64_t c1, bool nt_pf) {
    if (rank == 64) {
        const __m512 g0 = _mm512_loadu_ps(gate +  0);
        const __m512 g1 = _mm512_loadu_ps(gate + 16);
        const __m512 g2 = _mm512_loadu_ps(gate + 32);
        const __m512 g3 = _mm512_loadu_ps(gate + 48);
        const __m512 one = _mm512_set1_ps(1.0f);
        alignas(64) float graw[16], fraw[16];
        int64_t c = c0;
        for (; c + 15 < c1; c += 16) {
            for (int j = 0; j < 16; ++j) {
                if (nt_pf && c + j + 2 < c1) {
                    const char * pg = wg_base + (c + j + 2) * wg_nb1;
                    const char * pf = wf_base + (c + j + 2) * wf_nb1;
                    _mm_prefetch(pg,       _MM_HINT_NTA);
                    _mm_prefetch(pg + 128, _MM_HINT_NTA);
                    _mm_prefetch(pf,       _MM_HINT_NTA);
                    _mm_prefetch(pf + 128, _MM_HINT_NTA);
                }
                const float * wg = (const float *) (wg_base + (c + j) * wg_nb1);
                __m512 ag = _mm512_fmadd_ps(_mm512_loadu_ps(wg +  0), g0, _mm512_mul_ps(_mm512_loadu_ps(wg + 16), g1));
                ag        = _mm512_fmadd_ps(_mm512_loadu_ps(wg + 32), g2, _mm512_fmadd_ps(_mm512_loadu_ps(wg + 48), g3, ag));
                graw[j] = _mm512_reduce_add_ps(ag);

                const float * wf = (const float *) (wf_base + (c + j) * wf_nb1);
                __m512 af = _mm512_fmadd_ps(_mm512_loadu_ps(wf +  0), g0, _mm512_mul_ps(_mm512_loadu_ps(wf + 16), g1));
                af        = _mm512_fmadd_ps(_mm512_loadu_ps(wf + 32), g2, _mm512_fmadd_ps(_mm512_loadu_ps(wf + 48), g3, af));
                fraw[j] = _mm512_reduce_add_ps(af);
            }
            const __m512 gv = fast_tanh_ps(_mm512_load_ps(graw));
            const __m512 fv = fast_tanh_ps(_mm512_load_ps(fraw));
            const __m512 cv = _mm512_loadu_ps(cur + c);
            const __m512 mv = _mm512_loadu_ps(msg + c);
            const __m512 ov = _mm512_fmadd_ps(_mm512_sub_ps(one, fv), cv, _mm512_mul_ps(gv, mv));
            _mm512_storeu_ps(out + c, ov);
        }
        // Use identical fast_tanh in tail so output is bit-exact across arbitrary thread counts!
        for (; c < c1; ++c) {
            const float * wg = (const float *) (wg_base + c * wg_nb1);
            const float * wf = (const float *) (wf_base + c * wf_nb1);
            __m512 ag = _mm512_fmadd_ps(_mm512_loadu_ps(wg + 0), g0, _mm512_mul_ps(_mm512_loadu_ps(wg + 16), g1));
            ag        = _mm512_fmadd_ps(_mm512_loadu_ps(wg + 32), g2, _mm512_fmadd_ps(_mm512_loadu_ps(wg + 48), g3, ag));
            __m512 af = _mm512_fmadd_ps(_mm512_loadu_ps(wf + 0), g0, _mm512_mul_ps(_mm512_loadu_ps(wf + 16), g1));
            af        = _mm512_fmadd_ps(_mm512_loadu_ps(wf + 32), g2, _mm512_fmadd_ps(_mm512_loadu_ps(wf + 48), g3, af));
            const float gv = fast_tanh_scalar_avx512(_mm512_reduce_add_ps(ag));
            const float fv = fast_tanh_scalar_avx512(_mm512_reduce_add_ps(af));
            out[c] = std::fma(1.0f - fv, cur[c], gv * msg[c]);
        }
        return;
    }
    for (int64_t c = c0; c < c1; ++c) {
        const float * wg = (const float *) (wg_base + c * wg_nb1);
        const float * wf = (const float *) (wf_base + c * wf_nb1);
        const float gv = fast_tanh_scalar_avx512(dot_f32_avx512(wg, gate, rank));
        const float fv = fast_tanh_scalar_avx512(dot_f32_avx512(wf, gate, rank));
        out[c] = std::fma(1.0f - fv, cur[c], gv * msg[c]);
    }
}
#endif

#if MODCHIP_INK2_HAS_AVX2_TARGET
MODCHIP_AVX2_FN
static inline float dot_f32_avx2(const float * a, const float * b, int64_t n) {
    __m256 s0 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 7 < n; i += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    }
    float res = hsum256_ps(s0);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

MODCHIP_AVX2_FN
static inline void fused_loop_ctrl_down_rows_avx2(
        const float * cur, const float * msg, const char * w_base, size_t w_nb1,
        float * out, int64_t d, int64_t r0, int64_t r1, float inv_c, float inv_m, bool nt_pf) {
    int64_t r = r0;
    for (; r + 3 < r1; r += 4) {
        const float * w0 = (const float *) (w_base + (r + 0) * w_nb1);
        const float * w1 = (const float *) (w_base + (r + 1) * w_nb1);
        const float * w2 = (const float *) (w_base + (r + 2) * w_nb1);
        const float * w3 = (const float *) (w_base + (r + 3) * w_nb1);
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps(), m2 = _mm256_setzero_ps(), m3 = _mm256_setzero_ps();
        int64_t i = 0;
        for (; i + 7 < d; i += 8) {
            if (nt_pf && i + 64 < d) {
                _mm_prefetch((const char *) (w0 + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w1 + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w2 + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w3 + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w0 + d + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w1 + d + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w2 + d + i + 64), _MM_HINT_NTA);
                _mm_prefetch((const char *) (w3 + d + i + 64), _MM_HINT_NTA);
            }
            const __m256 vc = _mm256_loadu_ps(cur + i);
            c0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i), vc, c0);
            c1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + i), vc, c1);
            c2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + i), vc, c2);
            c3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + i), vc, c3);
            const __m256 vm = _mm256_loadu_ps(msg + i);
            m0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + d + i), vm, m0);
            m1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + d + i), vm, m1);
            m2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + d + i), vm, m2);
            m3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + d + i), vm, m3);
        }
        float sc0 = hsum256_ps(c0), sc1 = hsum256_ps(c1), sc2 = hsum256_ps(c2), sc3 = hsum256_ps(c3);
        float sm0 = hsum256_ps(m0), sm1 = hsum256_ps(m1), sm2 = hsum256_ps(m2), sm3 = hsum256_ps(m3);
        for (; i < d; ++i) {
            sc0 += w0[i] * cur[i]; sm0 += w0[d + i] * msg[i];
            sc1 += w1[i] * cur[i]; sm1 += w1[d + i] * msg[i];
            sc2 += w2[i] * cur[i]; sm2 += w2[d + i] * msg[i];
            sc3 += w3[i] * cur[i]; sm3 += w3[d + i] * msg[i];
        }
        out[r + 0] = sc0 * inv_c + sm0 * inv_m;
        out[r + 1] = sc1 * inv_c + sm1 * inv_m;
        out[r + 2] = sc2 * inv_c + sm2 * inv_m;
        out[r + 3] = sc3 * inv_c + sm3 * inv_m;
    }
    for (; r < r1; ++r) {
        const float * w0 = (const float *) (w_base + r * w_nb1);
        __m256 c0 = _mm256_setzero_ps();
        __m256 m0 = _mm256_setzero_ps();
        int64_t i = 0;
        for (; i + 7 < d; i += 8) {
            c0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + i),     _mm256_loadu_ps(cur + i), c0);
            m0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + d + i), _mm256_loadu_ps(msg + i), m0);
        }
        float sc0 = hsum256_ps(c0);
        float sm0 = hsum256_ps(m0);
        for (; i < d; ++i) {
            sc0 += w0[i] * cur[i];
            sm0 += w0[d + i] * msg[i];
        }
        out[r] = sc0 * inv_c + sm0 * inv_m;
    }
}

MODCHIP_AVX2_FN
static inline void fused_loop_ctrl_apply_rows_avx2(
        const float * cur, const float * msg, const float * gate,
        const char * wg_base, size_t wg_nb1,
        const char * wf_base, size_t wf_nb1,
        float * out, int64_t rank, int64_t c0, int64_t c1, bool nt_pf) {
    if (rank == 64) {
        const __m256 g0 = _mm256_loadu_ps(gate +  0);
        const __m256 g1 = _mm256_loadu_ps(gate +  8);
        const __m256 g2 = _mm256_loadu_ps(gate + 16);
        const __m256 g3 = _mm256_loadu_ps(gate + 24);
        const __m256 g4 = _mm256_loadu_ps(gate + 32);
        const __m256 g5 = _mm256_loadu_ps(gate + 40);
        const __m256 g6 = _mm256_loadu_ps(gate + 48);
        const __m256 g7 = _mm256_loadu_ps(gate + 56);
        const __m256 one = _mm256_set1_ps(1.0f);
        alignas(32) float graw[8], fraw[8];
        int64_t c = c0;
        for (; c + 7 < c1; c += 8) {
            for (int j = 0; j < 8; ++j) {
                if (nt_pf && c + j + 2 < c1) {
                    const char * pg = wg_base + (c + j + 2) * wg_nb1;
                    const char * pf = wf_base + (c + j + 2) * wf_nb1;
                    _mm_prefetch(pg,       _MM_HINT_NTA);
                    _mm_prefetch(pg + 128, _MM_HINT_NTA);
                    _mm_prefetch(pf,       _MM_HINT_NTA);
                    _mm_prefetch(pf + 128, _MM_HINT_NTA);
                }
                const float * wg = (const float *) (wg_base + (c + j) * wg_nb1);
                __m256 ag = _mm256_fmadd_ps(_mm256_loadu_ps(wg +  0), g0, _mm256_mul_ps(_mm256_loadu_ps(wg +  8), g1));
                ag        = _mm256_fmadd_ps(_mm256_loadu_ps(wg + 16), g2, _mm256_fmadd_ps(_mm256_loadu_ps(wg + 24), g3, ag));
                ag        = _mm256_fmadd_ps(_mm256_loadu_ps(wg + 32), g4, _mm256_fmadd_ps(_mm256_loadu_ps(wg + 40), g5, ag));
                ag        = _mm256_fmadd_ps(_mm256_loadu_ps(wg + 48), g6, _mm256_fmadd_ps(_mm256_loadu_ps(wg + 56), g7, ag));
                graw[j] = hsum256_ps(ag);

                const float * wf = (const float *) (wf_base + (c + j) * wf_nb1);
                __m256 af = _mm256_fmadd_ps(_mm256_loadu_ps(wf +  0), g0, _mm256_mul_ps(_mm256_loadu_ps(wf +  8), g1));
                af        = _mm256_fmadd_ps(_mm256_loadu_ps(wf + 16), g2, _mm256_fmadd_ps(_mm256_loadu_ps(wf + 24), g3, af));
                af        = _mm256_fmadd_ps(_mm256_loadu_ps(wf + 32), g4, _mm256_fmadd_ps(_mm256_loadu_ps(wf + 40), g5, af));
                af        = _mm256_fmadd_ps(_mm256_loadu_ps(wf + 48), g6, _mm256_fmadd_ps(_mm256_loadu_ps(wf + 56), g7, af));
                fraw[j] = hsum256_ps(af);
            }
            const __m256 gv = fast_tanh_ps_avx2(_mm256_load_ps(graw));
            const __m256 fv = fast_tanh_ps_avx2(_mm256_load_ps(fraw));
            const __m256 cv = _mm256_loadu_ps(cur + c);
            const __m256 mv = _mm256_loadu_ps(msg + c);
            const __m256 ov = _mm256_fmadd_ps(_mm256_sub_ps(one, fv), cv, _mm256_mul_ps(gv, mv));
            _mm256_storeu_ps(out + c, ov);
        }
        for (; c < c1; ++c) {
            const float * wg = (const float *) (wg_base + c * wg_nb1);
            const float * wf = (const float *) (wf_base + c * wf_nb1);
            __m256 ag = _mm256_fmadd_ps(_mm256_loadu_ps(wg +  0), g0, _mm256_mul_ps(_mm256_loadu_ps(wg +  8), g1));
            ag        = _mm256_fmadd_ps(_mm256_loadu_ps(wg + 16), g2, _mm256_fmadd_ps(_mm256_loadu_ps(wg + 24), g3, ag));
            ag        = _mm256_fmadd_ps(_mm256_loadu_ps(wg + 32), g4, _mm256_fmadd_ps(_mm256_loadu_ps(wg + 40), g5, ag));
            ag        = _mm256_fmadd_ps(_mm256_loadu_ps(wg + 48), g6, _mm256_fmadd_ps(_mm256_loadu_ps(wg + 56), g7, ag));
            __m256 af = _mm256_fmadd_ps(_mm256_loadu_ps(wf +  0), g0, _mm256_mul_ps(_mm256_loadu_ps(wf +  8), g1));
            af        = _mm256_fmadd_ps(_mm256_loadu_ps(wf + 16), g2, _mm256_fmadd_ps(_mm256_loadu_ps(wf + 24), g3, af));
            af        = _mm256_fmadd_ps(_mm256_loadu_ps(wf + 32), g4, _mm256_fmadd_ps(_mm256_loadu_ps(wf + 40), g5, af));
            af        = _mm256_fmadd_ps(_mm256_loadu_ps(wf + 48), g6, _mm256_fmadd_ps(_mm256_loadu_ps(wf + 56), g7, af));
            const float gv = fast_tanh_scalar_avx2(hsum256_ps(ag));
            const float fv = fast_tanh_scalar_avx2(hsum256_ps(af));
            out[c] = std::fma(1.0f - fv, cur[c], gv * msg[c]);
        }
        return;
    }
    for (int64_t c = c0; c < c1; ++c) {
        const float * wg = (const float *) (wg_base + c * wg_nb1);
        const float * wf = (const float *) (wf_base + c * wf_nb1);
        const float gv = fast_tanh_scalar_avx2(dot_f32_avx2(wg, gate, rank));
        const float fv = fast_tanh_scalar_avx2(dot_f32_avx2(wf, gate, rank));
        out[c] = std::fma(1.0f - fv, cur[c], gv * msg[c]);
    }
}
#endif

static inline void fused_loop_ctrl_down_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) userdata;
    const struct ggml_tensor * cur    = dst->src[0];
    const struct ggml_tensor * msg    = dst->src[1];
    const struct ggml_tensor * w_down = dst->src[2];
    const int64_t d        = cur->ne[0];
    const int64_t rank     = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
#if MODCHIP_INK2_HAS_AVX512_TARGET
    const bool use_avx512  = has_avx512f();
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
    const bool use_avx2    = has_avx2_fma();
#endif
    const bool nt_pf       = nt_stream_enabled();
    (void) nt_pf;

    const int64_t total_work = n_tokens * rank;
    const int64_t dr = (total_work + nth - 1) / nth;
    const int64_t w0 = dr * ith;
    const int64_t w1 = (w0 + dr < total_work) ? (w0 + dr) : total_work;
    if (w0 >= w1) return;

    int64_t cur_t = -1;
    float inv_c = 1.0f, inv_m = 1.0f;
    for (int64_t idx = w0; idx < w1; ) {
        const int64_t t  = idx / rank;
        const int64_t r0 = idx % rank;
        const int64_t r1 = std::min<int64_t>(rank, r0 + (w1 - idx));
        const float * c_ptr = (const float *) ((const char *) cur->data + t * cur->nb[1]);
        const float * m_ptr = (const float *) ((const char *) msg->data + t * msg->nb[1]);
        float       * o_ptr = (float *)       ((char *)       dst->data + t * dst->nb[1]);
        if (t != cur_t) {
            cur_t = t;
            double sc = 0.0, sm = 0.0;
#if MODCHIP_INK2_HAS_AVX512_TARGET
            if (use_avx512) {
                sc = (double) dot_f32_avx512(c_ptr, c_ptr, d);
                sm = (double) dot_f32_avx512(m_ptr, m_ptr, d);
            } else
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
            if (use_avx2) {
                sc = (double) dot_f32_avx2(c_ptr, c_ptr, d);
                sm = (double) dot_f32_avx2(m_ptr, m_ptr, d);
            } else
#endif
            {
                for (int64_t i = 0; i < d; ++i) {
                    sc += (double) c_ptr[i] * (double) c_ptr[i];
                    sm += (double) m_ptr[i] * (double) m_ptr[i];
                }
            }
            inv_c = 1.0f / std::sqrt((float) (sc / (double) d) + 1e-6f);
            inv_m = 1.0f / std::sqrt((float) (sm / (double) d) + 1e-6f);
        }
#if MODCHIP_INK2_HAS_AVX512_TARGET
        if (use_avx512) {
            fused_loop_ctrl_down_rows_avx512(c_ptr, m_ptr, (const char *) w_down->data, w_down->nb[1], o_ptr, d, r0, r1, inv_c, inv_m, nt_pf);
        } else
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
        if (use_avx2) {
            fused_loop_ctrl_down_rows_avx2(c_ptr, m_ptr, (const char *) w_down->data, w_down->nb[1], o_ptr, d, r0, r1, inv_c, inv_m, nt_pf);
        } else
#endif
        {
            for (int64_t r = r0; r < r1; ++r) {
                const float * wr = (const float *) ((const char *) w_down->data + r * w_down->nb[1]);
                float acc_c = 0.0f, acc_m = 0.0f;
                for (int64_t i = 0; i < d; ++i) {
                    acc_c += wr[i] * c_ptr[i];
                    acc_m += wr[d + i] * m_ptr[i];
                }
                o_ptr[r] = acc_c * inv_c + acc_m * inv_m;
            }
        }
        idx += (r1 - r0);
    }
}

static inline void fused_loop_ctrl_apply_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) userdata;
    const struct ggml_tensor * cur    = dst->src[0];
    const struct ggml_tensor * msg    = dst->src[1];
    const struct ggml_tensor * gate   = dst->src[2];
    const struct ggml_tensor * w_gain = dst->src[3];
    const struct ggml_tensor * w_fgt  = dst->src[4];
    const int64_t d        = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
    const int64_t rank     = gate->ne[0];
#if MODCHIP_INK2_HAS_AVX512_TARGET
    const bool use_avx512  = has_avx512f();
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
    const bool use_avx2    = has_avx2_fma();
#endif
    const bool nt_pf       = nt_stream_enabled();
    (void) nt_pf;

    const int64_t total_work = n_tokens * d;
    const int64_t dc = (total_work + nth - 1) / nth;
    const int64_t w0 = dc * ith;
    const int64_t w1 = (w0 + dc < total_work) ? (w0 + dc) : total_work;
    if (w0 >= w1) return;

    for (int64_t idx = w0; idx < w1; ) {
        const int64_t t  = idx / d;
        const int64_t c0 = idx % d;
        const int64_t c1 = std::min<int64_t>(d, c0 + (w1 - idx));
        const float * c_ptr = (const float *) ((const char *) cur->data  + t * cur->nb[1]);
        const float * m_ptr = (const float *) ((const char *) msg->data  + t * msg->nb[1]);
        const float * g_ptr = (const float *) ((const char *) gate->data + t * gate->nb[1]);
        float       * o_ptr = (float *)       ((char *)       dst->data  + t * dst->nb[1]);
#if MODCHIP_INK2_HAS_AVX512_TARGET
        if (use_avx512) {
            fused_loop_ctrl_apply_rows_avx512(
                c_ptr, m_ptr, g_ptr,
                (const char *) w_gain->data, w_gain->nb[1],
                (const char *) w_fgt->data,  w_fgt->nb[1],
                o_ptr, rank, c0, c1, nt_pf);
        } else
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
        if (use_avx2) {
            fused_loop_ctrl_apply_rows_avx2(
                c_ptr, m_ptr, g_ptr,
                (const char *) w_gain->data, w_gain->nb[1],
                (const char *) w_fgt->data,  w_fgt->nb[1],
                o_ptr, rank, c0, c1, nt_pf);
        } else
#endif
        {
            for (int64_t c = c0; c < c1; ++c) {
                const float * wg = (const float *) ((const char *) w_gain->data + c * w_gain->nb[1]);
                const float * wf = (const float *) ((const char *) w_fgt->data  + c * w_fgt->nb[1]);
                float gr = 0.0f, fr = 0.0f;
                for (int64_t k = 0; k < rank; ++k) {
                    gr += wg[k] * g_ptr[k];
                    fr += wf[k] * g_ptr[k];
                }
                const float gv = std::tanh(gr);
                const float fv = std::tanh(fr);
                o_ptr[c] = std::fma(1.0f - fv, c_ptr[c], gv * m_ptr[c]);
            }
        }
        idx += (c1 - c0);
    }
}

// =============================================================================
// 11. Fused Multi-Output Q8_0 GEMV for N=1 Decode (Zero quantize barrier,
//     L1d precomputed y_vec / y_bias / y_d_vec, F16C _cvtsh_ss, 1 vpdpbusd/64w,
//     optional fused softcap + unpad for lm_head matching N>1 fast_tanh).
// =============================================================================
struct Q8BlkRaw {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(Q8BlkRaw) == 34, "Q8_0 block ABI must be 34 bytes");

struct FusedQ8MultiParams {
    int   n_mats;
    float softcap; // 0.0f = disabled
};

inline void * intern_q8_multi_params(int n_mats, float softcap) {
    static std::mutex mtx;
    static std::deque<FusedQ8MultiParams> slots;
    const FusedQ8MultiParams cand{ n_mats, softcap };
    return intern_append_only(mtx, slots, cand, [](const FusedQ8MultiParams & a, const FusedQ8MultiParams & b) {
        return a.n_mats == b.n_mats && a.softcap == b.softcap;
    });
}

#if MODCHIP_INK2_HAS_AVX512_TARGET
#define MODCHIP_AVX512_VNNI_FN     __attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni,f16c,fma"), noinline))
#define MODCHIP_AVX512_VNNI_INLINE __attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni,f16c,fma"), always_inline)) static inline

MODCHIP_AVX512_VNNI_INLINE
void quant_blk32_avx512(const float * src, int8_t * dst_qs, float & out_d) {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512 c_min127  = _mm512_set1_ps(-127.0f);
    const __m512 c_max127  = _mm512_set1_ps(127.0f);
    const __m512 v0 = _mm512_loadu_ps(src);
    const __m512 v1 = _mm512_loadu_ps(src + 16);
    const __m512 a0 = _mm512_andnot_ps(sign_mask, v0);
    const __m512 a1 = _mm512_andnot_ps(sign_mask, v1);
    const float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
    const float d    = amax / 127.0f;
    const uint16_t d16 = _cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT);
    out_d = _cvtsh_ss(d16);
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const __m512 vid = _mm512_set1_ps(id);
    // Use saturated pack so NaN/out-of-range matches upstream quantize_row_q8_0 saturation (-128)
    const __m512i q0 = _mm512_cvtps_epi32(_mm512_min_ps(c_max127, _mm512_max_ps(c_min127, _mm512_mul_ps(v0, vid))));
    const __m512i q1 = _mm512_cvtps_epi32(_mm512_min_ps(c_max127, _mm512_max_ps(c_min127, _mm512_mul_ps(v1, vid))));
    _mm_storeu_si128((__m128i *) (dst_qs +  0), _mm512_cvtsepi32_epi8(q0));
    _mm_storeu_si128((__m128i *) (dst_qs + 16), _mm512_cvtsepi32_epi8(q1));
}

MODCHIP_AVX512_VNNI_FN
static inline void fused_q8_multi_mm_avx512vnni(
        const float * x_f32, int64_t K,
        const char * const * w_bases, const size_t * w_nb1s, const int64_t * w_rows, int n_mats,
        float * out, int64_t row_start, int64_t row_end,
        float softcap, bool nt_pf) {
    const int nb  = (int) (K / 32);
    const int nb2 = nb / 2;

    alignas(64) __m512i y_vec[128];
    alignas(64) __m512i y_bias[128];
    alignas(64) __m512  y_d_vec[128];
    alignas(32) int8_t  y_tail_qs[32];
    float               y_tail_d = 0.0f;

    const __m512i zero512     = _mm512_setzero_si512();
    const __m512i bias128_512 = _mm512_set1_epi8((char) 0x80);

    alignas(64) int8_t tmp64[64];
    for (int b = 0; b < nb2; ++b) {
        float d0 = 0.0f, d1 = 0.0f;
        quant_blk32_avx512(x_f32 + (2 * b + 0) * 32, tmp64 +  0, d0);
        quant_blk32_avx512(x_f32 + (2 * b + 1) * 32, tmp64 + 32, d1);
        const __m512i qy = _mm512_load_si512((const __m512i *) tmp64);
        y_vec[b]   = qy;
        y_bias[b]  = _mm512_sub_epi32(zero512, _mm512_dpbusd_epi32(zero512, bias128_512, qy));
        y_d_vec[b] = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0)), _mm256_set1_ps(d1), 1);
    }
    if (nb & 1) {
        quant_blk32_avx512(x_f32 + (nb - 1) * 32, y_tail_qs, y_tail_d);
    }

    const float inv_cap = (softcap != 0.0f) ? (1.0f / softcap) : 0.0f;

    int64_t mat_offset = 0;
    for (int m = 0; m < n_mats; ++m) {
        const int64_t m_rows = w_rows[m];
        const int64_t g0 = std::max<int64_t>(row_start, mat_offset);
        const int64_t g1 = std::min<int64_t>(row_end,   mat_offset + m_rows);
        if (g0 < g1) {
            const char * base = w_bases[m];
            const size_t nb1  = w_nb1s[m];
            for (int64_t g = g0; g < g1; ++g) {
                const int64_t r = g - mat_offset;
                const Q8BlkRaw * x = (const Q8BlkRaw *) (base + r * nb1);
                if (nt_pf && g + 1 < g1) {
                    const char * nx = base + (r + 1) * nb1;
                    _mm_prefetch(nx,       _MM_HINT_NTA);
                    if (nb1 > 64)  _mm_prefetch(nx + 64,  _MM_HINT_NTA);
                    if (nb1 > 128) _mm_prefetch(nx + 128, _MM_HINT_NTA);
                    if (nb1 > 192) _mm_prefetch(nx + 192, _MM_HINT_NTA);
                }
                __m512 acc = _mm512_setzero_ps();
                for (int b = 0; b < nb2; ++b) {
                    if (nt_pf && b + 6 < nb2) {
                        _mm_prefetch((const char *) &x[2 * (b + 6)], _MM_HINT_NTA);
                    }
                    const __m512i qx01 = _mm512_inserti64x4(
                            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[2 * b + 0].qs)),
                            _mm256_loadu_si256((const __m256i *) x[2 * b + 1].qs), 1);
                    const __m512i u01  = _mm512_xor_si512(qx01, bias128_512);
                    const __m512i p01  = _mm512_dpbusd_epi32(y_bias[b], u01, y_vec[b]);
                    const __m512  vdx  = _mm512_insertf32x8(
                            _mm512_castps256_ps512(_mm256_set1_ps(_cvtsh_ss(x[2 * b + 0].d))),
                            _mm256_set1_ps(_cvtsh_ss(x[2 * b + 1].d)), 1);
                    acc = _mm512_fmadd_ps(_mm512_mul_ps(vdx, y_d_vec[b]), _mm512_cvtepi32_ps(p01), acc);
                }
                float sum = _mm512_reduce_add_ps(acc);
                if (nb & 1) {
                    const Q8BlkRaw & xb = x[nb - 1];
                    int32_t isum = 0;
                    for (int j = 0; j < 32; ++j) isum += (int32_t) xb.qs[j] * (int32_t) y_tail_qs[j];
                    sum += _cvtsh_ss(xb.d) * y_tail_d * (float) isum;
                }
                if (softcap != 0.0f) {
                    // Identical fast_tanh as N>1 fused_softcap_unpad_op -> batch-size deterministic!
                    sum = softcap * fast_tanh_scalar_avx512(sum * inv_cap);
                }
                out[g] = sum;
            }
        }
        mat_offset += m_rows;
    }
}
#endif

#if MODCHIP_INK2_HAS_AVXVNNI_TARGET
MODCHIP_AVXVNNI_INLINE
__m256i quant_blk32_avx2(const float * src, float & out_d) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 c_min127  = _mm256_set1_ps(-127.0f);
    const __m256 c_max127  = _mm256_set1_ps(127.0f);
    const __m256 v0 = _mm256_loadu_ps(src +  0);
    const __m256 v1 = _mm256_loadu_ps(src +  8);
    const __m256 v2 = _mm256_loadu_ps(src + 16);
    const __m256 v3 = _mm256_loadu_ps(src + 24);
    const __m256 m01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
    const __m256 m23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
    const float amax = hmax256_ps(_mm256_max_ps(m01, m23));
    const float d    = amax / 127.0f;
    const uint16_t d16 = _cvtss_sh(d, _MM_FROUND_TO_NEAREST_INT);
    out_d = _cvtsh_ss(d16);
    const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
    const __m256 vid = _mm256_set1_ps(id);
    const __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(c_max127, _mm256_max_ps(c_min127, _mm256_mul_ps(v0, vid))));
    const __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(c_max127, _mm256_max_ps(c_min127, _mm256_mul_ps(v1, vid))));
    const __m256i q2 = _mm256_cvtps_epi32(_mm256_min_ps(c_max127, _mm256_max_ps(c_min127, _mm256_mul_ps(v2, vid))));
    const __m256i q3 = _mm256_cvtps_epi32(_mm256_min_ps(c_max127, _mm256_max_ps(c_min127, _mm256_mul_ps(v3, vid))));
    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
    const __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
    const __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
    return _mm256_set_m128i(_mm_packs_epi16(p2, p3), _mm_packs_epi16(p0, p1));
}

MODCHIP_AVXVNNI_FN
static inline void fused_q8_multi_mm_avxvnni(
        const float * x_f32, int64_t K,
        const char * const * w_bases, const size_t * w_nb1s, const int64_t * w_rows, int n_mats,
        float * out, int64_t row_start, int64_t row_end,
        float softcap, bool nt_pf) {
    const int nb = (int) (K / 32);

    alignas(32) __m256i y_vec[256];
    alignas(32) __m256i y_bias[256];
    alignas(32) float   y_d[256];

    const __m256i zero256     = _mm256_setzero_si256();
    const __m256i bias128_256 = _mm256_set1_epi8((char) 0x80);

    for (int b = 0; b < nb; ++b) {
        const __m256i qy = quant_blk32_avx2(x_f32 + b * 32, y_d[b]);
        y_vec[b]  = qy;
        y_bias[b] = _mm256_sub_epi32(zero256, _mm256_dpbusd_avx_epi32(zero256, bias128_256, qy));
    }

    const float inv_cap = (softcap != 0.0f) ? (1.0f / softcap) : 0.0f;

    int64_t mat_offset = 0;
    for (int m = 0; m < n_mats; ++m) {
        const int64_t m_rows = w_rows[m];
        const int64_t g0 = std::max<int64_t>(row_start, mat_offset);
        const int64_t g1 = std::min<int64_t>(row_end,   mat_offset + m_rows);
        if (g0 < g1) {
            const char * base = w_bases[m];
            const size_t nb1  = w_nb1s[m];
            for (int64_t g = g0; g < g1; ++g) {
                const int64_t r = g - mat_offset;
                const Q8BlkRaw * x = (const Q8BlkRaw *) (base + r * nb1);
                if (nt_pf && g + 1 < g1) {
                    const char * nx = base + (r + 1) * nb1;
                    _mm_prefetch(nx, _MM_HINT_NTA);
                    if (nb1 > 64)  _mm_prefetch(nx + 64,  _MM_HINT_NTA);
                    if (nb1 > 128) _mm_prefetch(nx + 128, _MM_HINT_NTA);
                    if (nb1 > 192) _mm_prefetch(nx + 192, _MM_HINT_NTA);
                }
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();
                int b = 0;
                for (; b + 3 < nb; b += 4) {
                    if (nt_pf && b + 12 < nb) {
                        _mm_prefetch((const char *) &x[b + 12], _MM_HINT_NTA);
                    }
                    const __m256i qx0 = _mm256_loadu_si256((const __m256i *) x[b + 0].qs);
                    const __m256i qx1 = _mm256_loadu_si256((const __m256i *) x[b + 1].qs);
                    const __m256i qx2 = _mm256_loadu_si256((const __m256i *) x[b + 2].qs);
                    const __m256i qx3 = _mm256_loadu_si256((const __m256i *) x[b + 3].qs);
                    const __m256i p0  = _mm256_dpbusd_avx_epi32(y_bias[b + 0], _mm256_xor_si256(qx0, bias128_256), y_vec[b + 0]);
                    const __m256i p1  = _mm256_dpbusd_avx_epi32(y_bias[b + 1], _mm256_xor_si256(qx1, bias128_256), y_vec[b + 1]);
                    const __m256i p2  = _mm256_dpbusd_avx_epi32(y_bias[b + 2], _mm256_xor_si256(qx2, bias128_256), y_vec[b + 2]);
                    const __m256i p3  = _mm256_dpbusd_avx_epi32(y_bias[b + 3], _mm256_xor_si256(qx3, bias128_256), y_vec[b + 3]);
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b + 0].d) * y_d[b + 0]), _mm256_cvtepi32_ps(p0), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b + 1].d) * y_d[b + 1]), _mm256_cvtepi32_ps(p1), acc1);
                    acc2 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b + 2].d) * y_d[b + 2]), _mm256_cvtepi32_ps(p2), acc2);
                    acc3 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b + 3].d) * y_d[b + 3]), _mm256_cvtepi32_ps(p3), acc3);
                }
                for (; b + 1 < nb; b += 2) {
                    const __m256i qx0 = _mm256_loadu_si256((const __m256i *) x[b + 0].qs);
                    const __m256i qx1 = _mm256_loadu_si256((const __m256i *) x[b + 1].qs);
                    const __m256i p0  = _mm256_dpbusd_avx_epi32(y_bias[b + 0], _mm256_xor_si256(qx0, bias128_256), y_vec[b + 0]);
                    const __m256i p1  = _mm256_dpbusd_avx_epi32(y_bias[b + 1], _mm256_xor_si256(qx1, bias128_256), y_vec[b + 1]);
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b + 0].d) * y_d[b + 0]), _mm256_cvtepi32_ps(p0), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b + 1].d) * y_d[b + 1]), _mm256_cvtepi32_ps(p1), acc1);
                }
                for (; b < nb; ++b) {
                    const __m256i qx0 = _mm256_loadu_si256((const __m256i *) x[b].qs);
                    const __m256i p0  = _mm256_dpbusd_avx_epi32(y_bias[b], _mm256_xor_si256(qx0, bias128_256), y_vec[b]);
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b].d) * y_d[b]), _mm256_cvtepi32_ps(p0), acc0);
                }
                float sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
                if (softcap != 0.0f) {
                    sum = softcap * fast_tanh_scalar_avx2(sum * inv_cap);
                }
                out[g] = sum;
            }
        }
        mat_offset += m_rows;
    }
}
#endif

static inline void fused_q8_multi_mm_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const FusedQ8MultiParams * p = (const FusedQ8MultiParams *) userdata;
    const struct ggml_tensor * x_t = dst->src[0];
    const int n_mats  = p->n_mats;
    GGML_ASSERT(n_mats > 0 && n_mats <= 7);
    const int64_t K   = x_t->ne[0];
    const int64_t M   = dst->ne[0];

    const int64_t dr = (M + nth - 1) / nth;
    const int64_t r0 = dr * ith;
    const int64_t r1 = std::min<int64_t>(M, r0 + dr);
    if (r0 >= r1) return;

    const char * w_bases[7];
    size_t       w_nb1s[7];
    int64_t      w_rows[7];
    int64_t      rem = M;
    for (int m = 0; m < n_mats; ++m) {
        const struct ggml_tensor * wm = dst->src[1 + m];
        w_bases[m] = (const char *) wm->data;
        w_nb1s[m]  = wm->nb[1];
        w_rows[m]  = std::min<int64_t>(wm->ne[1], rem);
        rem -= w_rows[m];
    }

#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512_vnni() && K <= 8192 && (K % 32) == 0) {
        fused_q8_multi_mm_avx512vnni(
            (const float *) x_t->data, K,
            w_bases, w_nb1s, w_rows, n_mats,
            (float *) dst->data, r0, r1,
            p->softcap, nt_stream_enabled());
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVXVNNI_TARGET
    if (has_avx_vnni() && K <= 8192 && (K % 32) == 0) {
        fused_q8_multi_mm_avxvnni(
            (const float *) x_t->data, K,
            w_bases, w_nb1s, w_rows, n_mats,
            (float *) dst->data, r0, r1,
            p->softcap, nt_stream_enabled());
        return;
    }
#endif

    // Scalar fallback (used when invoked directly by standalone/NO_SIMD unit tests)
    const int nb = (int) (K / 32);
    const float * xf = (const float *) x_t->data;
    std::vector<int8_t> y_qs_vec((size_t) nb * 32);
    std::vector<float>  y_d_vec_sc((size_t) nb);
    int8_t * y_qs = y_qs_vec.data();
    float  * y_d  = y_d_vec_sc.data();
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xf[b * 32 + j]));
        const float d = amax / 127.0f;
        y_d[b] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        for (int j = 0; j < 32; ++j) {
            int v = (int) std::lrintf(xf[b * 32 + j] * id);
            y_qs[b * 32 + j] = (int8_t) std::max(-127, std::min(127, v));
        }
    }
    const float inv_cap = (p->softcap != 0.0f) ? (1.0f / p->softcap) : 0.0f;
    float * out = (float *) dst->data;
    int64_t mat_offset = 0;
    for (int m = 0; m < n_mats; ++m) {
        const int64_t g0 = std::max<int64_t>(r0, mat_offset);
        const int64_t g1 = std::min<int64_t>(r1, mat_offset + w_rows[m]);
        for (int64_t g = g0; g < g1; ++g) {
            const Q8BlkRaw * x = (const Q8BlkRaw *) (w_bases[m] + (g - mat_offset) * w_nb1s[m]);
            float sum = 0.0f;
            for (int b = 0; b < nb; ++b) {
                int32_t isum = 0;
                for (int j = 0; j < 32; ++j) isum += (int32_t) x[b].qs[j] * (int32_t) y_qs[b * 32 + j];
                sum += ggml_fp16_to_fp32(x[b].d) * y_d[b] * (float) isum;
            }
            if (p->softcap != 0.0f) sum = p->softcap * std::tanh(sum * inv_cap);
            out[g] = sum;
        }
        mat_offset += w_rows[m];
    }
}


// =============================================================================
// 12. Fused N=1 MoE Pipeline for Inkling-2 (IQ4_NL & MXFP4)
//     route_pack uses GGML_TYPE_I32 (native int32 eids in [0..K-1], weight bit-
//     copies in [K..2K-1]) to avoid denormal F32 values in graph tensors.
// =============================================================================
struct Iq4NlBlkRaw {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(Iq4NlBlkRaw) == 18, "IQ4_NL block ABI must be 18 bytes");

struct MxFp4BlkRaw {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(MxFp4BlkRaw) == 17, "MXFP4 block ABI must be 17 bytes");

static inline float mc_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    float res;
    std::memcpy(&res, &bits, sizeof(float));
    return res;
}

static inline float mc_route_pack_weight(const int32_t * route_pack, int k_used, int e) {
    float w = 0.0f;
    std::memcpy(&w, &route_pack[k_used + e], sizeof(float));
    return w;
}

static const int8_t MC_KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
static const int8_t MC_KVALUES_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

struct MoeTopkPackParams {
    int   k_used;
    int   norm_w;
    float norm_eps;
    float w_scale;
    int   in_probs; // src[0] holds the probabilities (fused_moe_router_probs_f32_n1_op), not the logits
};

inline void * intern_moe_topk_pack_params(int k_used, int norm_w, float norm_eps, float w_scale, int in_probs = 0) {
    static std::mutex mtx;
    static std::deque<MoeTopkPackParams> slots;
    const MoeTopkPackParams cand{ k_used, norm_w, norm_eps, w_scale, in_probs };
    return intern_append_only(mtx, slots, cand, [](const MoeTopkPackParams & a, const MoeTopkPackParams & b) {
        return a.k_used == b.k_used && a.norm_w == b.norm_w && a.norm_eps == b.norm_eps && a.w_scale == b.w_scale &&
               a.in_probs == b.in_probs;
    });
}

// modchip: the decode router writes 1/(1 + exp(-logit)) for its rows, the expression of fused_moe_topk_pack_n1_op, so
// the 128 expf calls run on every thread instead of the single thread of the top-k op. Same values.
// MODCHIP_INK2_ROUTER_PROBS=0 off; unset or 1: on for hosts without AVX-512; 2: everywhere.
inline bool router_probs_enabled() {
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_ROUTER_PROBS");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v == 2 || (v == 1 && !has_avx512f());
    }();
    return en;
}

// modchip: with more than one token the Q/K/V inputs of a layer stay strided views of the mix output, read by the fused
// controller and rms norm ops through their row strides; the non-fused paths still copy them. Same values.
// MODCHIP_INK2_MIX_VIEWS=0 off; unset or 1: on for hosts without AVX-512; 2: everywhere.
inline bool mix_views_enabled() {
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_MIX_VIEWS");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v == 2 || (v == 1 && !has_avx512f());
    }();
    return en;
}

// Op 1: Fused F32 Router GEMV [K -> M] for N=1
static inline void fused_moe_router_f32_n1_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) userdata;
    const struct ggml_tensor * x_t = dst->src[0];
    const struct ggml_tensor * w_t = dst->src[1];
    const int64_t K = x_t->ne[0];
    const int64_t M = dst->ne[0];
    const int64_t dr = (M + nth - 1) / nth;
    const int64_t r0 = dr * ith;
    const int64_t r1 = std::min<int64_t>(M, r0 + dr);
    if (r0 >= r1) return;

    const float * xf = (const float *) x_t->data;
    const char  * wb = (const char *)  w_t->data;
    const size_t nb1 = w_t->nb[1];
    float       * out = (float *) dst->data;
#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512f()) {
        for (int64_t r = r0; r < r1; ++r) {
            out[r] = dot_f32_avx512((const float *) (wb + r * nb1), xf, K);
        }
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVX2_TARGET
    if (has_avx2_fma()) {
        for (int64_t r = r0; r < r1; ++r) {
            out[r] = dot_f32_avx2((const float *) (wb + r * nb1), xf, K);
        }
        return;
    }
#endif
    for (int64_t r = r0; r < r1; ++r) {
        const float * wr = (const float *) (wb + r * nb1);
        float sum = 0.0f;
        for (int64_t i = 0; i < K; ++i) sum += wr[i] * xf[i];
        out[r] = sum;
    }
}

// the router above, then the sigmoid of its rows as fused_moe_topk_pack_n1_op computes it (see router_probs_enabled)
static inline void fused_moe_router_probs_f32_n1_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    fused_moe_router_f32_n1_op(dst, ith, nth, userdata);
    const int64_t M  = dst->ne[0];
    const int64_t dr = (M + nth - 1) / nth;
    const int64_t r0 = dr * ith;
    const int64_t r1 = std::min<int64_t>(M, r0 + dr);
    float * out = (float *) dst->data;
    for (int64_t r = r0; r < r1; ++r) {
        out[r] = 1.0f / (1.0f + std::exp(-out[r]));
    }
}

// Op 2: Sigmoid + optional bias + Top-K + Norm + Scale -> packed [2 * k_used] I32 (n_tasks = 1)
static inline void fused_moe_topk_pack_n1_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) nth;
    if (ith != 0) return;
    const MoeTopkPackParams * p = (const MoeTopkPackParams *) userdata;
    const struct ggml_tensor * logits = dst->src[0];
    const struct ggml_tensor * bias   = dst->src[1];
    const int64_t n_expert = logits->ne[0];
    GGML_ASSERT(p->k_used > 0 && p->k_used <= 64 && n_expert >= p->k_used && n_expert <= 512);
    const int K = p->k_used;

    const float * lg = (const float *) logits->data;
    const float * bp = bias ? (const float *) bias->data : nullptr;

    float probs[512];
    const int n_exp = (int) n_expert;
    for (int e = 0; e < n_exp; ++e) {
        probs[e] = p->in_probs ? lg[e] : 1.0f / (1.0f + std::exp(-lg[e]));
    }

    auto is_better = [](float a, float b) -> bool {
        if (std::isnan(a)) return false;
        if (std::isnan(b)) return true;
        return a > b;
    };

    float   top_v[64];
    int32_t top_i[64];
    for (int j = 0; j < K; ++j) { top_v[j] = -INFINITY; top_i[j] = 0; }
    int filled = 0;
    for (int32_t e = 0; e < n_exp; ++e) {
        const float v = bp ? (probs[e] + bp[e]) : probs[e];
        if (filled < K) {
            int pos = filled++;
            while (pos > 0 && is_better(v, top_v[pos - 1])) {
                top_v[pos] = top_v[pos - 1]; top_i[pos] = top_i[pos - 1]; --pos;
            }
            top_v[pos] = v; top_i[pos] = e;
        } else if (is_better(v, top_v[K - 1])) {
            int pos = K - 1;
            while (pos > 0 && is_better(v, top_v[pos - 1])) {
                top_v[pos] = top_v[pos - 1]; top_i[pos] = top_i[pos - 1]; --pos;
            }
            top_v[pos] = v; top_i[pos] = e;
        }
    }

    float wsum = 0.0f;
    float wvals[64];
    for (int j = 0; j < K; ++j) {
        const float w = probs[top_i[j]];
        wvals[j] = w;
        wsum += w;
    }
    float mul = 1.0f;
    if (p->norm_w) {
        const float denom = (p->norm_eps > 0.0f)
            ? (wsum + p->norm_eps)
            : ((wsum > 6.103515625e-5f) ? wsum : 6.103515625e-5f);
        mul = 1.0f / denom;
    }
    if (p->w_scale != 0.0f) {
        mul *= p->w_scale;
    }

    int32_t * out = (int32_t *) dst->data;
    for (int j = 0; j < K; ++j) {
        out[j] = top_i[j];
        const float wout = wvals[j] * mul;
        std::memcpy(&out[K + j], &wout, sizeof(float));
    }
}

#if MODCHIP_INK2_HAS_AVX512_TARGET
MODCHIP_AVX512_VNNI_INLINE
float dot_iq4_nl_precomp_avx512(
        const Iq4NlBlkRaw * x, int nb, int nb2,
        const __m512i * y_vec, const __m512i * y_bias, const __m512 * y_d_vec,
        const int8_t * y_tail_qs, float y_tail_d,
        __m512i lut512, __m512i m4b512, bool nt_pf) {
    __m512 acc = _mm512_setzero_ps();
    for (int b = 0; b < nb2; ++b) {
        if (nt_pf && b + 8 < nb2) {
            _mm_prefetch((const char *) &x[2 * (b + 8)], _MM_HINT_NTA);
        }
        const __m128i q0 = _mm_loadu_si128((const __m128i *) x[2 * b + 0].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *) x[2 * b + 1].qs);
        const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), _mm_srli_epi16(q0, 4), 1);
        const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(q1), _mm_srli_epi16(q1, 4), 1);
        const __m512i u  = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4b512));
        const __m512i p  = _mm512_dpbusd_epi32(y_bias[b], u, y_vec[b]);
        const __m512 vdx = _mm512_insertf32x8(
                _mm512_castps256_ps512(_mm256_set1_ps(_cvtsh_ss(x[2 * b + 0].d))),
                _mm256_set1_ps(_cvtsh_ss(x[2 * b + 1].d)), 1);
        acc = _mm512_fmadd_ps(_mm512_mul_ps(vdx, y_d_vec[b]), _mm512_cvtepi32_ps(p), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    if (nb & 1) {
        const Iq4NlBlkRaw & xb = x[nb - 1];
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            isum += (int32_t) MC_KVALUES_IQ4NL[xb.qs[j] & 0x0F] * (int32_t) y_tail_qs[j];
            isum += (int32_t) MC_KVALUES_IQ4NL[xb.qs[j] >> 4]   * (int32_t) y_tail_qs[j + 16];
        }
        sum += _cvtsh_ss(xb.d) * y_tail_d * (float) isum;
    }
    return sum;
}

MODCHIP_AVX512_VNNI_INLINE
float dot_mxfp4_precomp_avx512(
        const MxFp4BlkRaw * x, int nb, int nb2,
        const __m512i * y_vec, const __m512i * y_bias, const __m512 * y_d_vec,
        const int8_t * y_tail_qs, float y_tail_d,
        __m512i lut512, __m512i m4b512, bool nt_pf) {
    __m512 acc = _mm512_setzero_ps();
    for (int b = 0; b < nb2; ++b) {
        if (nt_pf && b + 8 < nb2) {
            _mm_prefetch((const char *) &x[2 * (b + 8)], _MM_HINT_NTA);
        }
        const __m128i q0 = _mm_loadu_si128((const __m128i *) x[2 * b + 0].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *) x[2 * b + 1].qs);
        const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), _mm_srli_epi16(q0, 4), 1);
        const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(q1), _mm_srli_epi16(q1, 4), 1);
        const __m512i u  = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4b512));
        const __m512i p  = _mm512_dpbusd_epi32(y_bias[b], u, y_vec[b]);
        const __m512 vdx = _mm512_insertf32x8(
                _mm512_castps256_ps512(_mm256_set1_ps(mc_e8m0_to_fp32_half(x[2 * b + 0].e))),
                _mm256_set1_ps(mc_e8m0_to_fp32_half(x[2 * b + 1].e)), 1);
        acc = _mm512_fmadd_ps(_mm512_mul_ps(vdx, y_d_vec[b]), _mm512_cvtepi32_ps(p), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    if (nb & 1) {
        const MxFp4BlkRaw & xb = x[nb - 1];
        int32_t isum = 0;
        for (int j = 0; j < 16; ++j) {
            isum += (int32_t) MC_KVALUES_MXFP4[xb.qs[j] & 0x0F] * (int32_t) y_tail_qs[j];
            isum += (int32_t) MC_KVALUES_MXFP4[xb.qs[j] >> 4]   * (int32_t) y_tail_qs[j + 16];
        }
        sum += mc_e8m0_to_fp32_half(xb.e) * y_tail_d * (float) isum;
    }
    return sum;
}

MODCHIP_AVX512_VNNI_FN
static inline void fused_moe_gate_up_situ_n1_avx512(
        const float * x_f32, int64_t K,
        const int32_t * route_pack, int64_t n_expert,
        const char * w_base, size_t w_nb1, size_t w_nb2, enum ggml_type w_type,
        float * out, int64_t d_ff, int64_t w0, int64_t w1,
        const SituParams & sp, bool nt_pf) {
    const int nb  = (int) (K / 32);
    const int nb2 = nb / 2;
    const bool is_iq4 = (w_type == GGML_TYPE_IQ4_NL);

    alignas(64) __m512i y_vec[128];
    alignas(64) __m512i y_bias[128];
    alignas(64) __m512  y_d_vec[128];
    alignas(32) int8_t  y_tail_qs[32];
    float               y_tail_d = 0.0f;

    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i m4b512  = _mm512_set1_epi8(0x0f);
    const __m512i bias512 = is_iq4 ? _mm512_set1_epi8((char) 0x80) : _mm512_set1_epi8(16);
    const __m128i lut128  = is_iq4
        ? _mm_xor_si128(_mm_loadu_si128((const __m128i *) MC_KVALUES_IQ4NL), _mm_set1_epi8((char) 0x80))
        : _mm_add_epi8(_mm_loadu_si128((const __m128i *) MC_KVALUES_MXFP4),  _mm_set1_epi8(16));
    const __m512i lut512  = _mm512_broadcast_i32x4(lut128);

    alignas(64) int8_t tmp64[64];
    for (int b = 0; b < nb2; ++b) {
        float d0 = 0.0f, d1 = 0.0f;
        quant_blk32_avx512(x_f32 + (2 * b + 0) * 32, tmp64 +  0, d0);
        quant_blk32_avx512(x_f32 + (2 * b + 1) * 32, tmp64 + 32, d1);
        const __m512i qy = _mm512_load_si512((const __m512i *) tmp64);
        y_vec[b]   = qy;
        y_bias[b]  = _mm512_sub_epi32(zero512, _mm512_dpbusd_epi32(zero512, bias512, qy));
        y_d_vec[b] = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0)), _mm256_set1_ps(d1), 1);
    }
    if (nb & 1) {
        quant_blk32_avx512(x_f32 + (nb - 1) * 32, y_tail_qs, y_tail_d);
    }

    const __m512 vbeta     = _mm512_set1_ps(sp.beta);
    const __m512 vinv_beta = _mm512_set1_ps(sp.inv_beta);
    const __m512 vlb       = _mm512_set1_ps(sp.lb);
    const __m512 vinv_lb   = _mm512_set1_ps(sp.inv_lb);
    const bool has_lb      = (sp.lb > 0.0f);

    alignas(64) float g_buf[256];
    alignas(64) float u_buf[256];

    for (int64_t idx = w0; idx < w1; ) {
        const int64_t e  = idx / d_ff;
        const int64_t j0 = idx % d_ff;
        const int64_t j1 = std::min<int64_t>(d_ff, std::min<int64_t>(j0 + (w1 - idx), j0 + 256));
        const int64_t cnt = j1 - j0;

        const int32_t eid = route_pack[e];
        if (eid < 0 || (int64_t) eid >= n_expert) {
            float * dst_row = out + e * d_ff + j0;
            for (int64_t j = 0; j < cnt; ++j) dst_row[j] = 0.0f;
            idx += cnt;
            continue;
        }
        const char * exp_base = w_base + (int64_t) eid * w_nb2;

        if (is_iq4) {
            for (int64_t j = 0; j < cnt; ++j) {
                if (nt_pf && j + 1 < cnt) {
                    const char * nx = exp_base + (j0 + j + 1) * w_nb1;
                    _mm_prefetch(nx, _MM_HINT_NTA);
                    if (w_nb1 > 64)  _mm_prefetch(nx + 64,  _MM_HINT_NTA);
                    if (w_nb1 > 128) _mm_prefetch(nx + 128, _MM_HINT_NTA);
                }
                g_buf[j] = dot_iq4_nl_precomp_avx512(
                    (const Iq4NlBlkRaw *) (exp_base + (j0 + j) * w_nb1),
                    nb, nb2, y_vec, y_bias, y_d_vec, y_tail_qs, y_tail_d, lut512, m4b512, nt_pf);
            }
            for (int64_t j = 0; j < cnt; ++j) {
                if (nt_pf && j + 1 < cnt) {
                    const char * nx = exp_base + (d_ff + j0 + j + 1) * w_nb1;
                    _mm_prefetch(nx, _MM_HINT_NTA);
                    if (w_nb1 > 64)  _mm_prefetch(nx + 64,  _MM_HINT_NTA);
                    if (w_nb1 > 128) _mm_prefetch(nx + 128, _MM_HINT_NTA);
                }
                u_buf[j] = dot_iq4_nl_precomp_avx512(
                    (const Iq4NlBlkRaw *) (exp_base + (d_ff + j0 + j) * w_nb1),
                    nb, nb2, y_vec, y_bias, y_d_vec, y_tail_qs, y_tail_d, lut512, m4b512, nt_pf);
            }
        } else {
            for (int64_t j = 0; j < cnt; ++j) {
                if (nt_pf && j + 1 < cnt) {
                    const char * nx = exp_base + (j0 + j + 1) * w_nb1;
                    _mm_prefetch(nx, _MM_HINT_NTA);
                    if (w_nb1 > 64)  _mm_prefetch(nx + 64,  _MM_HINT_NTA);
                    if (w_nb1 > 128) _mm_prefetch(nx + 128, _MM_HINT_NTA);
                }
                g_buf[j] = dot_mxfp4_precomp_avx512(
                    (const MxFp4BlkRaw *) (exp_base + (j0 + j) * w_nb1),
                    nb, nb2, y_vec, y_bias, y_d_vec, y_tail_qs, y_tail_d, lut512, m4b512, nt_pf);
            }
            for (int64_t j = 0; j < cnt; ++j) {
                if (nt_pf && j + 1 < cnt) {
                    const char * nx = exp_base + (d_ff + j0 + j + 1) * w_nb1;
                    _mm_prefetch(nx, _MM_HINT_NTA);
                    if (w_nb1 > 64)  _mm_prefetch(nx + 64,  _MM_HINT_NTA);
                    if (w_nb1 > 128) _mm_prefetch(nx + 128, _MM_HINT_NTA);
                }
                u_buf[j] = dot_mxfp4_precomp_avx512(
                    (const MxFp4BlkRaw *) (exp_base + (d_ff + j0 + j) * w_nb1),
                    nb, nb2, y_vec, y_bias, y_d_vec, y_tail_qs, y_tail_d, lut512, m4b512, nt_pf);
            }
        }

        float * dst_row = out + e * d_ff + j0;
        int64_t j = 0;
        for (; j + 15 < cnt; j += 16) {
            const __m512 vg = _mm512_load_ps(g_buf + j);
            __m512 vu       = _mm512_load_ps(u_buf + j);
            __m512 act      = _mm512_mul_ps(_mm512_mul_ps(vbeta, fast_tanh_ps(_mm512_mul_ps(vg, vinv_beta))), fast_sigmoid_ps(vg));
            if (has_lb) {
                vu = _mm512_mul_ps(vlb, fast_tanh_ps(_mm512_mul_ps(vu, vinv_lb)));
            }
            _mm512_storeu_ps(dst_row + j, _mm512_mul_ps(act, vu));
        }
        // Identical fast_tanh/fast_sigmoid in tail -> bit-exact across arbitrary thread counts!
        for (; j < cnt; ++j) {
            const float g = g_buf[j];
            const float u = u_buf[j];
            const float act = (sp.beta * fast_tanh_scalar_avx512(g * sp.inv_beta)) * fast_sigmoid_scalar_avx512(g);
            dst_row[j] = has_lb ? (act * (sp.lb * fast_tanh_scalar_avx512(u * sp.inv_lb))) : (act * u);
        }
        idx += cnt;
    }
}

MODCHIP_AVX512_VNNI_FN
static inline void fused_moe_down_sum_n1_avx512(
        const float * act, int64_t d_ff,
        const int32_t * route_pack, int k_used, int64_t n_expert,
        const char * w_base, size_t w_nb1, size_t w_nb2, enum ggml_type w_type,
        float * out, int64_t r0, int64_t r1, bool nt_pf) {
    const int nb  = (int) (d_ff / 32);
    const int nb2 = nb / 2;
    const bool is_iq4 = (w_type == GGML_TYPE_IQ4_NL);
    const int64_t cnt = r1 - r0;

    alignas(64) __m512i y_vec[128];
    alignas(64) __m512i y_bias[128];
    alignas(64) __m512  y_d_vec[128];
    alignas(32) int8_t  y_tail_qs[32];
    float               y_tail_d = 0.0f;

    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i m4b512  = _mm512_set1_epi8(0x0f);
    const __m512i bias512 = is_iq4 ? _mm512_set1_epi8((char) 0x80) : _mm512_set1_epi8(16);
    const __m128i lut128  = is_iq4
        ? _mm_xor_si128(_mm_loadu_si128((const __m128i *) MC_KVALUES_IQ4NL), _mm_set1_epi8((char) 0x80))
        : _mm_add_epi8(_mm_loadu_si128((const __m128i *) MC_KVALUES_MXFP4),  _mm_set1_epi8(16));
    const __m512i lut512  = _mm512_broadcast_i32x4(lut128);

    alignas(64) float acc_out[4096];
    for (int64_t i = 0; i < cnt; ++i) acc_out[i] = 0.0f;

    alignas(64) int8_t tmp64[64];
    for (int e = 0; e < k_used; ++e) {
        const int32_t eid = route_pack[e];
        if (eid < 0 || (int64_t) eid >= n_expert) continue;
        const float we = mc_route_pack_weight(route_pack, k_used, e);
        const float * ae = act + (int64_t) e * d_ff;

        for (int b = 0; b < nb2; ++b) {
            float d0 = 0.0f, d1 = 0.0f;
            quant_blk32_avx512(ae + (2 * b + 0) * 32, tmp64 +  0, d0);
            quant_blk32_avx512(ae + (2 * b + 1) * 32, tmp64 + 32, d1);
            const __m512i qy = _mm512_load_si512((const __m512i *) tmp64);
            y_vec[b]   = qy;
            y_bias[b]  = _mm512_sub_epi32(zero512, _mm512_dpbusd_epi32(zero512, bias512, qy));
            y_d_vec[b] = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0)), _mm256_set1_ps(d1), 1);
        }
        if (nb & 1) {
            quant_blk32_avx512(ae + (nb - 1) * 32, y_tail_qs, y_tail_d);
        }

        const char * exp_base = w_base + (int64_t) eid * w_nb2;
        if (is_iq4) {
            for (int64_t i = 0; i < cnt; ++i) {
                if (nt_pf && i + 1 < cnt) {
                    const char * nx = exp_base + (r0 + i + 1) * w_nb1;
                    _mm_prefetch(nx, _MM_HINT_NTA);
                    if (w_nb1 > 64)  _mm_prefetch(nx + 64,  _MM_HINT_NTA);
                    if (w_nb1 > 128) _mm_prefetch(nx + 128, _MM_HINT_NTA);
                    if (w_nb1 > 192) _mm_prefetch(nx + 192, _MM_HINT_NTA);
                }
                acc_out[i] += we * dot_iq4_nl_precomp_avx512(
                    (const Iq4NlBlkRaw *) (exp_base + (r0 + i) * w_nb1),
                    nb, nb2, y_vec, y_bias, y_d_vec, y_tail_qs, y_tail_d, lut512, m4b512, nt_pf);
            }
        } else {
            for (int64_t i = 0; i < cnt; ++i) {
                if (nt_pf && i + 1 < cnt) {
                    const char * nx = exp_base + (r0 + i + 1) * w_nb1;
                    _mm_prefetch(nx, _MM_HINT_NTA);
                    if (w_nb1 > 64)  _mm_prefetch(nx + 64,  _MM_HINT_NTA);
                    if (w_nb1 > 128) _mm_prefetch(nx + 128, _MM_HINT_NTA);
                    if (w_nb1 > 192) _mm_prefetch(nx + 192, _MM_HINT_NTA);
                }
                acc_out[i] += we * dot_mxfp4_precomp_avx512(
                    (const MxFp4BlkRaw *) (exp_base + (r0 + i) * w_nb1),
                    nb, nb2, y_vec, y_bias, y_d_vec, y_tail_qs, y_tail_d, lut512, m4b512, nt_pf);
            }
        }
    }
    for (int64_t i = 0; i < cnt; ++i) out[r0 + i] = acc_out[i];
}
#undef MODCHIP_AVX512_VNNI_FN
#undef MODCHIP_AVX512_VNNI_INLINE
#endif

#if MODCHIP_INK2_HAS_AVXVNNI_TARGET
MODCHIP_AVXVNNI_INLINE
float dot_iq4_nl_precomp_avxvnni(
        const Iq4NlBlkRaw * x, int nb,
        const __m256i * y_vec, const __m256i * y_bias, const float * y_d,
        __m256i lut256, __m128i m4b128, bool nt_pf) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        if (nt_pf && b + 12 < nb) {
            _mm_prefetch((const char *) &x[b + 12], _MM_HINT_NTA);
        }
        const __m128i q0 = _mm_loadu_si128((const __m128i *) x[b + 0].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *) x[b + 1].qs);
        const __m128i q2 = _mm_loadu_si128((const __m128i *) x[b + 2].qs);
        const __m128i q3 = _mm_loadu_si128((const __m128i *) x[b + 3].qs);
        const __m256i n0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q0, 4), m4b128), _mm_and_si128(q0, m4b128));
        const __m256i n1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q1, 4), m4b128), _mm_and_si128(q1, m4b128));
        const __m256i n2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q2, 4), m4b128), _mm_and_si128(q2, m4b128));
        const __m256i n3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q3, 4), m4b128), _mm_and_si128(q3, m4b128));
        const __m256i p0 = _mm256_dpbusd_avx_epi32(y_bias[b + 0], _mm256_shuffle_epi8(lut256, n0), y_vec[b + 0]);
        const __m256i p1 = _mm256_dpbusd_avx_epi32(y_bias[b + 1], _mm256_shuffle_epi8(lut256, n1), y_vec[b + 1]);
        const __m256i p2 = _mm256_dpbusd_avx_epi32(y_bias[b + 2], _mm256_shuffle_epi8(lut256, n2), y_vec[b + 2]);
        const __m256i p3 = _mm256_dpbusd_avx_epi32(y_bias[b + 3], _mm256_shuffle_epi8(lut256, n3), y_vec[b + 3]);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b + 0].d) * y_d[b + 0]), _mm256_cvtepi32_ps(p0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b + 1].d) * y_d[b + 1]), _mm256_cvtepi32_ps(p1), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b + 2].d) * y_d[b + 2]), _mm256_cvtepi32_ps(p2), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b + 3].d) * y_d[b + 3]), _mm256_cvtepi32_ps(p3), acc3);
    }
    for (; b + 1 < nb; b += 2) {
        const __m128i q0 = _mm_loadu_si128((const __m128i *) x[b + 0].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *) x[b + 1].qs);
        const __m256i n0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q0, 4), m4b128), _mm_and_si128(q0, m4b128));
        const __m256i n1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q1, 4), m4b128), _mm_and_si128(q1, m4b128));
        const __m256i p0 = _mm256_dpbusd_avx_epi32(y_bias[b + 0], _mm256_shuffle_epi8(lut256, n0), y_vec[b + 0]);
        const __m256i p1 = _mm256_dpbusd_avx_epi32(y_bias[b + 1], _mm256_shuffle_epi8(lut256, n1), y_vec[b + 1]);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b + 0].d) * y_d[b + 0]), _mm256_cvtepi32_ps(p0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b + 1].d) * y_d[b + 1]), _mm256_cvtepi32_ps(p1), acc1);
    }
    for (; b < nb; ++b) {
        const __m128i q0 = _mm_loadu_si128((const __m128i *) x[b].qs);
        const __m256i n0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q0, 4), m4b128), _mm_and_si128(q0, m4b128));
        const __m256i u0 = _mm256_shuffle_epi8(lut256, n0);
        const __m256i p0 = _mm256_dpbusd_avx_epi32(y_bias[b], u0, y_vec[b]);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b].d) * y_d[b]), _mm256_cvtepi32_ps(p0), acc0);
    }
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
}

MODCHIP_AVXVNNI_INLINE
float dot_mxfp4_precomp_avxvnni(
        const MxFp4BlkRaw * x, int nb,
        const __m256i * y_vec, const __m256i * y_bias, const float * y_d,
        __m256i lut256, __m128i m4b128, bool nt_pf) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        if (nt_pf && b + 12 < nb) {
            _mm_prefetch((const char *) &x[b + 12], _MM_HINT_NTA);
        }
        const __m128i q0 = _mm_loadu_si128((const __m128i *) x[b + 0].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *) x[b + 1].qs);
        const __m128i q2 = _mm_loadu_si128((const __m128i *) x[b + 2].qs);
        const __m128i q3 = _mm_loadu_si128((const __m128i *) x[b + 3].qs);
        const __m256i n0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q0, 4), m4b128), _mm_and_si128(q0, m4b128));
        const __m256i n1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q1, 4), m4b128), _mm_and_si128(q1, m4b128));
        const __m256i n2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q2, 4), m4b128), _mm_and_si128(q2, m4b128));
        const __m256i n3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q3, 4), m4b128), _mm_and_si128(q3, m4b128));
        const __m256i p0 = _mm256_dpbusd_avx_epi32(y_bias[b + 0], _mm256_shuffle_epi8(lut256, n0), y_vec[b + 0]);
        const __m256i p1 = _mm256_dpbusd_avx_epi32(y_bias[b + 1], _mm256_shuffle_epi8(lut256, n1), y_vec[b + 1]);
        const __m256i p2 = _mm256_dpbusd_avx_epi32(y_bias[b + 2], _mm256_shuffle_epi8(lut256, n2), y_vec[b + 2]);
        const __m256i p3 = _mm256_dpbusd_avx_epi32(y_bias[b + 3], _mm256_shuffle_epi8(lut256, n3), y_vec[b + 3]);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(mc_e8m0_to_fp32_half(x[b + 0].e) * y_d[b + 0]), _mm256_cvtepi32_ps(p0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(mc_e8m0_to_fp32_half(x[b + 1].e) * y_d[b + 1]), _mm256_cvtepi32_ps(p1), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(mc_e8m0_to_fp32_half(x[b + 2].e) * y_d[b + 2]), _mm256_cvtepi32_ps(p2), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(mc_e8m0_to_fp32_half(x[b + 3].e) * y_d[b + 3]), _mm256_cvtepi32_ps(p3), acc3);
    }
    for (; b + 1 < nb; b += 2) {
        const __m128i q0 = _mm_loadu_si128((const __m128i *) x[b + 0].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *) x[b + 1].qs);
        const __m256i n0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q0, 4), m4b128), _mm_and_si128(q0, m4b128));
        const __m256i n1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q1, 4), m4b128), _mm_and_si128(q1, m4b128));
        const __m256i p0 = _mm256_dpbusd_avx_epi32(y_bias[b + 0], _mm256_shuffle_epi8(lut256, n0), y_vec[b + 0]);
        const __m256i p1 = _mm256_dpbusd_avx_epi32(y_bias[b + 1], _mm256_shuffle_epi8(lut256, n1), y_vec[b + 1]);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(mc_e8m0_to_fp32_half(x[b + 0].e) * y_d[b + 0]), _mm256_cvtepi32_ps(p0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(mc_e8m0_to_fp32_half(x[b + 1].e) * y_d[b + 1]), _mm256_cvtepi32_ps(p1), acc1);
    }
    for (; b < nb; ++b) {
        const __m128i q0 = _mm_loadu_si128((const __m128i *) x[b].qs);
        const __m256i n0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q0, 4), m4b128), _mm_and_si128(q0, m4b128));
        const __m256i u0 = _mm256_shuffle_epi8(lut256, n0);
        const __m256i p0 = _mm256_dpbusd_avx_epi32(y_bias[b], u0, y_vec[b]);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(mc_e8m0_to_fp32_half(x[b].e) * y_d[b]), _mm256_cvtepi32_ps(p0), acc0);
    }
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
}

MODCHIP_AVXVNNI_FN
static inline void fused_moe_gate_up_situ_n1_avxvnni(
        const float * x_f32, int64_t K,
        const int32_t * route_pack, int64_t n_expert,
        const char * w_base, size_t w_nb1, size_t w_nb2, enum ggml_type w_type,
        float * out, int64_t d_ff, int64_t w0, int64_t w1,
        const SituParams & sp, bool nt_pf, int32_t * dyn_ctr = nullptr, int64_t dyn_chunk = 0) {
    const int nb     = (int) (K / 32);
    const bool is_iq4 = (w_type == GGML_TYPE_IQ4_NL);

    alignas(32) __m256i y_vec[256];
    alignas(32) __m256i y_bias[256];
    alignas(32) float   y_d[256];

    const __m256i zero256 = _mm256_setzero_si256();
    const __m128i m4b128  = _mm_set1_epi8(0x0f);
    const __m256i bias256 = is_iq4 ? _mm256_set1_epi8((char) 0x80) : _mm256_set1_epi8(16);
    const __m128i lut128  = is_iq4
        ? _mm_xor_si128(_mm_loadu_si128((const __m128i *) MC_KVALUES_IQ4NL), _mm_set1_epi8((char) 0x80))
        : _mm_add_epi8(_mm_loadu_si128((const __m128i *) MC_KVALUES_MXFP4),  _mm_set1_epi8(16));
    const __m256i lut256  = _mm256_set_m128i(lut128, lut128);

    for (int b = 0; b < nb; ++b) {
        const __m256i qy = quant_blk32_avx2(x_f32 + b * 32, y_d[b]);
        y_vec[b]  = qy;
        y_bias[b] = _mm256_sub_epi32(zero256, _mm256_dpbusd_avx_epi32(zero256, bias256, qy));
    }

    const __m256 vbeta     = _mm256_set1_ps(sp.beta);
    const __m256 vinv_beta = _mm256_set1_ps(sp.inv_beta);
    const __m256 vlb       = _mm256_set1_ps(sp.lb);
    const __m256 vinv_lb   = _mm256_set1_ps(sp.inv_lb);
    const bool has_lb      = (sp.lb > 0.0f);

    alignas(32) float g_buf[256];
    alignas(32) float u_buf[256];

    // modchip: with dyn_ctr the threads take chunks of dyn_chunk outputs from a shared counter, so the P-cores
    // take more of them; every output is computed the same way in any chunk
    int64_t r_w0 = w0, r_w1 = w1;
    for (;;) {
        if (dyn_ctr) {
            r_w0 = dyn_next(dyn_ctr, dyn_chunk);
            if (r_w0 >= w1) {
                break;
            }
            r_w1 = std::min<int64_t>(w1, r_w0 + dyn_chunk);
        }
        for (int64_t idx = r_w0; idx < r_w1; ) {
            const int64_t e  = idx / d_ff;
            const int64_t j0 = idx % d_ff;
            const int64_t j1 = std::min<int64_t>(d_ff, std::min<int64_t>(j0 + (r_w1 - idx), j0 + 256));
            const int64_t cnt = j1 - j0;

            const int32_t eid = route_pack[e];
            if (eid < 0 || (int64_t) eid >= n_expert) {
                float * dst_row = out + e * d_ff + j0;
                for (int64_t j = 0; j < cnt; ++j) dst_row[j] = 0.0f;
                idx += cnt;
                continue;
            }
            const char * exp_base = w_base + (int64_t) eid * w_nb2;

            if (is_iq4) {
                for (int64_t j = 0; j < cnt; ++j) {
                    g_buf[j] = dot_iq4_nl_precomp_avxvnni(
                        (const Iq4NlBlkRaw *) (exp_base + (j0 + j) * w_nb1),
                        nb, y_vec, y_bias, y_d, lut256, m4b128, nt_pf);
                }
                for (int64_t j = 0; j < cnt; ++j) {
                    u_buf[j] = dot_iq4_nl_precomp_avxvnni(
                        (const Iq4NlBlkRaw *) (exp_base + (d_ff + j0 + j) * w_nb1),
                        nb, y_vec, y_bias, y_d, lut256, m4b128, nt_pf);
                }
            } else {
                for (int64_t j = 0; j < cnt; ++j) {
                    g_buf[j] = dot_mxfp4_precomp_avxvnni(
                        (const MxFp4BlkRaw *) (exp_base + (j0 + j) * w_nb1),
                        nb, y_vec, y_bias, y_d, lut256, m4b128, nt_pf);
                }
                for (int64_t j = 0; j < cnt; ++j) {
                    u_buf[j] = dot_mxfp4_precomp_avxvnni(
                        (const MxFp4BlkRaw *) (exp_base + (d_ff + j0 + j) * w_nb1),
                        nb, y_vec, y_bias, y_d, lut256, m4b128, nt_pf);
                }
            }

            float * dst_row = out + e * d_ff + j0;
            int64_t j = 0;
            for (; j + 7 < cnt; j += 8) {
                const __m256 vg = _mm256_loadu_ps(g_buf + j);
                __m256 vu       = _mm256_loadu_ps(u_buf + j);
                __m256 act      = _mm256_mul_ps(_mm256_mul_ps(vbeta, fast_tanh_ps_avx2(_mm256_mul_ps(vg, vinv_beta))), fast_sigmoid_ps_avx2(vg));
                if (has_lb) {
                    vu = _mm256_mul_ps(vlb, fast_tanh_ps_avx2(_mm256_mul_ps(vu, vinv_lb)));
                }
                _mm256_storeu_ps(dst_row + j, _mm256_mul_ps(act, vu));
            }
            for (; j < cnt; ++j) {
                const float g = g_buf[j];
                const float u = u_buf[j];
                const float act = (sp.beta * fast_tanh_scalar_avx2(g * sp.inv_beta)) * fast_sigmoid_scalar_avx2(g);
                dst_row[j] = has_lb ? (act * (sp.lb * fast_tanh_scalar_avx2(u * sp.inv_lb))) : (act * u);
            }
            idx += cnt;
        }
        if (!dyn_ctr) {
            break;
        }
    }
}

MODCHIP_AVXVNNI_FN
static inline void fused_moe_down_sum_n1_avxvnni(
        const float * act, int64_t d_ff,
        const int32_t * route_pack, int k_used, int64_t n_expert,
        const char * w_base, size_t w_nb1, size_t w_nb2, enum ggml_type w_type,
        float * out, int64_t r0, int64_t r1, bool nt_pf) {
    const int nb      = (int) (d_ff / 32);
    const bool is_iq4 = (w_type == GGML_TYPE_IQ4_NL);
    const int64_t cnt = r1 - r0;

    alignas(32) __m256i y_vec[256];
    alignas(32) __m256i y_bias[256];
    alignas(32) float   y_d[256];

    const __m256i zero256 = _mm256_setzero_si256();
    const __m128i m4b128  = _mm_set1_epi8(0x0f);
    const __m256i bias256 = is_iq4 ? _mm256_set1_epi8((char) 0x80) : _mm256_set1_epi8(16);
    const __m128i lut128  = is_iq4
        ? _mm_xor_si128(_mm_loadu_si128((const __m128i *) MC_KVALUES_IQ4NL), _mm_set1_epi8((char) 0x80))
        : _mm_add_epi8(_mm_loadu_si128((const __m128i *) MC_KVALUES_MXFP4),  _mm_set1_epi8(16));
    const __m256i lut256  = _mm256_set_m128i(lut128, lut128);

    alignas(32) float acc_out[4096];
    for (int64_t i = 0; i < cnt; ++i) acc_out[i] = 0.0f;

    for (int e = 0; e < k_used; ++e) {
        const int32_t eid = route_pack[e];
        if (eid < 0 || (int64_t) eid >= n_expert) continue;
        const float we = mc_route_pack_weight(route_pack, k_used, e);
        const float * ae = act + (int64_t) e * d_ff;

        for (int b = 0; b < nb; ++b) {
            const __m256i qy = quant_blk32_avx2(ae + b * 32, y_d[b]);
            y_vec[b]  = qy;
            y_bias[b] = _mm256_sub_epi32(zero256, _mm256_dpbusd_avx_epi32(zero256, bias256, qy));
        }

        const char * exp_base = w_base + (int64_t) eid * w_nb2;
        if (is_iq4) {
            for (int64_t i = 0; i < cnt; ++i) {
                acc_out[i] += we * dot_iq4_nl_precomp_avxvnni(
                    (const Iq4NlBlkRaw *) (exp_base + (r0 + i) * w_nb1),
                    nb, y_vec, y_bias, y_d, lut256, m4b128, nt_pf);
            }
        } else {
            for (int64_t i = 0; i < cnt; ++i) {
                acc_out[i] += we * dot_mxfp4_precomp_avxvnni(
                    (const MxFp4BlkRaw *) (exp_base + (r0 + i) * w_nb1),
                    nb, y_vec, y_bias, y_d, lut256, m4b128, nt_pf);
            }
        }
    }
    for (int64_t i = 0; i < cnt; ++i) out[r0 + i] = acc_out[i];
}

#endif

#if MODCHIP_INK2_HAS_AVX2_TARGET
// modchip: MODCHIP_INK2_CLIP_INPLACE=0 writes the Q/K/R clip to a new tensor; unset or 1: in place over its input
// (no other reader) on hosts without AVX-512, 2: everywhere. Same values.
inline bool clip_inplace_enabled() {
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_CLIP_INPLACE");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v == 2 || (v == 1 && !has_avx512f());
    }();
    return en;
}

// modchip: MODCHIP_INK2_CTRL_KBLK=0 runs the controller down projection tiles over the whole K; unset or 1: K in
// chunks of 512 with the tile accumulators kept between chunks, on hosts without AVX-512, 2: everywhere. Same FMA
// chain per lane: same values.
inline bool ctrl_kblk_enabled() {
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_CTRL_KBLK");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v == 2 || (v == 1 && !has_avx512f());
    }();
    return en;
}

// modchip: MODCHIP_INK2_GFMIX_PF=0 runs the controller gfmix without prefetch; unset or 1: prefetch the cur, msg and
// dst lines of the token tile two tiles ahead on hosts without AVX-512, 2: everywhere. No value changes.
inline bool gfmix_pf_enabled() {
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_GFMIX_PF");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v == 2 || (v == 1 && !has_avx512f());
    }();
    return en;
}

// modchip: MODCHIP_INK2_GFMIX_HSUM8=0 ends every gfmix output with its own hsum; unset or 1: the hsum of 8 outputs at
// once on hosts without AVX-512, 2: everywhere. Same additions in the same order: same values.
inline bool gfmix_hsum8_enabled() {
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_GFMIX_HSUM8");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v == 2 || (v == 1 && !has_avx512f());
    }();
    return en;
}

// modchip: MODCHIP_INK2_BIAS_ROWS8=0 computes the bias table one block of 8 bins at a time; unset or 1: 8 blocks
// interleaved on hosts without AVX-512, 2: everywhere. Every block keeps its own chain: same values.
inline bool bias_rows8_enabled() {
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_BIAS_ROWS8");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v == 2 || (v == 1 && !has_avx512f());
    }();
    return en;
}

// modchip: relative attention bias table minus the sink logit, out[b, c] = dot(w[:, b], r[:, c]) - s[c] for the bins
// [b0, b1) and the columns [c0, c1); bin NB is the zero row that ggml_pad adds. Every dot rounds the K (8, 16 or 24)
// products and adds them in order from +0, as the vectorized tail of ggml_vec_dot_f32 does for K < GGML_F32_STEP, so
// the table is bit-identical to ggml_sub(ggml_mul_mat(ggml_pad(w, 0, 1), r), s). The empty asm keeps each product
// rounded (no FMA contraction). w is transposed per call into blocks of 8 bins.
MODCHIP_AVX2_FN
static void rel_bias_table_avx2(
        const float * w, int64_t K, int64_t NB,
        const float * r, size_t r_nb1, size_t r_nb2, int64_t H,
        const float * sk, float * out, size_t o_nb1, size_t o_nb2,
        int64_t b0, int64_t b1, int64_t c0, int64_t c1) {
    const int64_t bv1 = std::min<int64_t>(b1, NB) & ~(int64_t) 7;   // end of the full blocks of real bins
    const int64_t nbk = bv1 > b0 ? (bv1 - b0) / 8 : 0;
    static thread_local std::vector<float> tl_wt;
    if ((int64_t) tl_wt.size() < nbk * K * 8) {
        tl_wt.resize(nbk * K * 8);
    }
    float * wt = tl_wt.data();
    for (int64_t q = 0; q < nbk; ++q) {
        for (int64_t k = 0; k < K; ++k) {
            for (int j = 0; j < 8; ++j) {
                wt[(q*K + k)*8 + j] = w[(b0 + q*8 + j)*K + k];
            }
        }
    }
    const float zero_row[32] = {};
    for (int64_t c = c0; c < c1; ++c) {
        const int64_t h = c % H, t = c / H;
        const float * rc = (const float *) ((const char *) r + h*r_nb1 + t*r_nb2);
        float * oc = (float *) ((char *) out + h*o_nb1 + t*o_nb2);
        const float sc = sk[c];
        const __m256 vs = _mm256_set1_ps(sc);
        int64_t q = 0;
        if (bias_rows8_enabled()) {
            // 8 blocks interleaved, each with its own chain (same values)
            for (; q + 8 <= nbk; q += 8) {
                const float * wq = wt + q*K*8;
                __m256 a[8];
                for (int bb = 0; bb < 8; ++bb) {
                    a[bb] = _mm256_setzero_ps();
                }
                for (int64_t k = 0; k < K; ++k) {
                    const __m256 vr = _mm256_broadcast_ss(rc + k);
                    __m256 pr[8];
                    for (int bb = 0; bb < 8; ++bb) {
                        pr[bb] = _mm256_mul_ps(_mm256_loadu_ps(wq + (bb*K + k)*8), vr);
                        __asm__("" : "+x"(pr[bb]));
                    }
                    for (int bb = 0; bb < 8; ++bb) {
                        a[bb] = _mm256_add_ps(a[bb], pr[bb]);
                    }
                }
                for (int bb = 0; bb < 8; ++bb) {
                    _mm256_storeu_ps(oc + b0 + (q + bb)*8, _mm256_sub_ps(a[bb], vs));
                }
            }
        }
        for (; q < nbk; ++q) {
            const float * wq = wt + q*K*8;
            __m256 acc = _mm256_setzero_ps();
            for (int64_t k = 0; k < K; ++k) {
                __m256 pr = _mm256_mul_ps(_mm256_loadu_ps(wq + k*8), _mm256_broadcast_ss(rc + k));
                __asm__("" : "+x"(pr));
                acc = _mm256_add_ps(acc, pr);
            }
            _mm256_storeu_ps(oc + b0 + q*8, _mm256_sub_ps(acc, vs));
        }
        for (int64_t b = b0 + nbk*8; b < b1; ++b) {
            const float * wb = b < NB ? w + b*K : zero_row;
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                float pr = wb[k] * rc[k];
                __asm__("" : "+x"(pr));
                acc = acc + pr;
            }
            oc[b] = acc - sc;
        }
    }
}
#endif

#if MODCHIP_INK2_HAS_AVX2_TARGET
// modchip: hsum(__m256) of llamafile's tinyBLAS: (hi + lo), then lanes (0 + 2), (1 + 3), then their sum
MODCHIP_AVX2_INLINE float hsum_tinyblas_avx2(__m256 x) {
    __m128 v = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_movehdup_ps(v));
    return _mm_cvtss_f32(v);
}

// 2 gain rows and 2 forget rows (R floats each, R % 8 == 0) dot RN gate columns, as the AVX2 tinyBLAS f32 computes each
// output: lane l sums the k = l, l + 8, ... products with FMA from +0, then the hsum above. g[j][0..1], f[j][0..1].
template <int RN>
MODCHIP_AVX2_INLINE void ctrl_gf_tile_avx2(const float * wg0, const float * wg1, const float * wf0, const float * wf1,
                                          const float * const * b, int64_t R, float (*g)[16], float (*f)[16], int r) {
    __m256 c[RN][4];
    for (int j = 0; j < RN; ++j) {
        c[j][0] = c[j][1] = c[j][2] = c[j][3] = _mm256_setzero_ps();
    }
    for (int64_t l = 0; l < R; l += 8) {
        __m256 vb[RN];
        for (int j = 0; j < RN; ++j) {
            vb[j] = _mm256_loadu_ps(b[j] + l);
        }
        const __m256 a0 = _mm256_loadu_ps(wg0 + l);
        for (int j = 0; j < RN; ++j) c[j][0] = _mm256_fmadd_ps(a0, vb[j], c[j][0]);
        const __m256 a1 = _mm256_loadu_ps(wg1 + l);
        for (int j = 0; j < RN; ++j) c[j][1] = _mm256_fmadd_ps(a1, vb[j], c[j][1]);
        const __m256 a2 = _mm256_loadu_ps(wf0 + l);
        for (int j = 0; j < RN; ++j) c[j][2] = _mm256_fmadd_ps(a2, vb[j], c[j][2]);
        const __m256 a3 = _mm256_loadu_ps(wf1 + l);
        for (int j = 0; j < RN; ++j) c[j][3] = _mm256_fmadd_ps(a3, vb[j], c[j][3]);
    }
    for (int j = 0; j < RN; ++j) {
        g[j][r]     = hsum_tinyblas_avx2(c[j][0]);
        g[j][r + 1] = hsum_tinyblas_avx2(c[j][1]);
        f[j][r]     = hsum_tinyblas_avx2(c[j][2]);
        f[j][r + 1] = hsum_tinyblas_avx2(c[j][3]);
    }
}

// ctrl_gf_tile_avx2 for rows a and b, then the first step of hsum_tinyblas_avx2 (hi + lo) of each output:
// pg[j] = [row a | row b] of gain for column j, pf[j] the same for forget
template <int RN>
MODCHIP_AVX2_INLINE void ctrl_gf_tile_p_avx2(const float * wg0, const float * wg1, const float * wf0,
                                            const float * wf1, const float * const * b, int64_t R, __m256 * pg,
                                            __m256 * pf) {
    __m256 c[RN][4];
    for (int j = 0; j < RN; ++j) {
        c[j][0] = c[j][1] = c[j][2] = c[j][3] = _mm256_setzero_ps();
    }
    for (int64_t l = 0; l < R; l += 8) {
        __m256 vb[RN];
        for (int j = 0; j < RN; ++j) {
            vb[j] = _mm256_loadu_ps(b[j] + l);
        }
        const __m256 a0 = _mm256_loadu_ps(wg0 + l);
        for (int j = 0; j < RN; ++j) c[j][0] = _mm256_fmadd_ps(a0, vb[j], c[j][0]);
        const __m256 a1 = _mm256_loadu_ps(wg1 + l);
        for (int j = 0; j < RN; ++j) c[j][1] = _mm256_fmadd_ps(a1, vb[j], c[j][1]);
        const __m256 a2 = _mm256_loadu_ps(wf0 + l);
        for (int j = 0; j < RN; ++j) c[j][2] = _mm256_fmadd_ps(a2, vb[j], c[j][2]);
        const __m256 a3 = _mm256_loadu_ps(wf1 + l);
        for (int j = 0; j < RN; ++j) c[j][3] = _mm256_fmadd_ps(a3, vb[j], c[j][3]);
    }
    for (int j = 0; j < RN; ++j) {
        pg[j] = _mm256_add_ps(_mm256_permute2f128_ps(c[j][0], c[j][1], 0x31),
                              _mm256_permute2f128_ps(c[j][0], c[j][1], 0x20));
        pf[j] = _mm256_add_ps(_mm256_permute2f128_ps(c[j][2], c[j][3], 0x31),
                              _mm256_permute2f128_ps(c[j][2], c[j][3], 0x20));
    }
}

// outputs 0..7 from ya = [p0 | p4], yb = [p1 | p5], yc = [p2 | p6], yd = [p3 | p7], p = hi + lo of an accumulator:
// (p[0] + p[2]) + (p[1] + p[3]) for each, the last two steps of hsum_tinyblas_avx2
MODCHIP_AVX2_INLINE __m256 hsum8_tinyblas_avx2(__m256 ya, __m256 yb, __m256 yc, __m256 yd) {
    const __m256d a = _mm256_castps_pd(ya);
    const __m256d b = _mm256_castps_pd(yb);
    const __m256d c = _mm256_castps_pd(yc);
    const __m256d d = _mm256_castps_pd(yd);
    const __m256 s0 = _mm256_add_ps(_mm256_castpd_ps(_mm256_unpacklo_pd(a, b)),
                                    _mm256_castpd_ps(_mm256_unpackhi_pd(a, b)));
    const __m256 s1 = _mm256_add_ps(_mm256_castpd_ps(_mm256_unpacklo_pd(c, d)),
                                    _mm256_castpd_ps(_mm256_unpackhi_pd(c, d)));
    return _mm256_hadd_ps(s0, s1);
}

// modchip: loop controller of a prefill ubatch, rows [16*q0, 16*q1) of every token: g = gain @ gate and f = forget @ gate
// as the f32 MUL_MAT computes them with tinyBLAS, then (c - tanh(f)*c) + tanh(g)*m as fused_control_mix_avx2_rows
template <int RN>
MODCHIP_AVX2_INLINE void ctrl_gfmix_cols_avx2(struct ggml_tensor * dst, int64_t e0, int64_t t0) {
    const struct ggml_tensor * cur  = dst->src[0];
    const struct ggml_tensor * msg  = dst->src[1];
    const struct ggml_tensor * gate = dst->src[2];
    const struct ggml_tensor * wg   = dst->src[3];
    const struct ggml_tensor * wf   = dst->src[4];
    const int64_t R = gate->ne[0];
    const float * b[RN];
    for (int j = 0; j < RN; ++j) {
        b[j] = (const float *) ((const char *) gate->data + (t0 + j)*gate->nb[1]);
    }
    if (gfmix_pf_enabled()) {
        // the 16 floats of a token row are one 64-byte line apart from the next token's by a whole row
        for (int j = 0; j < RN; ++j) {
            const int64_t tp = t0 + 6 + j;
            if (tp < dst->ne[1]) {
                _mm_prefetch((const char *) cur->data + tp*cur->nb[1] + e0*sizeof(float), _MM_HINT_T0);
                _mm_prefetch((const char *) msg->data + tp*msg->nb[1] + e0*sizeof(float), _MM_HINT_T0);
                _mm_prefetch((const char *) dst->data + tp*dst->nb[1] + e0*sizeof(float), _MM_HINT_T0);
            }
        }
    }
    if (gfmix_hsum8_enabled()) {
        // tile k: rows r and r + 4 (0/4, 1/5, 2/6, 3/7, 8/12, ...), so 4 tiles hold the 8 outputs of one half
        __m256 pg[8][RN], pf[8][RN];
        for (int k = 0; k < 8; ++k) {
            const int r = (k & 3) + (k >> 2) * 8;
            const float * wg0 = (const float *) ((const char *) wg->data + (e0 + r)*wg->nb[1]);
            const float * wf0 = (const float *) ((const char *) wf->data + (e0 + r)*wf->nb[1]);
            ctrl_gf_tile_p_avx2<RN>(wg0, (const float *) ((const char *) wg0 + 4*wg->nb[1]),
                                    wf0, (const float *) ((const char *) wf0 + 4*wf->nb[1]), b, R, pg[k], pf[k]);
        }
        for (int j = 0; j < RN; ++j) {
            const float * xc = (const float *) ((const char *) cur->data + (t0 + j)*cur->nb[1]) + e0;
            const float * xm = (const float *) ((const char *) msg->data + (t0 + j)*msg->nb[1]) + e0;
            float       * y  = (float *)       ((char *) dst->data       + (t0 + j)*dst->nb[1]) + e0;
            for (int h = 0; h < 2; ++h) {
                const int k = 4 * h;
                const __m256 vc = _mm256_loadu_ps(xc + 8*h);
                const __m256 vm = _mm256_loadu_ps(xm + 8*h);
                const __m256 sf = hsum8_tinyblas_avx2(pf[k][j], pf[k + 1][j], pf[k + 2][j], pf[k + 3][j]);
                const __m256 sg = hsum8_tinyblas_avx2(pg[k][j], pg[k + 1][j], pg[k + 2][j], pg[k + 3][j]);
                const __m256 vf = fast_tanh_ps_avx2(sf);
                const __m256 vg = fast_tanh_ps_avx2(sg);
                _mm256_storeu_ps(y + 8*h, _mm256_fmadd_ps(vg, vm, _mm256_fnmadd_ps(vf, vc, vc)));
            }
        }
        return;
    }
    float g[RN][16], f[RN][16];
    for (int r = 0; r < 16; r += 2) {
        const float * wg0 = (const float *) ((const char *) wg->data + (e0 + r)*wg->nb[1]);
        const float * wf0 = (const float *) ((const char *) wf->data + (e0 + r)*wf->nb[1]);
        ctrl_gf_tile_avx2<RN>(wg0, (const float *) ((const char *) wg0 + wg->nb[1]),
                              wf0, (const float *) ((const char *) wf0 + wf->nb[1]), b, R, g, f, r);
    }
    for (int j = 0; j < RN; ++j) {
        const float * xc = (const float *) ((const char *) cur->data + (t0 + j)*cur->nb[1]) + e0;
        const float * xm = (const float *) ((const char *) msg->data + (t0 + j)*msg->nb[1]) + e0;
        float       * y  = (float *)       ((char *) dst->data       + (t0 + j)*dst->nb[1]) + e0;
        for (int h = 0; h < 16; h += 8) {
            const __m256 vc = _mm256_loadu_ps(xc + h);
            const __m256 vm = _mm256_loadu_ps(xm + h);
            const __m256 vf = fast_tanh_ps_avx2(_mm256_loadu_ps(f[j] + h));
            const __m256 vg = fast_tanh_ps_avx2(_mm256_loadu_ps(g[j] + h));
            _mm256_storeu_ps(y + h, _mm256_fmadd_ps(vg, vm, _mm256_fnmadd_ps(vf, vc, vc)));
        }
    }
}

// 4 rows of w (lda floats apart) dot RN columns of b (ldb floats apart) over K (K % 8 == 0), tinyBLAS f32 arithmetic;
// c[ldc*j + i] = output (row i, column j)
template <int RN>
MODCHIP_AVX2_INLINE void ctrl_tile4_avx2(const float * w, int64_t lda, const float * b, int64_t ldb, int64_t K,
                                        float * c, int64_t ldc) {
    __m256 acc[RN][4];
    for (int j = 0; j < RN; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = _mm256_setzero_ps();
    }
    for (int64_t l = 0; l < K; l += 8) {
        __m256 vb[RN];
        for (int j = 0; j < RN; ++j) {
            vb[j] = _mm256_loadu_ps(b + j*ldb + l);
        }
        for (int i = 0; i < 4; ++i) {
            const __m256 a = _mm256_loadu_ps(w + i*lda + l);
            for (int j = 0; j < RN; ++j) {
                acc[j][i] = _mm256_fmadd_ps(a, vb[j], acc[j][i]);
            }
        }
    }
    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < 4; ++i) {
            c[ldc*j + i] = hsum_tinyblas_avx2(acc[j][i]);
        }
    }
}

// ctrl_tile4_avx2 over [l0, l1) only: the RN x 4 lane accumulators start at zero (first) or from acc and go back there
template <int RN>
MODCHIP_AVX2_INLINE void ctrl_tile4_part_avx2(const float * w, int64_t lda, const float * b, int64_t ldb, int64_t l0,
                                             int64_t l1, float * acc, bool first) {
    __m256 a4[RN][4];
    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < 4; ++i) {
            a4[j][i] = first ? _mm256_setzero_ps() : _mm256_loadu_ps(acc + (j*4 + i)*8);
        }
    }
    for (int64_t l = l0; l < l1; l += 8) {
        __m256 vb[RN];
        for (int j = 0; j < RN; ++j) {
            vb[j] = _mm256_loadu_ps(b + j*ldb + l);
        }
        for (int i = 0; i < 4; ++i) {
            const __m256 a = _mm256_loadu_ps(w + i*lda + l);
            for (int j = 0; j < RN; ++j) {
                a4[j][i] = _mm256_fmadd_ps(a, vb[j], a4[j][i]);
            }
        }
    }
    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < 4; ++i) {
            _mm256_storeu_ps(acc + (j*4 + i)*8, a4[j][i]);
        }
    }
}

// modchip: tokens [t0, t1) of the controller down projection: the dual rms norm of each token into nb (2*n_embd floats
// per token), then gate = w_down @ nb for those tokens
MODCHIP_AVX2_FN static void ctrl_down_rms_avx2_tokens(struct ggml_tensor * dst, int64_t t0, int64_t t1, float * nb) {
    const struct ggml_tensor * cur = dst->src[0];
    const struct ggml_tensor * msg = dst->src[1];
    const struct ggml_tensor * wd  = dst->src[2];
    const int64_t n_embd = cur->ne[0];
    const int64_t K      = 2 * n_embd;
    const int64_t M      = wd->ne[1];
    const float   inv_n  = 1.0f / (float) n_embd;
    const int64_t lda    = wd->nb[1] / sizeof(float);
    const int64_t ldc    = dst->nb[1] / sizeof(float);
    const int64_t nt     = t1 - t0;
    for (int64_t t = 0; t < nt; ++t) {
        const float * xa = (const float *) ((const char *) cur->data + (t0 + t)*cur->nb[1]);
        const float * xb = (const float *) ((const char *) msg->data + (t0 + t)*msg->nb[1]);
        dual_rms_row_avx2(xa, xb, nb + t*K, nb + t*K + n_embd, n_embd, inv_n);
    }
    float * c0 = (float *) ((char *) dst->data + t0*dst->nb[1]);
    if (nt > 1 && ctrl_kblk_enabled()) {
        // K in chunks of KC: the chunk of the w_down rows stays in L1 across the token tiles, the chunk of nb across
        // the row groups; acc holds the 12 lane accumulators of every (row group, tile)
        constexpr int64_t KC = 512;
        const int64_t ntile = (nt + 2) / 3;
        static thread_local std::vector<float> accbuf;
        if (accbuf.size() < (size_t) ((M / 4) * ntile * 96)) {
            accbuf.resize((M / 4) * ntile * 96);
        }
        float * acc = accbuf.data();
        for (int64_t l0 = 0; l0 < K; l0 += KC) {
            const int64_t l1 = std::min(K, l0 + KC);
            for (int64_t ii = 0; ii < M; ii += 4) {
                const float * w = (const float *) ((const char *) wd->data + ii*wd->nb[1]);
                for (int64_t q = 0; q < ntile; ++q) {
                    float * a = acc + ((ii / 4)*ntile + q)*96;
                    const int64_t jj = q*3;
                    if (nt - jj >= 3) {
                        ctrl_tile4_part_avx2<3>(w, lda, nb + jj*K, K, l0, l1, a, l0 == 0);
                    } else if (nt - jj == 2) {
                        ctrl_tile4_part_avx2<2>(w, lda, nb + jj*K, K, l0, l1, a, l0 == 0);
                    } else {
                        ctrl_tile4_part_avx2<1>(w, lda, nb + jj*K, K, l0, l1, a, l0 == 0);
                    }
                }
            }
        }
        for (int64_t ii = 0; ii < M; ii += 4) {
            for (int64_t q = 0; q < ntile; ++q) {
                const float * a = acc + ((ii / 4)*ntile + q)*96;
                const int64_t jj = q*3;
                const int64_t rn = std::min<int64_t>(3, nt - jj);
                for (int64_t j = 0; j < rn; ++j) {
                    for (int i = 0; i < 4; ++i) {
                        c0[(jj + j)*ldc + ii + i] = hsum_tinyblas_avx2(_mm256_loadu_ps(a + (j*4 + i)*8));
                    }
                }
            }
        }
        return;
    }
    for (int64_t ii = 0; ii < M; ii += 4) {
        const float * w = (const float *) ((const char *) wd->data + ii*wd->nb[1]);
        int64_t jj = 0;
        for (; jj + 3 <= nt; jj += 3) {
            ctrl_tile4_avx2<3>(w, lda, nb + jj*K, K, K, c0 + jj*ldc + ii, ldc);
        }
        if (nt - jj == 2) {
            ctrl_tile4_avx2<2>(w, lda, nb + jj*K, K, K, c0 + jj*ldc + ii, ldc);
        } else if (nt - jj == 1) {
            ctrl_tile4_avx2<1>(w, lda, nb + jj*K, K, K, c0 + jj*ldc + ii, ldc);
        }
    }
}

MODCHIP_AVX2_FN static void ctrl_gfmix_avx2_rows(struct ggml_tensor * dst, int64_t q0, int64_t q1) {
    const int64_t T = dst->ne[1];
    for (int64_t q = q0; q < q1; ++q) {
        int64_t t = 0;
        for (; t + 3 <= T; t += 3) {
            ctrl_gfmix_cols_avx2<3>(dst, q*16, t);
        }
        if (T - t == 2) {
            ctrl_gfmix_cols_avx2<2>(dst, q*16, t);
        } else if (T - t == 1) {
            ctrl_gfmix_cols_avx2<1>(dst, q*16, t);
        }
    }
}
#endif

#undef MODCHIP_AVX2_FN
#undef MODCHIP_AVX2_INLINE
#undef MODCHIP_AVXVNNI_FN
#undef MODCHIP_AVXVNNI_INLINE

#if MODCHIP_INK2_HAS_AVXVNNI_TARGET
// modchip: the n=1 MoE gate_up AVX-VNNI kernel takes dynamic chunks (see dyn_chunks_enabled); the AVX-512 hosts keep
// their own kernel
static inline bool moe_dyn_active(int nth) {
#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512_vnni()) {
        return false;
    }
#endif
    return dyn_chunks_enabled(nth) && has_avx_vnni();
}
#endif

static inline void fused_moe_gate_up_situ_n1_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const SituParams sp = *static_cast<const SituParams *>(userdata);
    const struct ggml_tensor * x_t  = dst->src[0];
    const struct ggml_tensor * rp_t = dst->src[1];
    const struct ggml_tensor * w_t  = dst->src[2];
    const int64_t d_ff   = dst->ne[0];
    const int64_t k_used = dst->ne[1];
    const int64_t total  = k_used * d_ff;
    const int64_t dw     = (total + nth - 1) / nth;
    const int64_t w0     = dw * ith;
    const int64_t w1     = std::min<int64_t>(total, w0 + dw);
#if MODCHIP_INK2_HAS_AVXVNNI_TARGET
    if (x_t->ne[0] <= 8192 && moe_dyn_active(nth)) {
        int32_t * ctr = dyn_counter(dst);
        fused_moe_gate_up_situ_n1_avxvnni(
            (const float *) x_t->data, x_t->ne[0],
            (const int32_t *) rp_t->data, w_t->ne[2],
            (const char *) w_t->data, w_t->nb[1], w_t->nb[2], w_t->type,
            (float *) dst->data, d_ff, 0, total, sp, nt_stream_enabled(), ctr, 64);
        dyn_done(ctr, nth);
        return;
    }
#endif
    if (w0 >= w1) return;

#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512_vnni() && x_t->ne[0] <= 8192) {
        fused_moe_gate_up_situ_n1_avx512(
            (const float *) x_t->data, x_t->ne[0],
            (const int32_t *) rp_t->data, w_t->ne[2],
            (const char *) w_t->data, w_t->nb[1], w_t->nb[2], w_t->type,
            (float *) dst->data, d_ff, w0, w1, sp, nt_stream_enabled());
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVXVNNI_TARGET
    if (has_avx_vnni() && x_t->ne[0] <= 8192) {
        fused_moe_gate_up_situ_n1_avxvnni(
            (const float *) x_t->data, x_t->ne[0],
            (const int32_t *) rp_t->data, w_t->ne[2],
            (const char *) w_t->data, w_t->nb[1], w_t->nb[2], w_t->type,
            (float *) dst->data, d_ff, w0, w1, sp, nt_stream_enabled());
        return;
    }
#endif
    const int nb = (int) (x_t->ne[0] / 32);
    const float * xf = (const float *) x_t->data;
    std::vector<int8_t> y_qs_vec((size_t) nb * 32);
    std::vector<float>  y_d_vec_sc((size_t) nb);
    int8_t * y_qs = y_qs_vec.data();
    float  * y_d  = y_d_vec_sc.data();
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xf[b * 32 + j]));
        const float d = amax / 127.0f;
        y_d[b] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        for (int j = 0; j < 32; ++j) {
            int v = (int) std::lrintf(xf[b * 32 + j] * id);
            y_qs[b * 32 + j] = (int8_t) std::max(-127, std::min(127, v));
        }
    }
    const bool is_iq4 = (w_t->type == GGML_TYPE_IQ4_NL);
    const int32_t * rp = (const int32_t *) rp_t->data;
    float * out        = (float *) dst->data;
    auto dot_row = [&](const char * ptr) -> float {
        float sum = 0.0f;
        if (is_iq4) {
            const Iq4NlBlkRaw * xb = (const Iq4NlBlkRaw *) ptr;
            for (int b = 0; b < nb; ++b) {
                int32_t isum = 0;
                for (int j = 0; j < 16; ++j) {
                    isum += (int32_t) MC_KVALUES_IQ4NL[xb[b].qs[j] & 0x0F] * (int32_t) y_qs[b * 32 + j];
                    isum += (int32_t) MC_KVALUES_IQ4NL[xb[b].qs[j] >> 4]   * (int32_t) y_qs[b * 32 + j + 16];
                }
                sum += ggml_fp16_to_fp32(xb[b].d) * y_d[b] * (float) isum;
            }
        } else {
            const MxFp4BlkRaw * xb = (const MxFp4BlkRaw *) ptr;
            for (int b = 0; b < nb; ++b) {
                int32_t isum = 0;
                for (int j = 0; j < 16; ++j) {
                    isum += (int32_t) MC_KVALUES_MXFP4[xb[b].qs[j] & 0x0F] * (int32_t) y_qs[b * 32 + j];
                    isum += (int32_t) MC_KVALUES_MXFP4[xb[b].qs[j] >> 4]   * (int32_t) y_qs[b * 32 + j + 16];
                }
                sum += mc_e8m0_to_fp32_half(xb[b].e) * y_d[b] * (float) isum;
            }
        }
        return sum;
    };
    const bool has_lb = (sp.lb > 0.0f);
    for (int64_t idx = w0; idx < w1; ++idx) {
        const int64_t e = idx / d_ff, j = idx % d_ff;
        const int32_t eid = rp[e];
        if (eid < 0 || (int64_t) eid >= w_t->ne[2]) { out[idx] = 0.0f; continue; }
        const char * eb = (const char *) w_t->data + (int64_t) eid * w_t->nb[2];
        const float g = dot_row(eb + j * w_t->nb[1]);
        const float u = dot_row(eb + (d_ff + j) * w_t->nb[1]);
        const float act = (sp.beta * std::tanh(g * sp.inv_beta)) / (1.0f + std::exp(-g));
        out[idx] = has_lb ? (act * (sp.lb * std::tanh(u * sp.inv_lb))) : (act * u);
    }
}

static inline void fused_moe_down_sum_n1_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) userdata;
    const struct ggml_tensor * act_t = dst->src[0];
    const struct ggml_tensor * rp_t  = dst->src[1];
    const struct ggml_tensor * w_t   = dst->src[2];
    const int64_t d_ff   = act_t->ne[0];
    const int64_t k_used = act_t->ne[1];
    const int64_t M      = dst->ne[0];
    const int64_t dr     = (M + nth - 1) / nth;
    const int64_t r0     = dr * ith;
    const int64_t r1     = std::min<int64_t>(M, r0 + dr);
    if (r0 >= r1) return;

#if MODCHIP_INK2_HAS_AVX512_TARGET
    if (has_avx512_vnni() && d_ff <= 8192 && (r1 - r0) <= 4096) {
        fused_moe_down_sum_n1_avx512(
            (const float *) act_t->data, d_ff,
            (const int32_t *) rp_t->data, (int) k_used, w_t->ne[2],
            (const char *) w_t->data, w_t->nb[1], w_t->nb[2], w_t->type,
            (float *) dst->data, r0, r1, nt_stream_enabled());
        return;
    }
#endif
#if MODCHIP_INK2_HAS_AVXVNNI_TARGET
    if (has_avx_vnni() && d_ff <= 8192 && (r1 - r0) <= 4096) {
        fused_moe_down_sum_n1_avxvnni(
            (const float *) act_t->data, d_ff,
            (const int32_t *) rp_t->data, (int) k_used, w_t->ne[2],
            (const char *) w_t->data, w_t->nb[1], w_t->nb[2], w_t->type,
            (float *) dst->data, r0, r1, nt_stream_enabled());
        return;
    }
#endif
    const int nb = (int) (d_ff / 32);
    const bool is_iq4 = (w_t->type == GGML_TYPE_IQ4_NL);
    const int32_t * rp = (const int32_t *) rp_t->data;
    const float * act  = (const float *) act_t->data;
    float * out        = (float *) dst->data;
    for (int64_t r = r0; r < r1; ++r) out[r] = 0.0f;

    std::vector<int8_t> y_qs_vec((size_t) nb * 32);
    std::vector<float>  y_d_vec_sc((size_t) nb);
    int8_t * y_qs = y_qs_vec.data();
    float  * y_d  = y_d_vec_sc.data();
    for (int e = 0; e < k_used; ++e) {
        const int32_t eid = rp[e];
        if (eid < 0 || (int64_t) eid >= w_t->ne[2]) continue;
        const float we = mc_route_pack_weight(rp, (int) k_used, e);
        const float * ae = act + (int64_t) e * d_ff;
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(ae[b * 32 + j]));
            const float d = amax / 127.0f;
            y_d[b] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                int v = (int) std::lrintf(ae[b * 32 + j] * id);
                y_qs[b * 32 + j] = (int8_t) std::max(-127, std::min(127, v));
            }
        }
        const char * eb = (const char *) w_t->data + (int64_t) eid * w_t->nb[2];
        for (int64_t r = r0; r < r1; ++r) {
            float sum = 0.0f;
            if (is_iq4) {
                const Iq4NlBlkRaw * xb = (const Iq4NlBlkRaw *) (eb + r * w_t->nb[1]);
                for (int b = 0; b < nb; ++b) {
                    int32_t isum = 0;
                    for (int j = 0; j < 16; ++j) {
                        isum += (int32_t) MC_KVALUES_IQ4NL[xb[b].qs[j] & 0x0F] * (int32_t) y_qs[b * 32 + j];
                        isum += (int32_t) MC_KVALUES_IQ4NL[xb[b].qs[j] >> 4]   * (int32_t) y_qs[b * 32 + j + 16];
                    }
                    sum += ggml_fp16_to_fp32(xb[b].d) * y_d[b] * (float) isum;
                }
            } else {
                const MxFp4BlkRaw * xb = (const MxFp4BlkRaw *) (eb + r * w_t->nb[1]);
                for (int b = 0; b < nb; ++b) {
                    int32_t isum = 0;
                    for (int j = 0; j < 16; ++j) {
                        isum += (int32_t) MC_KVALUES_MXFP4[xb[b].qs[j] & 0x0F] * (int32_t) y_qs[b * 32 + j];
                        isum += (int32_t) MC_KVALUES_MXFP4[xb[b].qs[j] >> 4]   * (int32_t) y_qs[b * 32 + j + 16];
                    }
                    sum += mc_e8m0_to_fp32_half(xb[b].e) * y_d[b] * (float) isum;
                }
            }
            out[r] += we * sum;
        }
    }
}

// modchip: MODCHIP_INK2_REL_BIAS=0 keeps ggml_sub(ggml_mul_mat(ggml_pad(...))) for the relative attention bias; unset or
// 1: fused table on AVX2 hosts without AVX-512, 2: on every AVX2 host.
inline bool rel_bias_fuse_enabled() {
#if MODCHIP_INK2_HAS_AVX2_TARGET
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_REL_BIAS");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v == 2 || (v == 1 && !has_avx512f());
    }();
    return en && has_avx2_fma();
#else
    return false;
#endif
}

// w [K, NB] (relative bias weights), r [K, H, T], s with H*T values; the result is [NB + 1, H, T]
inline bool rel_bias_fusable(const struct ggml_tensor * w, const struct ggml_tensor * r, const struct ggml_tensor * sk) {
    return rel_bias_fuse_enabled() &&
        w && r && sk && w->type == GGML_TYPE_F32 && r->type == GGML_TYPE_F32 && sk->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(w) && ggml_is_contiguous(sk) && r->nb[0] == sizeof(float) && r->ne[3] == 1 &&
        w->ne[0] == r->ne[0] && (w->ne[0] % 8) == 0 && w->ne[0] < 32 && ggml_n_dims(w) <= 2 &&
        ggml_nelements(sk) == r->ne[1] * r->ne[2] &&
        tensor_is_plain_cpu(w) && tensor_on_cpu(r) && tensor_on_cpu(sk);
}

// modchip: MODCHIP_INK2_BIAS_IN_FA=0 keeps the materialized table for FA; unset or 1: in prefill FA computes the rows it
// reads from a lazy descriptor, on AVX2 hosts without AVX-512; 2: on every AVX2 host. The table of a 512-token ubatch is
// ~50 MB per layer, written and read back from RAM; the rows have the same values (see mc_fa_bias_row in ops.cpp).
// modchip: the prefill conv reads its taps from the rows of cur (fused_convolve_cur_avx2_rows), so x needs only the past
// columns and the tail of the tokens the state store reads, not a transposed copy of the ubatch. Same values.
// MODCHIP_INK2_CONV_TAPS=0 off; unset or 1: on for AVX2 hosts without AVX-512; 2: on for every AVX2 host.
inline bool conv_cur_taps_enabled() {
#if MODCHIP_INK2_HAS_AVX2_TARGET
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_CONV_TAPS");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return has_avx2_fma() && (v == 2 || (v == 1 && !has_avx512f()));
    }();
    return en;
#else
    return false;
#endif
}

// modchip: MODCHIP_INK2_CONV_DEC=0 keeps concat + state store + conv for one token; unset or 1: one conv op that reads
// the past taps from the state and stores the window itself (fused_convolve_dec_avx2) on AVX2 hosts without AVX-512,
// 2: on every AVX2 host. Same values and state.
inline bool conv_dec_enabled() {
#if MODCHIP_INK2_HAS_AVX2_TARGET
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_CONV_DEC");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return has_avx2_fma() && (v == 2 || (v == 1 && !has_avx512f()));
    }();
    return en;
#else
    return false;
#endif
}

// 4 taps, channels in blocks of 8, heads of the dynamic taps a multiple of 8 channels
inline bool conv_taps_shape_ok(int64_t n_channels, int64_t n_conv, const struct ggml_tensor * dynamic) {
    if (n_conv != 4 || n_channels % 8 != 0) {
        return false;
    }
    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0] / 4;
        if (dynamic->ne[0] % 4 != 0 || n_heads <= 0 || n_channels % n_heads != 0 || (n_channels / n_heads) % 8 != 0) {
            return false;
        }
    }
    return true;
}

inline bool conv_dec_ok(int64_t n_channels, int64_t n_conv, const struct ggml_tensor * dynamic) {
    return conv_dec_enabled() && conv_taps_shape_ok(n_channels, n_conv, dynamic);
}

// 4 taps, channels in blocks of 8, heads of the dynamic taps a multiple of 8 channels
inline bool conv_cur_taps_ok(int64_t n_channels, int64_t n_conv, const struct ggml_tensor * dynamic) {
    if (!conv_cur_taps_enabled() || n_conv != 4 || n_channels % 8 != 0) {
        return false;
    }
    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0] / 4;
        if (dynamic->ne[0] % 4 != 0 || n_heads <= 0 || n_channels % n_heads != 0 || (n_channels / n_heads) % 8 != 0) {
            return false;
        }
    }
    return true;
}

inline bool bias_in_fa_enabled() {
#if MODCHIP_INK2_HAS_AVX2_TARGET
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_BIAS_IN_FA");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v == 2 || (v == 1 && !has_avx512f());
    }();
    return en;
#else
    return false;
#endif
}

// marker and layout shared with ops.cpp (MC_FA_LAZY_BIAS_MAGIC): op_params[12] = magic, op_params[13] = K
static constexpr int32_t REL_BIAS_LAZY_MAGIC = 0x4D435242;

inline void rel_bias_set_lazy(struct ggml_tensor * bias, int64_t K) {
    ((int32_t *) bias->op_params)[12] = REL_BIAS_LAZY_MAGIC;
    ((int32_t *) bias->op_params)[13] = (int32_t) K;
}

static inline void fused_rel_bias_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) userdata;
    const struct ggml_tensor * w  = dst->src[0];
    const struct ggml_tensor * r  = dst->src[1];
    const struct ggml_tensor * sk = dst->src[2];
    const int64_t K = w->ne[0], NB = w->ne[1], H = r->ne[1];
    const int64_t n_out  = dst->ne[0];
    const int64_t n_cols = r->ne[1] * r->ne[2];
    GGML_ASSERT(n_out == NB + 1 && dst->ne[1] == H && dst->ne[2] == r->ne[2]);
    if (((const int32_t *) dst->op_params)[12] == REL_BIAS_LAZY_MAGIC) {
        // lazy descriptor: w in blocks of 8 bins [NB/8][K][8], the K inputs of every column, the sink of every column
        GGML_ASSERT(NB % 8 == 0 && NB*K + n_cols*(K + 1) <= ggml_nelements(dst));
        float * wt = (float *) dst->data;
        float * rd = wt + NB*K;
        float * sd = rd + n_cols*K;
        const int64_t nbk = NB / 8;
        const int64_t dq  = (nbk + nth - 1) / nth;
        for (int64_t q = dq * ith; q < std::min<int64_t>(nbk, dq * (ith + 1)); ++q) {
            for (int64_t k = 0; k < K; ++k) {
                for (int j = 0; j < 8; ++j) {
                    wt[(q*K + k)*8 + j] = ((const float *) w->data)[(q*8 + j)*K + k];
                }
            }
        }
        const int64_t dc = (n_cols + nth - 1) / nth;
        for (int64_t c = dc * ith; c < std::min<int64_t>(n_cols, dc * (ith + 1)); ++c) {
            const int64_t h = c % H, t = c / H;
            std::memcpy(rd + c*K, (const char *) r->data + h*r->nb[1] + t*r->nb[2], K * sizeof(float));
            sd[c] = ((const float *) sk->data)[c];
        }
        return;
    }
    // many columns (prefill): split them; few (decode): split the bins in blocks of 8, so each thread transposes less
    int64_t b0 = 0, b1 = n_out, c0 = 0, c1 = n_cols;
    if (n_cols >= 8 * (int64_t) nth) {
        const int64_t dc = (n_cols + nth - 1) / nth;
        c0 = std::min<int64_t>(n_cols, dc * ith);
        c1 = std::min<int64_t>(n_cols, c0 + dc);
    } else {
        const int64_t db = ((n_out + nth - 1) / nth + 7) & ~(int64_t) 7;
        b0 = std::min<int64_t>(n_out, db * ith);
        b1 = std::min<int64_t>(n_out, b0 + db);
    }
    if (b0 >= b1 || c0 >= c1) {
        return;
    }
#if MODCHIP_INK2_HAS_AVX2_TARGET
    rel_bias_table_avx2((const float *) w->data, K, NB,
                        (const float *) r->data, r->nb[1], r->nb[2], H,
                        (const float *) sk->data, (float *) dst->data, dst->nb[1], dst->nb[2],
                        b0, b1, c0, c1);
#else
    GGML_ABORT("fused_rel_bias_op needs AVX2");
#endif
}

// modchip: a feature of the CPU backend build, as ggml_backend_get_features reports it (e.g. "AVX2", "LLAMAFILE")
inline bool cpu_backend_has(const char * name) {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
    auto get = reg ? (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features") : nullptr;
    if (!get) {
        return false;
    }
    for (const ggml_backend_feature * f = get(reg); f && f->name; ++f) {
        if (std::strcmp(f->name, name) == 0) {
            return std::strcmp(f->value, "0") != 0;
        }
    }
    return false;
}

// modchip: MODCHIP_INK2_CTRL_FUSE=0 keeps the loop controller of a prefill ubatch as the gain and forget f32 MUL_MAT plus
// the mix op; unset, 1 or 2: one op (ctrl_gfmix_avx2_rows), which does not write the two projections. Its projections
// replicate the AVX2 tinyBLAS f32 (llamafile sgemm), so it runs only when the CPU backend is built with AVX2, FMA and
// llamafile and without AVX-512 (an AVX-512 build sums 16 lanes); then the values are the same.
inline bool ctrl_fuse_enabled() {
#if MODCHIP_INK2_HAS_AVX2_TARGET
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_CTRL_FUSE");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v >= 1 && has_avx2_fma() && !has_avx512f() && cpu_backend_has("AVX2") && cpu_backend_has("FMA") &&
               cpu_backend_has("LLAMAFILE") && !cpu_backend_has("AVX512");
    }();
    return en;
#else
    return false;
#endif
}

// the unfused graph: ggml_mul_mat(wg, gate) and ggml_mul_mat(wf, gate) (tinyBLAS: n_tokens >= 2, contiguous f32), then
// fused_control_mix_op on [n_embd, n_tokens] rows
inline bool ctrl_fusable(const struct ggml_tensor * wg, const struct ggml_tensor * wf, const struct ggml_tensor * gate,
                         const struct ggml_tensor * cur, const struct ggml_tensor * msg) {
    return ctrl_fuse_enabled() && gate->ne[1] >= 2 &&
        wg->type == GGML_TYPE_F32 && wf->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 &&
        cur->type == GGML_TYPE_F32 && msg->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(wg) && ggml_is_contiguous(wf) && ggml_is_contiguous(gate) &&
        tensor_is_plain_cpu(wg) && tensor_is_plain_cpu(wf) && tensor_on_cpu(gate) && tensor_on_cpu(cur) && tensor_on_cpu(msg) &&
        ggml_n_dims(wg) == 2 && ggml_are_same_shape(wg, wf) && wg->ne[0] == gate->ne[0] && (gate->ne[0] % 8) == 0 &&
        wg->ne[1] == cur->ne[0] && (cur->ne[0] % 16) == 0 && ggml_n_dims(gate) == 2 &&
        cur->ne[1] == gate->ne[1] && msg->ne[0] == cur->ne[0] && msg->ne[1] == cur->ne[1] &&
        cur->nb[0] == sizeof(float) && msg->nb[0] == sizeof(float) && cur->ne[2] == 1 && msg->ne[2] == 1;
}

// modchip: MODCHIP_INK2_CTRL_DOWN_RMS=0 keeps the dual rms op and the ctrl_down f32 MUL_MAT of a prefill controller; unset,
// 1 or 2: one op (ctrl_down_rms_avx2_tokens), under the conditions of ctrl_fuse_enabled (the projection replicates the
// AVX2 tinyBLAS f32). Same values.
inline bool ctrl_down_rms_enabled() {
    static const bool en = [] {
        const char * e = std::getenv("MODCHIP_INK2_CTRL_DOWN_RMS");
        const int v = (e && e[0] != '\0') ? std::atoi(e) : 1;
        return v >= 1 && ctrl_fuse_enabled();
    }();
    return en;
}

inline bool ctrl_down_rms_fusable(const struct ggml_tensor * wd, const struct ggml_tensor * cur, const struct ggml_tensor * msg) {
    return ctrl_down_rms_enabled() && cur->ne[1] >= 2 &&
        wd->type == GGML_TYPE_F32 && cur->type == GGML_TYPE_F32 && msg->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(wd) && tensor_is_plain_cpu(wd) && tensor_on_cpu(cur) && tensor_on_cpu(msg) &&
        ggml_n_dims(wd) == 2 && wd->ne[0] == 2 * cur->ne[0] && (cur->ne[0] % 8) == 0 && (wd->ne[1] % 4) == 0 &&
        msg->ne[0] == cur->ne[0] && msg->ne[1] == cur->ne[1] &&
        cur->nb[0] == sizeof(float) && msg->nb[0] == sizeof(float) && cur->ne[2] == 1 && msg->ne[2] == 1;
}

// a job is a block of 12 tokens, taken from the node's chunk counter (see dyn_rows_run) on hybrid hosts
static inline void fused_ctrl_down_rms_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) userdata;
#if MODCHIP_INK2_HAS_AVX2_TARGET
    constexpr int64_t TB = 12;
    const int64_t T  = dst->ne[1];
    const int64_t K  = 2 * dst->src[0]->ne[0];
    const int64_t nj = (T + TB - 1) / TB;
    static thread_local std::vector<float> nbuf;
    if (nbuf.size() < (size_t) (TB * K)) {
        nbuf.resize(TB * K);
    }
    if (dyn_chunks_enabled(nth)) {
        int32_t * ctr = dyn_counter(dst);
        for (int64_t j; (j = dyn_next(ctr, 1)) < nj; ) {
            ctrl_down_rms_avx2_tokens(dst, j*TB, std::min<int64_t>(T, (j + 1)*TB), nbuf.data());
        }
        dyn_done(ctr, nth);
    } else {
        for (int64_t j = ith; j < nj; j += nth) {
            ctrl_down_rms_avx2_tokens(dst, j*TB, std::min<int64_t>(T, (j + 1)*TB), nbuf.data());
        }
    }
#else
    (void) dst; (void) ith; (void) nth;
    GGML_ABORT("fused_ctrl_down_rms_op needs AVX2");
#endif
}

static inline void fused_ctrl_gfmix_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) userdata;
#if MODCHIP_INK2_HAS_AVX2_TARGET
    dyn_rows_run(dst, ith, nth, dst->ne[0] / 16, [&](int64_t q0, int64_t q1) {
        ctrl_gfmix_avx2_rows(dst, q0, q1);
    });
#else
    (void) dst; (void) ith; (void) nth;
    GGML_ABORT("fused_ctrl_gfmix_op needs AVX2");
#endif
}

} // namespace modchip_ink2
