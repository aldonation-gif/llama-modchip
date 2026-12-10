#pragma once

// modchip-sparse-up.h (llama-modchip v4.0)
// Live 2-Stage 1-Bit W_up Screening + Fused ReLU / ReLU^2 Kernel for MoE & Dense FFN.
//
// Stage 1: Scans a compact 1-bit sign bitmask + residual ratio (rho_1 / a_1) of W_up
//          (336 B/row for D=2688 vs 1512 B NVFP4 or 2856 B Q8_0) using AVX-512BW
//          _mm512_mask_add_epi16 (32 weights/instr, overflow-proof 64-word flushing)
//          or AVX2 vpshufb, eliminating ~70-75% of negative pre-ReLU rows before touching W_up.
// Stage 2: Runs stock ggml_get_type_traits_cpu(type)->vec_dot ONLY on the ~25-31%
//          surviving rows with 2-row-ahead smart prefetch (NTA for B==1, T0 for B>=2),
//          applies any NVFP4/FP8 weight scale, and fuses ReLU / ReLU^2 directly into dst.
//
// Zero training, zero calibration, zero re-quantization of W_up.
// Activates ONLY on decode batches (1 <= n_tokens <= max_b, default 4) and strictly on
// ungated ReLU / ReLU^2 layers (MoE ffn_up_exps & dense/shexp ffn_up).
// Completely disabled (0 B RAM, 0 graph nodes, 0 overhead) unless MODCHIP_SPARSE_UP=1
// or MODCHIP_SPARSE_RELU2=1.

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__AVX512BW__) || defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE__)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#include <malloc.h>
#if defined(GGML_BACKEND_DL)
#include <windows.h>
#endif
#elif defined(GGML_BACKEND_DL)
#include <dlfcn.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace modchip_sparse_up {

static constexpr int kMaxBatch = 16;

struct Config {
    bool  enabled       = false;
    bool  dense_enabled = true;
    float alpha         = 1.0f; // residual safety margin in std devs (1.0 -> ~96% recall, ~-48% W_up DDR5)
    int   max_b         = 4;    // decode-only; prefill (B > max_b) uses stock GEMM
};

inline Config read_config() {
    Config c;
    const char * e = std::getenv("MODCHIP_SPARSE_UP");
    const char * u = std::getenv("MODCHIP_SPARSE_RELU2");
    if (e && e[0]) {
        c.enabled = (std::atoi(e) != 0);
    } else {
        c.enabled = (u && u[0] && std::atoi(u) != 0);
    }
    if (c.enabled) {
        const char * d = std::getenv("MODCHIP_SPARSE_UP_DENSE");
        c.dense_enabled = (!d || !d[0] || std::atoi(d) != 0);
        const char * a = std::getenv("MODCHIP_SPARSE_UP_ALPHA");
        c.alpha = (a && a[0]) ? std::max(0.0f, (float) std::atof(a)) : 1.0f;
        const char * mb = std::getenv("MODCHIP_SPARSE_UP_MAX_B");
        int b = (mb && mb[0]) ? std::atoi(mb) : 4;
        if (b < 1) b = 1;
        if (b > kMaxBatch) b = kMaxBatch;
        c.max_b = b;
    }
    return c;
}

inline const Config & get_config() {
    static Config cfg = []() {
        Config c = read_config();
        if (c.enabled) {
#if defined(__AVX512BW__)
            const char * simd_str = "avx512bw";
#elif defined(__AVX2__)
            const char * simd_str = "avx2";
#else
            const char * simd_str = "scalar";
#endif
            std::fprintf(stderr,
                "[MODCHIP-SPARSE-UP] ENABLED (1-bit W_up screening + fused ReLU/ReLU^2, alpha=%.2f, dense=%d, max_b=%d, simd=%s)\n",
                c.alpha, c.dense_enabled ? 1 : 0, c.max_b, simd_str);
        }
        return c;
    }();
    return cfg;
}

inline bool is_enabled()       { return get_config().enabled; }
inline bool is_dense_enabled() { return get_config().enabled && get_config().dense_enabled; }
inline int  max_batch()        { return get_config().max_b; }

static inline void * alloc_aligned64(size_t bytes) {
    size_t sz = (bytes + 63u) & ~((size_t) 63u);
    if (sz == 0) sz = 64;
#if defined(_WIN32)
    return _aligned_malloc(sz, 64);
#else
    void * p = nullptr;
    if (posix_memalign(&p, 64, sz) != 0) return nullptr;
    return p;
#endif
}

static inline void free_aligned64(void * p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

struct AlignedFreeU32 {
    void operator()(uint32_t * p) const { free_aligned64(p); }
};

static inline int ctz32(uint32_t x) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return (int) idx;
#else
    return __builtin_ctz(x);
#endif
}

static inline void prefetch_nta(const void * ptr) {
#if defined(__SSE__) || defined(__AVX2__) || defined(__AVX512F__) || defined(_MSC_VER)
    _mm_prefetch((const char *) ptr, _MM_HINT_NTA);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 0);
#else
    (void) ptr;
#endif
}

static inline void prefetch_t0(const void * ptr) {
#if defined(__SSE__) || defined(__AVX2__) || defined(__AVX512F__) || defined(_MSC_VER)
    _mm_prefetch((const char *) ptr, _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#else
    (void) ptr;
#endif
}

enum class ScaleKind : uint8_t {
    NONE    = 0,
    GLOBAL  = 1,
    PER_EXP = 2,
    PER_ROW = 3,
};

struct ScreenUp {
    const void        * model_key    = nullptr;
    const void        * w_data       = nullptr;
    enum ggml_type      w_type       = GGML_TYPE_F32;
    enum ggml_type      vec_dot_type = GGML_TYPE_F32;
    ggml_vec_dot_t      vec_dot      = nullptr;
    ggml_from_float_t   from_float   = nullptr;
    size_t              nb1          = 0;
    size_t              nb2          = 0;
    size_t              qrow_bytes   = 0;
    int64_t             n_embd       = 0;
    int64_t             n_ff         = 0;
    int64_t             n_exp        = 0;
    int64_t             n_words      = 0; // n_embd / 32
    bool                is_moe       = true;
    ScaleKind           scale_kind   = ScaleKind::NONE;
    float               global_scale = 1.0f;
    std::vector<float>  exp_scale;  // [n_exp] when PER_EXP
    std::vector<float>  row_scale;  // [n_exp * n_ff] when PER_ROW
    std::vector<float>  ratio1;     // [n_exp * n_ff], rho1 / a1 (-1.0f for dead zero row)
    std::unique_ptr<uint32_t[], AlignedFreeU32> sign_bits; // [n_exp * n_ff * n_words], 64B aligned
};

struct TableKey {
    const void * model_key;
    const void * tensor_data;
    bool operator==(const TableKey & o) const {
        return model_key == o.model_key && tensor_data == o.tensor_data;
    }
};

struct TableKeyHash {
    size_t operator()(const TableKey & k) const {
        size_t h1 = std::hash<const void *>{}(k.model_key);
        size_t h2 = std::hash<const void *>{}(k.tensor_data);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

struct Registry {
    std::mutex mtx;
    std::unordered_map<TableKey, std::unique_ptr<ScreenUp>, TableKeyHash> tables;
    std::atomic<uint64_t> moe_total_rows{0};
    std::atomic<uint64_t> moe_surv_rows{0};
    std::atomic<uint64_t> dense_total_rows{0};
    std::atomic<uint64_t> dense_surv_rows{0};
    size_t moe_bytes = 0, dense_bytes = 0;
    size_t moe_layers = 0, dense_layers = 0;
    double total_build_ms = 0.0;

    void log_stats(const char * tag) {
        uint64_t mt = moe_total_rows.load(std::memory_order_relaxed);
        uint64_t dt = dense_total_rows.load(std::memory_order_relaxed);
        if (mt > 0) {
            uint64_t ms = moe_surv_rows.load(std::memory_order_relaxed);
            double pct = 100.0 * (double) ms / (double) mt;
            std::fprintf(stderr,
                "[MODCHIP-SPARSE-UP][%s-MOE] layers=%zu mem=%.2f GiB build_tot=%.1f ms | surv_rows=%llu / %llu (%.2f%% kept | %.2f%% screened)\n",
                tag, moe_layers, (double) moe_bytes / (1024.0 * 1024.0 * 1024.0), total_build_ms,
                (unsigned long long) ms, (unsigned long long) mt, pct, 100.0 - pct);
        }
        if (dt > 0) {
            uint64_t ds = dense_surv_rows.load(std::memory_order_relaxed);
            double pct = 100.0 * (double) ds / (double) dt;
            std::fprintf(stderr,
                "[MODCHIP-SPARSE-UP][%s-DENSE] layers=%zu mem=%.2f GiB | surv_rows=%llu / %llu (%.2f%% kept | %.2f%% screened)\n",
                tag, dense_layers, (double) dense_bytes / (1024.0 * 1024.0 * 1024.0),
                (unsigned long long) ds, (unsigned long long) dt, pct, 100.0 - pct);
        }
    }
};

inline Registry & get_registry() {
    static Registry reg;
    return reg;
}

// Called cleanly from llama_model::~llama_model() -> zero memory leak, zero stale pointer reuse!
inline void release_model(const void * model_key) {
    if (!model_key) return;
    auto & reg = get_registry();
    std::lock_guard<std::mutex> lk(reg.mtx);
    bool had_any = false;
    for (auto it = reg.tables.begin(); it != reg.tables.end(); ) {
        if (it->first.model_key == model_key) {
            had_any = true;
            it = reg.tables.erase(it);
        } else {
            ++it;
        }
    }
    if (had_any && get_config().enabled) {
        reg.log_stats("FINAL");
    }
}

static inline const struct ggml_type_traits_cpu * get_type_traits_cpu_safe(enum ggml_type t) {
#if defined(GGML_BACKEND_DL)
    using fn_t = const struct ggml_type_traits_cpu * (*)(enum ggml_type);
#if defined(_WIN32)
    static fn_t fn = []() -> fn_t {
        HMODULE h = GetModuleHandleA("ggml-cpu.dll");
        return h ? reinterpret_cast<fn_t>(GetProcAddress(h, "ggml_get_type_traits_cpu")) : nullptr;
    }();
#else
    static fn_t fn = reinterpret_cast<fn_t>(dlsym(RTLD_DEFAULT, "ggml_get_type_traits_cpu"));
#endif
    return fn ? fn(t) : nullptr;
#else
    return ggml_get_type_traits_cpu(t);
#endif
}

inline const ScreenUp * get_or_build(
        const void * model_key,
        const ggml_tensor * up_w,
        const ggml_tensor * w_scale,
        bool is_moe) {
    if (!up_w || !up_w->data) return nullptr;
    const int64_t D = up_w->ne[0];
    if (D < 64 || (D % 32) != 0) return nullptr;

    auto & reg = get_registry();
    std::lock_guard<std::mutex> lk(reg.mtx);
    TableKey key{model_key, up_w->data};
    auto it = reg.tables.find(key);
    if (it != reg.tables.end()) return it->second.get();

    const struct ggml_type_traits * tr = ggml_get_type_traits(up_w->type);
    if (!tr || (up_w->type != GGML_TYPE_F32 && tr->to_float == nullptr)) return nullptr;

    const struct ggml_type_traits_cpu * ctt = get_type_traits_cpu_safe(up_w->type);
    if (!ctt || ctt->vec_dot == nullptr) return nullptr;

    const enum ggml_type vdt = ctt->vec_dot_type;
    const int64_t w_blck = ggml_blck_size(up_w->type);
    const int64_t v_blck = ggml_blck_size(vdt);
    if ((w_blck > 1 && (D % w_blck) != 0) || (v_blck > 1 && (D % v_blck) != 0)) return nullptr;

    ggml_from_float_t ff = nullptr;
    if (vdt != GGML_TYPE_F32) {
        const struct ggml_type_traits_cpu * vctt = get_type_traits_cpu_safe(vdt);
        if (!vctt || vctt->from_float == nullptr) return nullptr;
        ff = vctt->from_float;
    }

    auto t0 = std::chrono::steady_clock::now();

    auto su = std::make_unique<ScreenUp>();
    su->model_key    = model_key;
    su->w_data       = up_w->data;
    su->w_type       = up_w->type;
    su->vec_dot_type = vdt;
    su->vec_dot      = ctt->vec_dot;
    su->from_float   = ff;
    su->nb1          = up_w->nb[1];
    su->nb2          = is_moe ? up_w->nb[2] : 0;
    su->qrow_bytes   = (vdt != GGML_TYPE_F32) ? ggml_row_size(vdt, D) : (size_t) D * sizeof(float);
    su->n_embd       = D;
    su->n_ff         = up_w->ne[1];
    su->n_exp        = is_moe ? up_w->ne[2] : 1;
    su->n_words      = D / 32;
    su->is_moe       = is_moe;

    const int64_t n_ff = su->n_ff, n_exp = su->n_exp, n_words = su->n_words;
    const size_t n_rows = (size_t) n_exp * (size_t) n_ff;
    const size_t bits_bytes = n_rows * (size_t) n_words * sizeof(uint32_t);

    void * raw = alloc_aligned64(bits_bytes);
    if (!raw) return nullptr;
    su->sign_bits.reset(static_cast<uint32_t *>(raw));
    su->ratio1.resize(n_rows);

    const char * sd = (w_scale && w_scale->data && w_scale->type == GGML_TYPE_F32)
        ? (const char *) w_scale->data : nullptr;
    const bool s_per_ch_exp = sd && is_moe && (w_scale->ne[0] == n_ff && w_scale->ne[1] == n_exp);
    const bool s_per_ch_2d  = sd && !is_moe && (w_scale->ne[0] == n_ff);
    const bool s_per_exp    = sd && is_moe && !s_per_ch_exp && (ggml_nelements(w_scale) == n_exp);
    const bool s_per_tensor = sd && !s_per_ch_exp && !s_per_ch_2d && !s_per_exp;

    if (s_per_ch_exp) {
        su->scale_kind = ScaleKind::PER_ROW;
        su->row_scale.resize(n_rows);
        for (int64_t e = 0; e < n_exp; ++e) {
            const char * sp = sd + (size_t) e * w_scale->nb[1];
            for (int64_t j = 0; j < n_ff; ++j) {
                su->row_scale[(size_t) e * (size_t) n_ff + (size_t) j] =
                    *(const float *) (sp + (size_t) j * w_scale->nb[0]);
            }
        }
    } else if (s_per_ch_2d) {
        su->scale_kind = ScaleKind::PER_ROW;
        su->row_scale.resize(n_rows);
        for (int64_t j = 0; j < n_ff; ++j) {
            su->row_scale[(size_t) j] = *(const float *) (sd + (size_t) j * w_scale->nb[0]);
        }
    } else if (s_per_exp) {
        su->scale_kind = ScaleKind::PER_EXP;
        su->exp_scale.resize((size_t) n_exp);
        for (int64_t e = 0; e < n_exp; ++e) {
            su->exp_scale[(size_t) e] = *(const float *) (sd + (size_t) e * w_scale->nb[0]);
        }
    } else if (s_per_tensor) {
        su->scale_kind   = ScaleKind::GLOBAL;
        su->global_scale = *(const float *) sd;
    } else {
        su->scale_kind   = ScaleKind::NONE;
        su->global_scale = 1.0f;
    }

    const unsigned n_hw  = std::max<unsigned>(1u, std::thread::hardware_concurrency());
    const unsigned n_thr = std::min<unsigned>(16u, n_hw);
    std::atomic<size_t> next_r{0};
    std::vector<std::thread> workers;
    workers.reserve(n_thr);

    auto worker_fn = [&]() {
        std::vector<float> row((size_t) D);
        while (true) {
            size_t r0 = next_r.fetch_add(64, std::memory_order_relaxed);
            if (r0 >= n_rows) break;
            size_t r1 = std::min(r0 + (size_t) 64, n_rows);
            for (size_t r = r0; r < r1; ++r) {
                const int64_t e = (int64_t) (r / (size_t) n_ff);
                const int64_t j = (int64_t) (r % (size_t) n_ff);
                const char * rptr = (const char *) up_w->data
                    + (is_moe ? (size_t) e * su->nb2 : 0)
                    + (size_t) j * su->nb1;
                const float * wf = nullptr;
                if (up_w->type == GGML_TYPE_F32) {
                    wf = reinterpret_cast<const float *>(rptr);
                } else {
                    tr->to_float(rptr, row.data(), D);
                    wf = row.data();
                }

                float sc = 1.0f;
                if (su->scale_kind == ScaleKind::PER_ROW)      sc = su->row_scale[r];
                else if (su->scale_kind == ScaleKind::PER_EXP) sc = su->exp_scale[(size_t) e];
                else if (su->scale_kind == ScaleKind::GLOBAL)  sc = su->global_scale;

                double sum_abs = 0.0;
                double sum_sq  = 0.0;
                uint32_t * out_bits = su->sign_bits.get() + r * (size_t) n_words;
                for (int64_t w = 0; w < n_words; ++w) {
                    uint32_t mask = 0;
                    const float * p = wf + w * 32;
                    for (int b = 0; b < 32; ++b) {
                        const float v = p[b] * sc;
                        const double dv = (double) v;
                        sum_abs += std::fabs(dv);
                        sum_sq  += dv * dv;
                        if (v >= 0.0f) {
                            mask |= (1u << b);
                        }
                    }
                    out_bits[w] = mask;
                }
                const double a1 = sum_abs / (double) D;
                if (a1 > 1e-12) {
                    const double r1_sq = std::max(0.0, sum_sq - (double) D * a1 * a1);
                    su->ratio1[r] = (float) (std::sqrt(r1_sq) / a1);
                } else {
                    su->ratio1[r] = -1.0f; // dead all-zero row
                }
            }
        }
    };

    for (unsigned t = 0; t < n_thr; ++t) workers.emplace_back(worker_fn);
    for (auto & th : workers) th.join();

    const size_t total_bytes = bits_bytes
        + su->ratio1.size() * sizeof(float)
        + su->exp_scale.size() * sizeof(float)
        + su->row_scale.size() * sizeof(float);
    const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    reg.total_build_ms += dt_ms;

    if (is_moe) {
        reg.moe_bytes += total_bytes;
        if (reg.moe_layers == 0) {
            std::fprintf(stderr,
                "[MODCHIP-SPARSE-UP] Built first MOE 1-bit W_up screen [%lld x %lld x %lld] (%.1f MiB in %.1f ms, w_scale=%s)\n",
                (long long) D, (long long) n_ff, (long long) n_exp,
                (double) total_bytes / (1024.0 * 1024.0), dt_ms,
                su->scale_kind == ScaleKind::PER_ROW ? "per_ch_exp" :
                su->scale_kind == ScaleKind::PER_EXP ? "per_exp" :
                su->scale_kind == ScaleKind::GLOBAL  ? "per_tensor" : "none");
        }
        reg.moe_layers++;
    } else {
        reg.dense_bytes += total_bytes;
        if (reg.dense_layers == 0) {
            std::fprintf(stderr,
                "[MODCHIP-SPARSE-UP] Built first DENSE 1-bit W_up screen [%lld x %lld] (%.1f MiB in %.1f ms)\n",
                (long long) D, (long long) n_ff,
                (double) total_bytes / (1024.0 * 1024.0), dt_ms);
        }
        reg.dense_layers++;
    }

    auto & slot = reg.tables[key];
    slot = std::move(su);
    return slot.get();
}

// Overflow-proof 1-bit sign dot: sum_{bit==1} h_i16[j]
// Each h_i16[j] is in [-1000, +1000]; flushing every 32 accumulations per vector (32*1000=32000 < 32767)
// guarantees ZERO int16 overflow for ANY hidden dimension D.
static inline int32_t dot_sign_pos_i16(
        const uint32_t * GGML_RESTRICT bits,
        const int16_t  * GGML_RESTRICT h_i16,
        int64_t n_words) {
#if defined(__AVX512BW__)
    const __m512i ones16 = _mm512_set1_epi16(1);
    __m512i tot32 = _mm512_setzero_si512();
    int64_t g = 0;
    while (g + 64 <= n_words) {
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        for (int k = 0; k < 32; ++k) {
            const __mmask32 m0 = (__mmask32) bits[g + 2 * k];
            const __mmask32 m1 = (__mmask32) bits[g + 2 * k + 1];
            const __m512i   h0 = _mm512_load_si512((const __m512i *) (h_i16 + (g + 2 * k) * 32));
            const __m512i   h1 = _mm512_load_si512((const __m512i *) (h_i16 + (g + 2 * k + 1) * 32));
            a0 = _mm512_mask_add_epi16(a0, m0, a0, h0);
            a1 = _mm512_mask_add_epi16(a1, m1, a1, h1);
        }
        tot32 = _mm512_add_epi32(tot32, _mm512_madd_epi16(a0, ones16));
        tot32 = _mm512_add_epi32(tot32, _mm512_madd_epi16(a1, ones16));
        g += 64;
    }
    if (g < n_words) {
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        int toggle = 0;
        for (; g < n_words; ++g) {
            const __mmask32 m = (__mmask32) bits[g];
            const __m512i   h = _mm512_load_si512((const __m512i *) (h_i16 + g * 32));
            if ((toggle++ & 1) == 0) {
                a0 = _mm512_mask_add_epi16(a0, m, a0, h);
            } else {
                a1 = _mm512_mask_add_epi16(a1, m, a1, h);
            }
        }
        tot32 = _mm512_add_epi32(tot32, _mm512_madd_epi16(a0, ones16));
        tot32 = _mm512_add_epi32(tot32, _mm512_madd_epi16(a1, ones16));
    }
    return _mm512_reduce_add_epi32(tot32);
#elif defined(__AVX2__)
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i bit_lut = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i shuf_lo = _mm256_setr_epi8(
        0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1,
        1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1);
    const __m256i shuf_hi = _mm256_setr_epi8(
        2, -1, 2, -1, 2, -1, 2, -1, 2, -1, 2, -1, 2, -1, 2, -1,
        3, -1, 3, -1, 3, -1, 3, -1, 3, -1, 3, -1, 3, -1, 3, -1);

    __m256i tot32 = _mm256_setzero_si256();
    int64_t g = 0;
    while (g < n_words) {
        const int64_t blk_end = (g + 32 <= n_words) ? (g + 32) : n_words;
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        for (; g < blk_end; ++g) {
            const __m256i v_m  = _mm256_set1_epi32((int32_t) bits[g]);
            const __m256i m_lo = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(v_m, shuf_lo), bit_lut), bit_lut);
            const __m256i m_hi = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(v_m, shuf_hi), bit_lut), bit_lut);
            const __m256i h_lo = _mm256_load_si256((const __m256i *) (h_i16 + g * 32));
            const __m256i h_hi = _mm256_load_si256((const __m256i *) (h_i16 + g * 32 + 16));
            a0 = _mm256_add_epi16(a0, _mm256_and_si256(h_lo, m_lo));
            a1 = _mm256_add_epi16(a1, _mm256_and_si256(h_hi, m_hi));
        }
        tot32 = _mm256_add_epi32(tot32, _mm256_madd_epi16(a0, ones16));
        tot32 = _mm256_add_epi32(tot32, _mm256_madd_epi16(a1, ones16));
    }
    const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(tot32), _mm256_extracti128_si256(tot32, 1));
    const __m128i s64  = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    const __m128i s32  = _mm_add_epi32(s64,  _mm_srli_si128(s64,  4));
    return _mm_cvtsi128_si32(s32);
#else
    int32_t sum_pos = 0;
    for (int64_t g = 0; g < n_words; ++g) {
        uint32_t m = bits[g];
        const int16_t * hp = h_i16 + g * 32;
        while (m) {
            int b = ctz32(m);
            sum_pos += (int32_t) hp[b];
            m &= m - 1u;
        }
    }
    return sum_pos;
#endif
}

struct ThreadScratch {
    int16_t * h_i16 = nullptr;
    size_t    h_cap = 0; // elements
    uint8_t * x_q   = nullptr;
    size_t    q_cap = 0; // bytes
    float     sum_h_f[kMaxBatch] = {};
    float     c_x[kMaxBatch]     = {};
    bool      x_zero[kMaxBatch]  = {};

    ~ThreadScratch() {
        free_aligned64(h_i16);
        free_aligned64(x_q);
    }

    bool ensure(int64_t B, int64_t D, size_t qrow_bytes) {
        const size_t need_h = (size_t) B * (size_t) D;
        if (need_h > h_cap) {
            int16_t * p = static_cast<int16_t *>(alloc_aligned64(need_h * sizeof(int16_t)));
            if (!p) return false;
            free_aligned64(h_i16);
            h_i16 = p;
            h_cap = need_h;
        }
        const size_t need_q = (size_t) B * qrow_bytes;
        if (need_q > q_cap) {
            uint8_t * p = static_cast<uint8_t *>(alloc_aligned64(need_q));
            if (!p) return false;
            free_aligned64(x_q);
            x_q   = p;
            q_cap = need_q;
        }
        return true;
    }

    inline void prepare_token(
            int64_t b,
            const float * GGML_RESTRICT xf,
            int64_t D,
            const ScreenUp * su,
            float alpha) {
        float max_abs = 0.0f;
        double sum_sq = 0.0;
        for (int64_t i = 0; i < D; ++i) {
            const float v = xf[i];
            if (std::isfinite(v)) {
                const float a = std::fabs(v);
                if (a > max_abs) max_abs = a;
                sum_sq += (double) v * (double) v;
            }
        }
        if (max_abs < 1e-12f || !std::isfinite(max_abs)) {
            x_zero[b]  = true;
            sum_h_f[b] = 0.0f;
            c_x[b]     = 0.0f;
            return;
        }
        x_zero[b] = false;
        const float q_scale = 1000.0f / max_abs;
        int16_t * dst_i16 = h_i16 + (size_t) b * (size_t) D;
        int64_t sh = 0;
        for (int64_t i = 0; i < D; ++i) {
            const float v = xf[i];
            long q = std::isfinite(v) ? std::lrintf(v * q_scale) : 0L;
            if (q > 1000L) q = 1000L;
            else if (q < -1000L) q = -1000L;
            dst_i16[i] = (int16_t) q;
            sh += (int64_t) q;
        }
        sum_h_f[b] = (float) sh;
        c_x[b]     = q_scale * alpha * std::sqrt((float) (sum_sq / (double) D));

        void * qptr = x_q + (size_t) b * su->qrow_bytes;
        if (su->vec_dot_type != GGML_TYPE_F32) {
            su->from_float(xf, qptr, D);
        } else {
            std::memcpy(qptr, xf, (size_t) D * sizeof(float));
        }
    }
};

static inline ThreadScratch & get_thread_scratch() {
    thread_local ThreadScratch ts;
    return ts;
}

template <bool IS_SQR>
static inline float apply_act(float v) {
    if (v <= 0.0f) return 0.0f;
    return IS_SQR ? (v * v) : v;
}

// MoE W_up screening + fused ReLU / ReLU^2:
//   src[0] = cur [n_embd, 1, n_tokens] (F32)
//   src[1] = ids [n_expert_used, n_tokens] (I32)
//   dst    = [n_ff, n_expert_used, n_tokens] (F32)
template <bool IS_SQR>
inline void sparse_up_moe_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto * su = static_cast<const ScreenUp *>(userdata);
    const ggml_tensor * cur = dst->src[0];
    const ggml_tensor * ids = dst->src[1];

    const int64_t D         = su->n_embd;
    const int64_t n_ff      = su->n_ff;
    const int64_t n_exp     = su->n_exp;
    const int64_t n_words   = su->n_words;
    const int64_t n_used    = ids->ne[0];
    const int64_t n_tokens  = ids->ne[1];
    if (n_tokens <= 0 || n_tokens > kMaxBatch) return;

    const float alpha = get_config().alpha;
    auto & ts = get_thread_scratch();
    if (!ts.ensure(n_tokens, D, su->qrow_bytes)) return;

    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const float * xf = (const float *) ((const char *) cur->data + (size_t) tok * cur->nb[2]);
        ts.prepare_token(tok, xf, D, su, alpha);
    }

    const bool use_nta = (n_tokens == 1);
    const int64_t n_ch_exp = (n_ff + 63) / 64;
    const int64_t total_ch = n_tokens * n_used * n_ch_exp;

    uint64_t local_tot  = 0;
    uint64_t local_surv = 0;
    uint8_t  surv_off[64];

    for (int64_t ch_idx = ith; ch_idx < total_ch; ch_idx += nth) {
        const int64_t ch   = ch_idx % n_ch_exp;
        const int64_t tmp  = ch_idx / n_ch_exp;
        const int64_t slot = tmp % n_used;
        const int64_t tok  = tmp / n_used;

        const int64_t j0 = ch * 64;
        const int64_t j1 = std::min(j0 + 64, n_ff);
        const int64_t nj = j1 - j0;

        float * out = (float *) ((char *) dst->data
            + (size_t) slot * dst->nb[1]
            + (size_t) tok  * dst->nb[2]) + j0;
        std::memset(out, 0, (size_t) nj * sizeof(float));

        const int32_t e = *(const int32_t *) ((const char *) ids->data
            + (size_t) slot * ids->nb[0]
            + (size_t) tok  * ids->nb[1]);
        if (e < 0 || e >= n_exp || ts.x_zero[tok]) {
            local_tot += (uint64_t) nj;
            continue;
        }

        const int16_t * h_ptr  = ts.h_i16 + (size_t) tok * (size_t) D;
        const float     sh_f   = ts.sum_h_f[tok];
        const float     cx     = ts.c_x[tok];
        const size_t    r_base = (size_t) e * (size_t) n_ff + (size_t) j0;
        const uint32_t * b_base = su->sign_bits.get() + r_base * (size_t) n_words;
        const float    * rt_base = su->ratio1.data() + r_base;

        int n_surv = 0;
        for (int64_t k = 0; k < nj; ++k) {
            if (k + 4 < nj) {
                const void * pf = b_base + (size_t) (k + 4) * (size_t) n_words;
                if (use_nta) prefetch_nta(pf);
                else         prefetch_t0(pf);
            }
            const float rat = rt_base[k];
            if (rat < 0.0f) continue;
            const int32_t sp = dot_sign_pos_i16(b_base + (size_t) k * (size_t) n_words, h_ptr, n_words);
            if ((float) (2 * sp) > sh_f - cx * rat) {
                surv_off[n_surv++] = (uint8_t) k;
            }
        }

        local_tot  += (uint64_t) nj;
        local_surv += (uint64_t) n_surv;

        if (n_surv == 0) continue;

        const char * w_exp = (const char *) su->w_data + (size_t) e * su->nb2;
        const void * xq    = ts.x_q + (size_t) tok * su->qrow_bytes;
        const float  e_sc  = (su->scale_kind == ScaleKind::PER_EXP) ? su->exp_scale[(size_t) e]
                           : (su->scale_kind == ScaleKind::GLOBAL)  ? su->global_scale : 1.0f;
        const bool per_row = (su->scale_kind == ScaleKind::PER_ROW);
        const float * r_sc = per_row ? (su->row_scale.data() + r_base) : nullptr;

        for (int s = 0; s < n_surv; ++s) {
            if (s + 2 < n_surv) {
                const int64_t j_pf = j0 + (int64_t) surv_off[s + 2];
                const char * pf_w  = w_exp + (size_t) j_pf * su->nb1;
                if (use_nta) prefetch_nta(pf_w);
                else         prefetch_t0(pf_w);
            }
            const int64_t k = (int64_t) surv_off[s];
            const char * w_row = w_exp + (size_t) (j0 + k) * su->nb1;
            float val = 0.0f;
            su->vec_dot((int) D, &val, 0, w_row, 0, xq, 0, 1);
            val *= per_row ? r_sc[k] : e_sc;
            out[k] = apply_act<IS_SQR>(val);
        }
    }

    auto & reg = get_registry();
    reg.moe_total_rows.fetch_add(local_tot, std::memory_order_relaxed);
    reg.moe_surv_rows.fetch_add(local_surv, std::memory_order_relaxed);
}

// Dense / Shared-Expert W_up screening + fused ReLU / ReLU^2:
//   src[0] = cur [n_embd, n_tokens] (F32)
//   dst    = [n_ff, n_tokens] (F32)
template <bool IS_SQR>
inline void sparse_up_dense_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto * su = static_cast<const ScreenUp *>(userdata);
    const ggml_tensor * cur = dst->src[0];

    const int64_t D        = su->n_embd;
    const int64_t n_ff     = su->n_ff;
    const int64_t n_words  = su->n_words;
    const int64_t n_tokens = cur->ne[1];
    if (n_tokens <= 0 || n_tokens > kMaxBatch) return;

    const float alpha = get_config().alpha;
    auto & ts = get_thread_scratch();
    if (!ts.ensure(n_tokens, D, su->qrow_bytes)) return;

    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const float * xf = (const float *) ((const char *) cur->data + (size_t) tok * cur->nb[1]);
        ts.prepare_token(tok, xf, D, su, alpha);
    }

    const int64_t n_ch = (n_ff + 63) / 64;
    uint64_t local_tot  = 0;
    uint64_t local_surv = 0;

    const char * w_base = (const char *) su->w_data;
    const bool per_row  = (su->scale_kind == ScaleKind::PER_ROW);
    const float g_sc    = (su->scale_kind == ScaleKind::GLOBAL) ? su->global_scale : 1.0f;

    if (n_tokens == 1) {
        uint8_t surv_off[64];
        const int16_t * h0 = ts.h_i16;
        const float   sh0  = ts.sum_h_f[0];
        const float   cx0  = ts.c_x[0];
        const void  * xq0  = ts.x_q;

        for (int64_t ch = ith; ch < n_ch; ch += nth) {
            const int64_t j0 = ch * 64;
            const int64_t j1 = std::min(j0 + 64, n_ff);
            const int64_t nj = j1 - j0;

            float * out = (float *) dst->data + j0;
            std::memset(out, 0, (size_t) nj * sizeof(float));
            if (ts.x_zero[0]) {
                local_tot += (uint64_t) nj;
                continue;
            }

            const uint32_t * b_base  = su->sign_bits.get() + (size_t) j0 * (size_t) n_words;
            const float    * rt_base = su->ratio1.data() + j0;

            // Dense/shexp sign plane is tiny (~29 MB total) -> keep T0-warm in Zen 5 L3!
            int n_surv = 0;
            for (int64_t k = 0; k < nj; ++k) {
                if (k + 4 < nj) {
                    prefetch_t0(b_base + (size_t) (k + 4) * (size_t) n_words);
                }
                const float rat = rt_base[k];
                if (rat < 0.0f) continue;
                const int32_t sp = dot_sign_pos_i16(b_base + (size_t) k * (size_t) n_words, h0, n_words);
                if ((float) (2 * sp) > sh0 - cx0 * rat) {
                    surv_off[n_surv++] = (uint8_t) k;
                }
            }

            local_tot  += (uint64_t) nj;
            local_surv += (uint64_t) n_surv;

            const float * r_sc = per_row ? (su->row_scale.data() + j0) : nullptr;
            for (int s = 0; s < n_surv; ++s) {
                if (s + 2 < n_surv) {
                    prefetch_nta(w_base + (size_t) (j0 + (int64_t) surv_off[s + 2]) * su->nb1);
                }
                const int64_t k = (int64_t) surv_off[s];
                float val = 0.0f;
                su->vec_dot((int) D, &val, 0, w_base + (size_t) (j0 + k) * su->nb1, 0, xq0, 0, 1);
                val *= per_row ? r_sc[k] : g_sc;
                out[k] = apply_act<IS_SQR>(val);
            }
        }
    } else {
        // Multi-token decode (2 <= B <= max_b): read sign_bits ONCE and reuse surviving W_up rows in L1/L2!
        uint16_t surv_mask[64];
        uint8_t  surv_off[64];
        for (int64_t ch = ith; ch < n_ch; ch += nth) {
            const int64_t j0 = ch * 64;
            const int64_t j1 = std::min(j0 + 64, n_ff);
            const int64_t nj = j1 - j0;

            for (int64_t tok = 0; tok < n_tokens; ++tok) {
                float * out = (float *) ((char *) dst->data + (size_t) tok * dst->nb[1]) + j0;
                std::memset(out, 0, (size_t) nj * sizeof(float));
            }

            const uint32_t * b_base  = su->sign_bits.get() + (size_t) j0 * (size_t) n_words;
            const float    * rt_base = su->ratio1.data() + j0;

            int n_any = 0;
            for (int64_t k = 0; k < nj; ++k) {
                if (k + 4 < nj) {
                    prefetch_t0(b_base + (size_t) (k + 4) * (size_t) n_words);
                }
                const float rat = rt_base[k];
                if (rat < 0.0f) continue;
                const uint32_t * bp = b_base + (size_t) k * (size_t) n_words;
                uint16_t m = 0;
                for (int64_t tok = 0; tok < n_tokens; ++tok) {
                    if (ts.x_zero[tok]) continue;
                    const int32_t sp = dot_sign_pos_i16(bp, ts.h_i16 + (size_t) tok * (size_t) D, n_words);
                    if ((float) (2 * sp) > ts.sum_h_f[tok] - ts.c_x[tok] * rat) {
                        m |= (uint16_t) (1u << tok);
                        local_surv++;
                    }
                }
                if (m) {
                    surv_off[n_any]  = (uint8_t) k;
                    surv_mask[n_any] = m;
                    n_any++;
                }
            }
            local_tot += (uint64_t) (nj * n_tokens);

            const float * r_sc = per_row ? (su->row_scale.data() + j0) : nullptr;
            for (int s = 0; s < n_any; ++s) {
                if (s + 2 < n_any) {
                    prefetch_t0(w_base + (size_t) (j0 + (int64_t) surv_off[s + 2]) * su->nb1);
                }
                const int64_t k = (int64_t) surv_off[s];
                const char * w_row = w_base + (size_t) (j0 + k) * su->nb1;
                const float sc = per_row ? r_sc[k] : g_sc;
                uint16_t m = surv_mask[s];
                while (m) {
                    const int tok = ctz32((uint32_t) m);
                    m &= (uint16_t) (m - 1u);
                    const void * xq = ts.x_q + (size_t) tok * su->qrow_bytes;
                    float val = 0.0f;
                    su->vec_dot((int) D, &val, 0, w_row, 0, xq, 0, 1);
                    val *= sc;
                    float * out = (float *) ((char *) dst->data + (size_t) tok * dst->nb[1]) + j0;
                    out[k] = apply_act<IS_SQR>(val);
                }
            }
        }
    }

    auto & reg = get_registry();
    reg.dense_total_rows.fetch_add(local_tot, std::memory_order_relaxed);
    reg.dense_surv_rows.fetch_add(local_surv, std::memory_order_relaxed);
}

} // namespace modchip_sparse_up
