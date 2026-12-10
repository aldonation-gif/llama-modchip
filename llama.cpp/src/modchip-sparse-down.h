#pragma once

// modchip-sparse-down.h (v3 - Zero-RAM-Bloat Q4_32 + MADV_DONTNEED + AVX-512/AVX2 + Model-Scoped Lifetime)
// Exact Algebraic Zero-Product Elimination (W_down^T Column-Major Sparse AXPY) for ReLU / ReLU^2 MoE & Dense FFN.
// On ReLU^2 MoE (e.g. Nemotron-3.5 / REAP96), ~92% of routed neurons and ~87% of shared-expert neurons are literal 0.0f.
// Formats (MODCHIP_SPARSE_DOWN_FMT):
//   - q4_32 (default for zero RAM bloat): per-32-element symmetric 4-bit nibbles + FP16 block scales (0.5625 B/wt == NVFP4!)
//   - q8_64                             : per-64-element symmetric INT8 + FP32 tile scales (1.0625 B/wt)
//   - fp16                              : IEEE-754 FP16 via native vcvtph2ps (2.0 B/wt)
// Release original mmap pages (MODCHIP_SPARSE_DOWN_RELEASE=1, default ON):
//   - Calls madvise(MADV_DONTNEED) on strictly interior 4KB pages of down_w->data after transpose -> ~0 GiB net RAM overhead!
// Completely disabled (0 bytes RAM, 0 graph nodes, 0 overhead) unless MODCHIP_SPARSE_DOWN=1.

#include "ggml.h"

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

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE__) || defined(__F16C__)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace modchip_sparse_down {

enum class Fmt : int {
    Q4_32 = 0,
    Q8_64 = 1,
    FP16  = 2,
};

struct Config {
    bool  enabled       = false;
    bool  dense_enabled = false;
    bool  release_orig  = true;
    float tau           = 0.0f; // 0.0f = strictly exact zero elimination (a > 0.0f)
    Fmt   fmt           = Fmt::Q4_32;
};

inline Config read_config() {
    Config c;
    const char * e = std::getenv("MODCHIP_SPARSE_DOWN");
    const char * u = std::getenv("MODCHIP_SPARSE_RELU2");
    if (e && e[0]) {
        c.enabled = (std::atoi(e) != 0);
    } else {
        c.enabled = (u && u[0] && std::atoi(u) != 0);
    }
    if (c.enabled) {
        const char * d = std::getenv("MODCHIP_SPARSE_DOWN_DENSE");
        c.dense_enabled = (!d || !d[0] || std::atoi(d) != 0);
        const char * r = std::getenv("MODCHIP_SPARSE_DOWN_RELEASE");
        c.release_orig = (!r || !r[0] || std::atoi(r) != 0);
        const char * t = std::getenv("MODCHIP_SPARSE_DOWN_TAU");
        c.tau = (t && t[0]) ? std::max(0.0f, (float)std::atof(t)) : 0.0f;
        const char * f = std::getenv("MODCHIP_SPARSE_DOWN_FMT");
        if (f && (std::strcmp(f, "fp16") == 0 || std::strcmp(f, "FP16") == 0)) {
            c.fmt = Fmt::FP16;
        } else if (f && (std::strcmp(f, "q8_64") == 0 || std::strcmp(f, "Q8_64") == 0)) {
            c.fmt = Fmt::Q8_64;
        } else {
            c.fmt = Fmt::Q4_32;
        }
    }
    return c;
}

inline const Config & get_config() {
    static Config cfg = []() {
        Config c = read_config();
        if (c.enabled) {
            const char * fname = (c.fmt == Fmt::FP16) ? "fp16" : (c.fmt == Fmt::Q8_64 ? "q8_64" : "q4_32");
            std::fprintf(stderr,
                "[MODCHIP-SPARSE-DOWN] ENABLED (ReLU^2 W_down^T Column-Major Sparse AXPY, fmt=%s, dense=%d, release=%d, tau=%.4f)\n",
                fname, c.dense_enabled ? 1 : 0, c.release_orig ? 1 : 0, c.tau);
        }
        return c;
    }();
    return cfg;
}

inline bool is_enabled()       { return get_config().enabled; }
inline bool is_dense_enabled() { return get_config().enabled && get_config().dense_enabled; }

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

struct AlignedFree {
    void operator()(uint8_t * p) const { free_aligned64(p); }
};

struct TransposedDown {
    const void * model_key = nullptr;
    int64_t n_ff    = 0;
    int64_t n_embd  = 0;
    int64_t col_str = 0; // padded to 64 elements
    int64_t n_tiles = 0; // col_str / 64 (for Q8_64)
    int64_t n_blk32 = 0; // col_str / 32 (for Q4_32)
    int64_t n_exp   = 0;
    Fmt     fmt     = Fmt::Q4_32;
    bool    is_moe  = true;
    // Q8_64: [e][tile64][j] float scales; Q4_32: [e][blk32][j] ggml_fp16_t scales (L1D-friendly!)
    std::vector<float>       tile_scales_f32;
    std::vector<ggml_fp16_t> blk32_scales_f16;
    std::unique_ptr<uint8_t[], AlignedFree> data; // Q4_32: col_str/2 B/col; Q8_64: col_str B/col; FP16: 2*col_str B/col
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
    std::unordered_map<TableKey, std::unique_ptr<TransposedDown>, TableKeyHash> tables;
    std::atomic<uint64_t> moe_total_cols{0};
    std::atomic<uint64_t> moe_active_cols{0};
    std::atomic<uint64_t> dense_total_cols{0};
    std::atomic<uint64_t> dense_active_cols{0};
    size_t moe_bytes = 0, dense_bytes = 0, released_bytes = 0;
    size_t moe_layers = 0, dense_layers = 0;
    double total_build_ms = 0.0;

    void log_stats(const char * tag) {
        uint64_t mt = moe_total_cols.load(std::memory_order_relaxed);
        uint64_t dt = dense_total_cols.load(std::memory_order_relaxed);
        if (mt > 0) {
            uint64_t ma = moe_active_cols.load(std::memory_order_relaxed);
            double pct = 100.0 * (double)ma / (double)mt;
            std::fprintf(stderr,
                "[MODCHIP-SPARSE-DOWN][%s-MOE] layers=%zu mem=%.2f GiB released=%.2f GiB build_tot=%.1f ms | active_cols=%llu / %llu (%.2f%% active | %.2f%% skipped)\n",
                tag, moe_layers,
                (double)moe_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)released_bytes / (1024.0 * 1024.0 * 1024.0),
                total_build_ms,
                (unsigned long long)ma, (unsigned long long)mt, pct, 100.0 - pct);
        }
        if (dt > 0) {
            uint64_t da = dense_active_cols.load(std::memory_order_relaxed);
            double pct = 100.0 * (double)da / (double)dt;
            std::fprintf(stderr,
                "[MODCHIP-SPARSE-DOWN][%s-DENSE] layers=%zu mem=%.2f GiB | active_cols=%llu / %llu (%.2f%% active | %.2f%% skipped)\n",
                tag, dense_layers, (double)dense_bytes / (1024.0 * 1024.0 * 1024.0),
                (unsigned long long)da, (unsigned long long)dt, pct, 100.0 - pct);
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

#if defined(__linux__)
// Verify via /proc/self/maps that [p0, p1) lies strictly inside a read-only
// file-backed mmap (perms "r--p" or "r--s", inode > 0, path starting with '/').
// Never calls MADV_DONTNEED on anonymous RAM (--no-mmap) where Linux zeroes pages!
static inline bool is_readonly_file_mmap_range(uintptr_t p0, uintptr_t p1) {
    FILE * f = std::fopen("/proc/self/maps", "r");
    if (!f) return false;
    char line[512];
    bool ok = false;
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long lo = 0, hi = 0, off = 0, ino = 0;
        char perms[8] = {};
        char dev[16] = {};
        int path_idx = -1;
        if (std::sscanf(line, "%llx-%llx %7s %llx %15s %llu %n",
                        &lo, &hi, perms, &off, dev, &ino, &path_idx) >= 6) {
            if ((uintptr_t)lo <= p0 && p1 <= (uintptr_t)hi) {
                const char * path = (path_idx >= 0) ? (line + path_idx) : "";
                while (*path == ' ' || *path == '\t') ++path;
                ok = (perms[0] == 'r' && perms[1] == '-' && (perms[3] == 'p' || perms[3] == 's') &&
                      ino > 0 && path[0] == '/');
                break;
            }
        }
    }
    std::fclose(f);
    return ok;
}
#endif

static inline size_t release_interior_mmap_pages(const ggml_tensor * t) {
#if defined(__linux__)
    if (!t || !t->data) return 0;
    const size_t nbytes = ggml_nbytes(t);
    const size_t pgsz = (size_t)sysconf(_SC_PAGESIZE);
    if (pgsz == 0 || nbytes < 2 * pgsz) return 0;
    uintptr_t start = (uintptr_t)t->data;
    uintptr_t end   = start + nbytes;
    uintptr_t p0    = (start + pgsz - 1) & ~(pgsz - 1);
    uintptr_t p1    = end & ~(pgsz - 1);
    if (p1 > p0 && is_readonly_file_mmap_range(p0, p1)) {
        if (madvise((void *)p0, p1 - p0, MADV_DONTNEED) == 0) {
            return (size_t)(p1 - p0);
        }
    }
#else
    (void)t;
#endif
    return 0;
}

static inline float fp16_to_f32_fast(ggml_fp16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return ggml_fp16_to_fp32(h);
#endif
}

inline const TransposedDown * get_or_build(const void * model_key, const ggml_tensor * down_w, const ggml_tensor * w_scale, bool is_moe) {
    auto & reg = get_registry();
    std::lock_guard<std::mutex> lk(reg.mtx);
    TableKey key{model_key, down_w->data};
    auto it = reg.tables.find(key);
    if (it != reg.tables.end()) return it->second.get();

    const struct ggml_type_traits * tr = ggml_get_type_traits(down_w->type);
    if (!tr || (down_w->type != GGML_TYPE_F32 && !tr->to_float) || !down_w->data) return nullptr;

    auto t0 = std::chrono::steady_clock::now();

    auto td = std::make_unique<TransposedDown>();
    td->model_key = model_key;
    td->n_ff      = down_w->ne[0];
    td->n_embd    = down_w->ne[1];
    td->col_str   = (td->n_embd + 63) & ~int64_t(63);
    td->n_tiles   = td->col_str / 64;
    td->n_blk32   = td->col_str / 32;
    td->n_exp     = is_moe ? down_w->ne[2] : 1;
    // Keep dense/shexp in Q8_64 when Q4_32 is selected? No: honor exact fmt (shexp Q4_32 is 0.12 GiB, Q8_64 is 0.23 GiB).
    td->fmt       = get_config().fmt;
    td->is_moe    = is_moe;

    const int64_t n_ff = td->n_ff, n_embd = td->n_embd, col_str = td->col_str;
    const int64_t n_tiles = td->n_tiles, n_blk32 = td->n_blk32, n_exp = td->n_exp;
    const size_t n_cols = (size_t)n_exp * (size_t)n_ff;

    size_t col_bytes = 0, sbytes = 0;
    if (td->fmt == Fmt::FP16) {
        col_bytes = (size_t)col_str * sizeof(ggml_fp16_t);
    } else if (td->fmt == Fmt::Q8_64) {
        col_bytes = (size_t)col_str * sizeof(int8_t);
        td->tile_scales_f32.resize((size_t)n_exp * (size_t)n_tiles * (size_t)n_ff);
        sbytes = td->tile_scales_f32.size() * sizeof(float);
    } else {
        col_bytes = (size_t)(col_str / 2); // 32 bytes per 64-weight tile!
        td->blk32_scales_f16.resize((size_t)n_exp * (size_t)n_blk32 * (size_t)n_ff);
        sbytes = td->blk32_scales_f16.size() * sizeof(ggml_fp16_t);
    }
    const size_t dbytes = n_cols * col_bytes;

    void * raw = alloc_aligned64(dbytes);
    if (!raw) {
        return nullptr;
    }
    td->data.reset(static_cast<uint8_t *>(raw));

    const char * sd = (w_scale && w_scale->data && w_scale->type == GGML_TYPE_F32) ? (const char *)w_scale->data : nullptr;
    const bool s_per_ch_exp = sd && is_moe && (w_scale->ne[0] == n_embd && w_scale->ne[1] == n_exp);
    const bool s_per_ch_2d  = sd && !is_moe && (w_scale->ne[0] == n_embd);
    const bool s_per_exp    = sd && is_moe && !s_per_ch_exp && (ggml_nelements(w_scale) == n_exp);
    const bool s_per_tensor = sd && !s_per_ch_exp && !s_per_ch_2d && !s_per_exp;
    const float s_global    = s_per_tensor ? *(const float *)sd : 1.0f;

    auto encode_column = [&](int64_t e, int64_t j, const float * col) {
        const size_t col_idx = (size_t)e * (size_t)n_ff + (size_t)j;
        if (td->fmt == Fmt::FP16) {
            ggml_fp16_t * hdst = reinterpret_cast<ggml_fp16_t *>(td->data.get()) + col_idx * (size_t)col_str;
            ggml_fp32_to_fp16_row(col, hdst, col_str);
        } else if (td->fmt == Fmt::Q8_64) {
            int8_t * qdst = reinterpret_cast<int8_t *>(td->data.get()) + col_idx * (size_t)col_str;
            for (int64_t tl = 0; tl < n_tiles; ++tl) {
                const float * cptr = col + tl * 64;
                float amax = 0.0f;
                for (int k = 0; k < 64; ++k) {
                    float a = std::fabs(cptr[k]);
                    if (a > amax) amax = a;
                }
                const float sc = amax / 127.0f;
                const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                td->tile_scales_f32[((size_t)e * (size_t)n_tiles + (size_t)tl) * (size_t)n_ff + (size_t)j] = sc;
                int8_t * qtile = qdst + tl * 64;
                for (int k = 0; k < 64; ++k) {
                    int q = (int)std::lrintf(cptr[k] * inv_sc);
                    if (q > 127) q = 127;
                    else if (q < -127) q = -127;
                    qtile[k] = (int8_t)q;
                }
            }
        } else {
            // Q4_32: each 64-weight tile packs low nibble = col[0..31] + 8, high nibble = col[32..63] + 8
            uint8_t * qdst = td->data.get() + col_idx * (size_t)(col_str / 2);
            for (int64_t tl = 0; tl < n_tiles; ++tl) {
                const float * c0 = col + tl * 64;
                const float * c1 = col + tl * 64 + 32;
                float am0 = 0.0f, am1 = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    float a0 = std::fabs(c0[k]); if (a0 > am0) am0 = a0;
                    float a1 = std::fabs(c1[k]); if (a1 > am1) am1 = a1;
                }
                const float sc0 = am0 / 7.0f, inv0 = (am0 > 1e-12f) ? (7.0f / am0) : 0.0f;
                const float sc1 = am1 / 7.0f, inv1 = (am1 > 1e-12f) ? (7.0f / am1) : 0.0f;
                const size_t b0 = (size_t)e * (size_t)n_blk32 + (size_t)(tl * 2);
                td->blk32_scales_f16[(b0 + 0) * (size_t)n_ff + (size_t)j] = ggml_fp32_to_fp16(sc0);
                td->blk32_scales_f16[(b0 + 1) * (size_t)n_ff + (size_t)j] = ggml_fp32_to_fp16(sc1);
                uint8_t * ptile = qdst + tl * 32;
                for (int k = 0; k < 32; ++k) {
                    int q0 = (int)std::lrintf(c0[k] * inv0);
                    int q1 = (int)std::lrintf(c1[k] * inv1);
                    if (q0 > 7) q0 = 7; else if (q0 < -7) q0 = -7;
                    if (q1 > 7) q1 = 7; else if (q1 < -7) q1 = -7;
                    ptile[k] = (uint8_t)((q0 + 8) | ((q1 + 8) << 4));
                }
            }
        }
    };

    const unsigned n_hw = std::max<unsigned>(1u, std::thread::hardware_concurrency());
    const unsigned n_thr = is_moe ? std::min<unsigned>((unsigned)n_exp, n_hw) : n_hw;
    std::vector<std::thread> workers;
    workers.reserve(n_thr);

    if (is_moe) {
        std::atomic<int64_t> next_e{0};
        auto worker_fn = [&]() {
            std::vector<float> mat((size_t)n_embd * (size_t)n_ff);
            std::vector<float> col((size_t)col_str, 0.0f);
            while (true) {
                int64_t e = next_e.fetch_add(1, std::memory_order_relaxed);
                if (e >= n_exp) break;
                const char * eptr = (const char *)down_w->data + (size_t)e * down_w->nb[2];
                const float s_e = s_per_exp ? *(const float *)(sd + (size_t)e * w_scale->nb[0]) : s_global;
                const char * sp_e = s_per_ch_exp ? (sd + (size_t)e * w_scale->nb[1]) : nullptr;

                for (int64_t i = 0; i < n_embd; ++i) {
                    const void * rptr = eptr + (size_t)i * down_w->nb[1];
                    float * dst_r = mat.data() + (size_t)i * (size_t)n_ff;
                    if (down_w->type == GGML_TYPE_F32) {
                        std::memcpy(dst_r, rptr, (size_t)n_ff * sizeof(float));
                    } else {
                        tr->to_float(rptr, dst_r, n_ff);
                    }
                    const float sc_i = sp_e ? *(const float *)(sp_e + (size_t)i * w_scale->nb[0]) : s_e;
                    if (sc_i != 1.0f) {
                        for (int64_t j = 0; j < n_ff; ++j) dst_r[j] *= sc_i;
                    }
                }
                for (int64_t j = 0; j < n_ff; ++j) {
                    for (int64_t i = 0; i < n_embd; ++i) col[i] = mat[(size_t)i * (size_t)n_ff + (size_t)j];
                    for (int64_t i = n_embd; i < col_str; ++i) col[i] = 0.0f;
                    encode_column(e, j, col.data());
                }
            }
        };
        for (unsigned t = 0; t < n_thr; ++t) workers.emplace_back(worker_fn);
        for (auto & th : workers) th.join();
    } else {
        std::vector<float> mat((size_t)n_embd * (size_t)n_ff);
        {
            std::atomic<int64_t> next_r{0};
            auto deq_fn = [&]() {
                while (true) {
                    int64_t i = next_r.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_embd) break;
                    const void * rptr = (const char *)down_w->data + (size_t)i * down_w->nb[1];
                    float * dst_r = mat.data() + (size_t)i * (size_t)n_ff;
                    if (down_w->type == GGML_TYPE_F32) {
                        std::memcpy(dst_r, rptr, (size_t)n_ff * sizeof(float));
                    } else {
                        tr->to_float(rptr, dst_r, n_ff);
                    }
                    const float sc_i = s_per_ch_2d ? *(const float *)(sd + (size_t)i * w_scale->nb[0]) : s_global;
                    if (sc_i != 1.0f) {
                        for (int64_t j = 0; j < n_ff; ++j) dst_r[j] *= sc_i;
                    }
                }
            };
            workers.clear();
            for (unsigned t = 0; t < n_thr; ++t) workers.emplace_back(deq_fn);
            for (auto & th : workers) th.join();
        }
        {
            std::atomic<int64_t> next_j{0};
            auto tr_fn = [&]() {
                std::vector<float> col((size_t)col_str, 0.0f);
                while (true) {
                    int64_t j = next_j.fetch_add(1, std::memory_order_relaxed);
                    if (j >= n_ff) break;
                    for (int64_t i = 0; i < n_embd; ++i) col[i] = mat[(size_t)i * (size_t)n_ff + (size_t)j];
                    for (int64_t i = n_embd; i < col_str; ++i) col[i] = 0.0f;
                    encode_column(0, j, col.data());
                }
            };
            workers.clear();
            for (unsigned t = 0; t < n_thr; ++t) workers.emplace_back(tr_fn);
            for (auto & th : workers) th.join();
        }
    }

    // Drop strictly interior mmap pages of original row-major down_w so RSS stays flat!
    size_t rel = get_config().release_orig ? release_interior_mmap_pages(down_w) : 0;
    reg.released_bytes += rel;

    double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    reg.total_build_ms += dt_ms;
    const char * fname = (td->fmt == Fmt::FP16) ? "fp16" : (td->fmt == Fmt::Q8_64 ? "q8_64" : "q4_32");
    if (is_moe) {
        reg.moe_bytes += dbytes + sbytes;
        if (reg.moe_layers == 0) {
            std::fprintf(stderr,
                "[MODCHIP-SPARSE-DOWN] Built first MOE W_down^T [%lld x %lld x %lld] (fmt=%s, %.1f MiB, freed=%.1f MiB in %.1f ms, w_scale=%s)\n",
                (long long)n_ff, (long long)n_embd, (long long)n_exp, fname,
                (double)(dbytes + sbytes) / (1024.0 * 1024.0),
                (double)rel / (1024.0 * 1024.0), dt_ms,
                s_per_ch_exp ? "per_ch_exp" : (s_per_exp ? "per_exp" : (s_per_tensor ? "per_tensor" : "none")));
        }
        reg.moe_layers++;
    } else {
        reg.dense_bytes += dbytes + sbytes;
        if (reg.dense_layers == 0) {
            std::fprintf(stderr,
                "[MODCHIP-SPARSE-DOWN] Built first DENSE W_down^T [%lld x %lld] (fmt=%s, %.1f MiB, freed=%.1f MiB in %.1f ms)\n",
                (long long)n_ff, (long long)n_embd, fname,
                (double)(dbytes + sbytes) / (1024.0 * 1024.0),
                (double)rel / (1024.0 * 1024.0), dt_ms);
        }
        reg.dense_layers++;
    }

    auto & slot = reg.tables[key];
    slot = std::move(td);
    return slot.get();
}

static inline void sparse_axpy_slice_q4_32(
        float * GGML_RESTRICT out,
        int64_t c0,
        int64_t c1,
        const uint8_t * GGML_RESTRICT exp_pbase,
        const ggml_fp16_t * GGML_RESTRICT exp_bscales, // [n_blk32][n_ff]
        int64_t n_ff,
        int64_t col_str,
        const int32_t * GGML_RESTRICT act_idx,
        const float   * GGML_RESTRICT act_val,
        int nnz) {
    if (nnz == 0) {
        std::memset(out + c0, 0, (size_t)(c1 - c0) * sizeof(float));
        return;
    }
    const int64_t col_bytes = col_str >> 1;

#if defined(__AVX512F__)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i bias8  = _mm256_set1_epi8(8);
    int64_t i = c0;
    for (; i + 64 <= c1; i += 64) {
        const size_t blk = (size_t)(i >> 5);
        const ggml_fp16_t * GGML_RESTRICT ts0 = exp_bscales + (blk + 0) * (size_t)n_ff;
        const ggml_fp16_t * GGML_RESTRICT ts1 = exp_bscales + (blk + 1) * (size_t)n_ff;
        const size_t byte_off = (size_t)(i >> 1);
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps();
        __m512 acc3 = _mm512_setzero_ps();
        for (int k = 0; k < nnz; ++k) {
            if (k + 4 < nnz) {
                _mm_prefetch((const char *)(exp_pbase + (size_t)act_idx[k + 4] * (size_t)col_bytes + byte_off), _MM_HINT_T0);
            }
            const int32_t j = act_idx[k];
            const float av = act_val[k];
            const __m512 cv0 = _mm512_set1_ps(av * fp16_to_f32_fast(ts0[j]));
            const __m512 cv1 = _mm512_set1_ps(av * fp16_to_f32_fast(ts1[j]));
            const uint8_t * pp = exp_pbase + (size_t)j * (size_t)col_bytes + byte_off;
            const __m256i pk = _mm256_loadu_si256((const __m256i *)pp);
            const __m256i lo = _mm256_sub_epi8(_mm256_and_si256(pk, mask0f), bias8);
            const __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0f), bias8);
            __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(lo)));
            __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(lo, 1)));
            __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(hi)));
            __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(hi, 1)));
            acc0 = _mm512_fmadd_ps(cv0, w0, acc0);
            acc1 = _mm512_fmadd_ps(cv0, w1, acc1);
            acc2 = _mm512_fmadd_ps(cv1, w2, acc2);
            acc3 = _mm512_fmadd_ps(cv1, w3, acc3);
        }
        _mm512_storeu_ps(out + i +  0, acc0);
        _mm512_storeu_ps(out + i + 16, acc1);
        _mm512_storeu_ps(out + i + 32, acc2);
        _mm512_storeu_ps(out + i + 48, acc3);
    }
    for (; i < c1; ++i) {
        const size_t blk = (size_t)(i >> 5);
        const ggml_fp16_t * GGML_RESTRICT ts = exp_bscales + blk * (size_t)n_ff;
        const int64_t tl = i >> 6;
        const int64_t r  = i & 63;
        const size_t boff = (size_t)(tl * 32 + (r & 31));
        const int shift = (r >= 32) ? 4 : 0;
        float acc = 0.0f;
        for (int k = 0; k < nnz; ++k) {
            const int32_t j = act_idx[k];
            int q = ((exp_pbase[(size_t)j * (size_t)col_bytes + boff] >> shift) & 0x0F) - 8;
            acc += (act_val[k] * fp16_to_f32_fast(ts[j])) * (float)q;
        }
        out[i] = acc;
    }
#elif defined(__AVX2__)
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i bias8  = _mm256_set1_epi8(8);
    int64_t i = c0;
    for (; i + 64 <= c1; i += 64) {
        const size_t blk = (size_t)(i >> 5);
        const ggml_fp16_t * GGML_RESTRICT ts0 = exp_bscales + (blk + 0) * (size_t)n_ff;
        const ggml_fp16_t * GGML_RESTRICT ts1 = exp_bscales + (blk + 1) * (size_t)n_ff;
        const size_t byte_off = (size_t)(i >> 1);
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps(), a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
        for (int k = 0; k < nnz; ++k) {
            const int32_t j = act_idx[k];
            const float av = act_val[k];
            const __m256 cv0 = _mm256_set1_ps(av * fp16_to_f32_fast(ts0[j]));
            const __m256 cv1 = _mm256_set1_ps(av * fp16_to_f32_fast(ts1[j]));
            const __m256i pk = _mm256_loadu_si256((const __m256i *)(exp_pbase + (size_t)j * (size_t)col_bytes + byte_off));
            const __m256i lo = _mm256_sub_epi8(_mm256_and_si256(pk, mask0f), bias8);
            const __m256i hi = _mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0f), bias8);
            __m128i lo0 = _mm256_castsi256_si128(lo), lo1 = _mm256_extracti128_si256(lo, 1);
            __m128i hi0 = _mm256_castsi256_si128(hi), hi1 = _mm256_extracti128_si256(hi, 1);
            a0 = _mm256_fmadd_ps(cv0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), a0);
            a1 = _mm256_fmadd_ps(cv0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))), a1);
            a2 = _mm256_fmadd_ps(cv0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), a2);
            a3 = _mm256_fmadd_ps(cv0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))), a3);
            a4 = _mm256_fmadd_ps(cv1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), a4);
            a5 = _mm256_fmadd_ps(cv1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))), a5);
            a6 = _mm256_fmadd_ps(cv1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), a6);
            a7 = _mm256_fmadd_ps(cv1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))), a7);
        }
        _mm256_storeu_ps(out + i +  0, a0); _mm256_storeu_ps(out + i +  8, a1);
        _mm256_storeu_ps(out + i + 16, a2); _mm256_storeu_ps(out + i + 24, a3);
        _mm256_storeu_ps(out + i + 32, a4); _mm256_storeu_ps(out + i + 40, a5);
        _mm256_storeu_ps(out + i + 48, a6); _mm256_storeu_ps(out + i + 56, a7);
    }
    for (; i < c1; ++i) {
        const size_t blk = (size_t)(i >> 5);
        const ggml_fp16_t * GGML_RESTRICT ts = exp_bscales + blk * (size_t)n_ff;
        const int64_t tl = i >> 6, r = i & 63;
        const size_t boff = (size_t)(tl * 32 + (r & 31));
        const int shift = (r >= 32) ? 4 : 0;
        float acc = 0.0f;
        for (int k = 0; k < nnz; ++k) {
            const int32_t j = act_idx[k];
            int q = ((exp_pbase[(size_t)j * (size_t)col_bytes + boff] >> shift) & 0x0F) - 8;
            acc += (act_val[k] * fp16_to_f32_fast(ts[j])) * (float)q;
        }
        out[i] = acc;
    }
#else
    for (int64_t i = c0; i < c1; ++i) {
        const size_t blk = (size_t)(i >> 5);
        const ggml_fp16_t * GGML_RESTRICT ts = exp_bscales + blk * (size_t)n_ff;
        const int64_t tl = i >> 6, r = i & 63;
        const size_t boff = (size_t)(tl * 32 + (r & 31));
        const int shift = (r >= 32) ? 4 : 0;
        float acc = 0.0f;
        for (int k = 0; k < nnz; ++k) {
            const int32_t j = act_idx[k];
            int q = ((exp_pbase[(size_t)j * (size_t)col_bytes + boff] >> shift) & 0x0F) - 8;
            acc += (act_val[k] * fp16_to_f32_fast(ts[j])) * (float)q;
        }
        out[i] = acc;
    }
#endif
}

static inline void sparse_axpy_slice_q8_64(
        float * GGML_RESTRICT out,
        int64_t c0,
        int64_t c1,
        const int8_t * GGML_RESTRICT exp_qbase,
        const float  * GGML_RESTRICT exp_tscales,
        int64_t n_ff,
        int64_t col_str,
        const int32_t * GGML_RESTRICT act_idx,
        const float   * GGML_RESTRICT act_val,
        int nnz) {
    if (nnz == 0) {
        std::memset(out + c0, 0, (size_t)(c1 - c0) * sizeof(float));
        return;
    }
#if defined(__AVX512F__)
    int64_t i = c0;
    for (; i + 64 <= c1; i += 64) {
        const float * GGML_RESTRICT ts = exp_tscales + (size_t)(i >> 6) * (size_t)n_ff;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        for (int k = 0; k < nnz; ++k) {
            if (k + 4 < nnz) {
                _mm_prefetch((const char *)(exp_qbase + (size_t)act_idx[k + 4] * (size_t)col_str + i), _MM_HINT_T0);
            }
            const int32_t j = act_idx[k];
            const __m512 cv = _mm512_set1_ps(act_val[k] * ts[j]);
            const int8_t * qp = exp_qbase + (size_t)j * (size_t)col_str + i;
            acc0 = _mm512_fmadd_ps(cv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qp +  0)))), acc0);
            acc1 = _mm512_fmadd_ps(cv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qp + 16)))), acc1);
            acc2 = _mm512_fmadd_ps(cv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qp + 32)))), acc2);
            acc3 = _mm512_fmadd_ps(cv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qp + 48)))), acc3);
        }
        _mm512_storeu_ps(out + i +  0, acc0); _mm512_storeu_ps(out + i + 16, acc1);
        _mm512_storeu_ps(out + i + 32, acc2); _mm512_storeu_ps(out + i + 48, acc3);
    }
    for (; i < c1; ++i) {
        const float * GGML_RESTRICT ts = exp_tscales + (size_t)(i >> 6) * (size_t)n_ff;
        float acc = 0.0f;
        for (int k = 0; k < nnz; ++k) {
            const int32_t j = act_idx[k];
            acc += (act_val[k] * ts[j]) * (float)exp_qbase[(size_t)j * (size_t)col_str + i];
        }
        out[i] = acc;
    }
#elif defined(__AVX2__)
    int64_t i = c0;
    for (; i + 32 <= c1; i += 32) {
        const float * GGML_RESTRICT ts = exp_tscales + (size_t)(i >> 6) * (size_t)n_ff;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int k = 0; k < nnz; ++k) {
            const int32_t j = act_idx[k];
            const __m256 cv = _mm256_set1_ps(act_val[k] * ts[j]);
            const int8_t * qp = exp_qbase + (size_t)j * (size_t)col_str + i;
            a0 = _mm256_fmadd_ps(cv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qp +  0)))), a0);
            a1 = _mm256_fmadd_ps(cv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qp +  8)))), a1);
            a2 = _mm256_fmadd_ps(cv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qp + 16)))), a2);
            a3 = _mm256_fmadd_ps(cv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qp + 24)))), a3);
        }
        _mm256_storeu_ps(out + i +  0, a0); _mm256_storeu_ps(out + i +  8, a1);
        _mm256_storeu_ps(out + i + 16, a2); _mm256_storeu_ps(out + i + 24, a3);
    }
    for (; i < c1; ++i) {
        const float * GGML_RESTRICT ts = exp_tscales + (size_t)(i >> 6) * (size_t)n_ff;
        float acc = 0.0f;
        for (int k = 0; k < nnz; ++k) {
            const int32_t j = act_idx[k];
            acc += (act_val[k] * ts[j]) * (float)exp_qbase[(size_t)j * (size_t)col_str + i];
        }
        out[i] = acc;
    }
#else
    for (int64_t i = c0; i < c1; ++i) {
        const float * GGML_RESTRICT ts = exp_tscales + (size_t)(i >> 6) * (size_t)n_ff;
        float acc = 0.0f;
        for (int k = 0; k < nnz; ++k) {
            const int32_t j = act_idx[k];
            acc += (act_val[k] * ts[j]) * (float)exp_qbase[(size_t)j * (size_t)col_str + i];
        }
        out[i] = acc;
    }
#endif
}

static inline void sparse_axpy_slice_fp16(
        float * GGML_RESTRICT out,
        int64_t c0,
        int64_t c1,
        const ggml_fp16_t * GGML_RESTRICT exp_hbase,
        int64_t col_str,
        const int32_t * GGML_RESTRICT act_idx,
        const float   * GGML_RESTRICT act_val,
        int nnz) {
    if (nnz == 0) {
        std::memset(out + c0, 0, (size_t)(c1 - c0) * sizeof(float));
        return;
    }
#if defined(__AVX512F__)
    int64_t i = c0;
    for (; i + 64 <= c1; i += 64) {
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        for (int k = 0; k < nnz; ++k) {
            if (k + 4 < nnz) {
                const char * pf = (const char *)(exp_hbase + (size_t)act_idx[k + 4] * (size_t)col_str + i);
                _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
            }
            const __m512 cv = _mm512_set1_ps(act_val[k]);
            const ggml_fp16_t * hp = exp_hbase + (size_t)act_idx[k] * (size_t)col_str + i;
            acc0 = _mm512_fmadd_ps(cv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(hp +  0))), acc0);
            acc1 = _mm512_fmadd_ps(cv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(hp + 16))), acc1);
            acc2 = _mm512_fmadd_ps(cv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(hp + 32))), acc2);
            acc3 = _mm512_fmadd_ps(cv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(hp + 48))), acc3);
        }
        _mm512_storeu_ps(out + i +  0, acc0); _mm512_storeu_ps(out + i + 16, acc1);
        _mm512_storeu_ps(out + i + 32, acc2); _mm512_storeu_ps(out + i + 48, acc3);
    }
    for (; i < c1; ++i) {
        float acc = 0.0f;
        for (int k = 0; k < nnz; ++k) acc += act_val[k] * fp16_to_f32_fast(exp_hbase[(size_t)act_idx[k] * (size_t)col_str + i]);
        out[i] = acc;
    }
#elif defined(__AVX2__) && defined(__F16C__)
    int64_t i = c0;
    for (; i + 32 <= c1; i += 32) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (int k = 0; k < nnz; ++k) {
            const __m256 cv = _mm256_set1_ps(act_val[k]);
            const ggml_fp16_t * hp = exp_hbase + (size_t)act_idx[k] * (size_t)col_str + i;
            a0 = _mm256_fmadd_ps(cv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(hp +  0))), a0);
            a1 = _mm256_fmadd_ps(cv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(hp +  8))), a1);
            a2 = _mm256_fmadd_ps(cv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(hp + 16))), a2);
            a3 = _mm256_fmadd_ps(cv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(hp + 24))), a3);
        }
        _mm256_storeu_ps(out + i +  0, a0); _mm256_storeu_ps(out + i +  8, a1);
        _mm256_storeu_ps(out + i + 16, a2); _mm256_storeu_ps(out + i + 24, a3);
    }
    for (; i < c1; ++i) {
        float acc = 0.0f;
        for (int k = 0; k < nnz; ++k) acc += act_val[k] * fp16_to_f32_fast(exp_hbase[(size_t)act_idx[k] * (size_t)col_str + i]);
        out[i] = acc;
    }
#else
    for (int64_t i = c0; i < c1; ++i) {
        float acc = 0.0f;
        for (int k = 0; k < nnz; ++k) acc += act_val[k] * fp16_to_f32_fast(exp_hbase[(size_t)act_idx[k] * (size_t)col_str + i]);
        out[i] = acc;
    }
#endif
}

static inline void dispatch_slice(
        const TransposedDown * td,
        int64_t e,
        float * out,
        int64_t c0,
        int64_t c1,
        const int32_t * act_idx,
        const float   * act_val,
        int nnz) {
    if (td->fmt == Fmt::Q4_32) {
        const uint8_t * exp_p = td->data.get() + (size_t)e * (size_t)td->n_ff * (size_t)(td->col_str >> 1);
        const ggml_fp16_t * exp_s = td->blk32_scales_f16.data() + (size_t)e * (size_t)td->n_blk32 * (size_t)td->n_ff;
        sparse_axpy_slice_q4_32(out, c0, c1, exp_p, exp_s, td->n_ff, td->col_str, act_idx, act_val, nnz);
    } else if (td->fmt == Fmt::FP16) {
        const ggml_fp16_t * exp_h = reinterpret_cast<const ggml_fp16_t *>(td->data.get()) + (size_t)e * (size_t)td->n_ff * (size_t)td->col_str;
        sparse_axpy_slice_fp16(out, c0, c1, exp_h, td->col_str, act_idx, act_val, nnz);
    } else {
        const int8_t * exp_q = reinterpret_cast<const int8_t *>(td->data.get()) + (size_t)e * (size_t)td->n_ff * (size_t)td->col_str;
        const float  * exp_s = td->tile_scales_f32.data() + (size_t)e * (size_t)td->n_tiles * (size_t)td->n_ff;
        sparse_axpy_slice_q8_64(out, c0, c1, exp_q, exp_s, td->n_ff, td->col_str, act_idx, act_val, nnz);
    }
}

inline void sparse_down_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * cur = dst->src[0];
    const ggml_tensor * ids = dst->src[1];
    const TransposedDown * td = static_cast<const TransposedDown *>(userdata);
    if (!td) return;

    const int64_t n_ff       = td->n_ff;
    const int64_t n_embd     = td->n_embd;
    const int64_t n_exp_used = ids->ne[0];
    const int64_t n_tokens   = ids->ne[1];
    const int64_t n_pairs    = n_exp_used * n_tokens;
    const float   tau        = get_config().tau;

    thread_local std::vector<int32_t> act_idx;
    thread_local std::vector<float>   act_val;
    if ((int64_t)act_idx.capacity() < n_ff) {
        act_idx.reserve((size_t)n_ff);
        act_val.reserve((size_t)n_ff);
    }

    if (n_pairs >= nth) {
        uint64_t loc_tot = 0, loc_act = 0;
        for (int64_t p = ith; p < n_pairs; p += nth) {
            const int64_t slot = p % n_exp_used;
            const int64_t tok  = p / n_exp_used;
            const int32_t e = *(const int32_t *)((const char *)ids->data + tok * ids->nb[1] + slot * ids->nb[0]);
            float * out = (float *)((char *)dst->data + tok * dst->nb[2] + slot * dst->nb[1]);
            if (e < 0 || e >= td->n_exp) {
                std::memset(out, 0, (size_t)n_embd * sizeof(float));
                continue;
            }
            const float * a = (const float *)((const char *)cur->data + tok * cur->nb[2] + slot * cur->nb[1]);
            act_idx.clear(); act_val.clear();
            for (int64_t j = 0; j < n_ff; ++j) {
                if (a[j] > tau) { act_idx.push_back((int32_t)j); act_val.push_back(a[j]); }
            }
            loc_tot += (uint64_t)n_ff;
            loc_act += (uint64_t)act_idx.size();
            dispatch_slice(td, e, out, 0, n_embd, act_idx.data(), act_val.data(), (int)act_idx.size());
        }
        get_registry().moe_total_cols.fetch_add(loc_tot, std::memory_order_relaxed);
        get_registry().moe_active_cols.fetch_add(loc_act, std::memory_order_relaxed);
    } else {
        // Always tile on 64-element boundaries so Q4_32/Q8_64 SIMD loops keep exact block/scale alignment for any nth
        const int64_t tile = 64;
        const int64_t n_blocks = (n_embd + tile - 1) / tile;
        const int64_t b0 = (ith * n_blocks) / nth;
        const int64_t b1 = ((ith + 1) * n_blocks) / nth;
        const int64_t c0 = std::min(b0 * tile, n_embd);
        const int64_t c1 = std::min(b1 * tile, n_embd);
        if (c0 >= c1) return;

        uint64_t loc_tot = 0, loc_act = 0;
        for (int64_t p = 0; p < n_pairs; ++p) {
            const int64_t slot = p % n_exp_used;
            const int64_t tok  = p / n_exp_used;
            const int32_t e = *(const int32_t *)((const char *)ids->data + tok * ids->nb[1] + slot * ids->nb[0]);
            float * out = (float *)((char *)dst->data + tok * dst->nb[2] + slot * dst->nb[1]);
            if (e < 0 || e >= td->n_exp) {
                std::memset(out + c0, 0, (size_t)(c1 - c0) * sizeof(float));
                continue;
            }
            const float * a = (const float *)((const char *)cur->data + tok * cur->nb[2] + slot * cur->nb[1]);
            act_idx.clear(); act_val.clear();
            for (int64_t j = 0; j < n_ff; ++j) {
                if (a[j] > tau) { act_idx.push_back((int32_t)j); act_val.push_back(a[j]); }
            }
            if (ith == 0) { loc_tot += (uint64_t)n_ff; loc_act += (uint64_t)act_idx.size(); }
            dispatch_slice(td, e, out, c0, c1, act_idx.data(), act_val.data(), (int)act_idx.size());
        }
        if (ith == 0) {
            get_registry().moe_total_cols.fetch_add(loc_tot, std::memory_order_relaxed);
            get_registry().moe_active_cols.fetch_add(loc_act, std::memory_order_relaxed);
        }
    }
}

inline void sparse_dense_down_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * cur = dst->src[0];
    const TransposedDown * td = static_cast<const TransposedDown *>(userdata);
    if (!td) return;

    const int64_t n_ff     = td->n_ff;
    const int64_t n_embd   = td->n_embd;
    const int64_t n_tokens = cur->ne[1];
    const float   tau      = get_config().tau;

    thread_local std::vector<int32_t> act_idx;
    thread_local std::vector<float>   act_val;
    if ((int64_t)act_idx.capacity() < n_ff) {
        act_idx.reserve((size_t)n_ff);
        act_val.reserve((size_t)n_ff);
    }

    if (n_tokens >= nth) {
        uint64_t loc_tot = 0, loc_act = 0;
        for (int64_t tok = ith; tok < n_tokens; tok += nth) {
            const float * a = (const float *)((const char *)cur->data + tok * cur->nb[1]);
            float * out = (float *)((char *)dst->data + tok * dst->nb[1]);
            act_idx.clear(); act_val.clear();
            for (int64_t j = 0; j < n_ff; ++j) {
                if (a[j] > tau) { act_idx.push_back((int32_t)j); act_val.push_back(a[j]); }
            }
            loc_tot += (uint64_t)n_ff;
            loc_act += (uint64_t)act_idx.size();
            dispatch_slice(td, 0, out, 0, n_embd, act_idx.data(), act_val.data(), (int)act_idx.size());
        }
        get_registry().dense_total_cols.fetch_add(loc_tot, std::memory_order_relaxed);
        get_registry().dense_active_cols.fetch_add(loc_act, std::memory_order_relaxed);
    } else {
        // Always tile on 64-element boundaries so Q4_32/Q8_64 SIMD loops keep exact block/scale alignment for any nth
        const int64_t tile = 64;
        const int64_t n_blocks = (n_embd + tile - 1) / tile;
        const int64_t b0 = (ith * n_blocks) / nth;
        const int64_t b1 = ((ith + 1) * n_blocks) / nth;
        const int64_t c0 = std::min(b0 * tile, n_embd);
        const int64_t c1 = std::min(b1 * tile, n_embd);
        if (c0 >= c1) return;

        uint64_t loc_tot = 0, loc_act = 0;
        for (int64_t tok = 0; tok < n_tokens; ++tok) {
            const float * a = (const float *)((const char *)cur->data + tok * cur->nb[1]);
            float * out = (float *)((char *)dst->data + tok * dst->nb[1]);
            act_idx.clear(); act_val.clear();
            for (int64_t j = 0; j < n_ff; ++j) {
                if (a[j] > tau) { act_idx.push_back((int32_t)j); act_val.push_back(a[j]); }
            }
            if (ith == 0) { loc_tot += (uint64_t)n_ff; loc_act += (uint64_t)act_idx.size(); }
            dispatch_slice(td, 0, out, c0, c1, act_idx.data(), act_val.data(), (int)act_idx.size());
        }
        if (ith == 0) {
            get_registry().dense_total_cols.fetch_add(loc_tot, std::memory_order_relaxed);
            get_registry().dense_active_cols.fetch_add(loc_act, std::memory_order_relaxed);
        }
    }
}

} // namespace modchip_sparse_down
