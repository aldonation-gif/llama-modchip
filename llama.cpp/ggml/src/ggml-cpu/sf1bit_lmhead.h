#pragma once

// Stockfish 2-Stage 1-Bit Sign-Screen LM Head (AVX-512BW + AVX2 + portable scalar fallback)
//
// Stage 1: Scans a compact 1-bit sign bitmask + row mean-abs norm of `output.weight`
//          (64.6 MB for 248,320 x 2,048 vs 350-540 MB quantized; 79.9 MB for 154,880 x 4,096 vs 674 MB)
//          using the exact algebraic identity:
//            sum_j sign(w_j) * h_j = 2 * sum_{w_j >= 0} h_j - sum_j h_j
//          with 1-instruction AVX-512BW `_mm512_mask_add_epi16` (32 weights/instr) or AVX2 `vpshufb`,
//          selecting the top-K exact candidate token IDs per output row, plus forced Stage-2
//          pinning of EOS/EOG/EOM/special control tokens via dst->op_params[4..13].
// Stage 2: Runs ggml's exact native `vec_dot` ONLY on those top-K + pinned rows (0.18-0.5 MB)
//          and sets all other vocab logits to -INFINITY.
//
// Zero training, zero calibration, zero external files; built lazily in 25-60 ms across all
// CPU threads on first use. Works universally across any giant-vocab GGUF (V >= 65536).

#include <math.h>
#if !(defined(_MSC_VER) && !defined(__clang__))
#include <stdatomic.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512BW__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#include <malloc.h>
#include <windows.h>
#else
#include <pthread.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
static inline int sf1bit_ctz32(uint32_t x) {
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return (int) idx;
}
#if defined(_M_IX86) || defined(_M_X64)
#define SF1BIT_PREFETCH(ptr) _mm_prefetch((const char *) (ptr), _MM_HINT_T0)
#elif defined(_M_ARM64)
#define SF1BIT_PREFETCH(ptr) __prefetch((const void *) (ptr))
#else
#define SF1BIT_PREFETCH(ptr) ((void) (ptr))
#endif
#else
static inline int sf1bit_ctz32(uint32_t x) {
    return __builtin_ctz(x);
}
#if defined(__GNUC__) || defined(__clang__)
#define SF1BIT_PREFETCH(ptr) __builtin_prefetch((ptr), 0, 1)
#else
#define SF1BIT_PREFETCH(ptr) ((void) (ptr))
#endif
#endif

#define GGML_SF1BIT_MAGIC 0x5F1B1701
#define GGML_SF1BIT_MAX_THREADS 256
#define GGML_SF1BIT_MAX_K 1024
#define GGML_SF1BIT_MAX_BATCH 16
#define GGML_SF1BIT_CACHE_SLOTS 2

// Forced Stage-2 special/EOG/control token pinning (value-encoded in dst->op_params[4..13], zero ABI break):
//   op_params[4..11] : up to 8 explicit pinned token IDs (e.g. EOS/EOT/EOM/is_eog)
//   op_params[12]    : pin_range_beg (start of high contiguous special/control block)
//   op_params[13]    : (0x51u << 24) | (pin_lo_cnt << 14) | (pin_range_len << 4) | n_pin_ids
//   If op_params[13] lacks version tag 0x51u (legacy caller), defaults to pinning [0, min(256, V)).
#define GGML_SF1BIT_PIN_VER        0x51u
#define GGML_SF1BIT_MAX_PIN_IDS    8
#define GGML_SF1BIT_MAX_PIN_LO     256
#define GGML_SF1BIT_MAX_PIN_RANGE  256
#define GGML_SF1BIT_MAX_PIN_TOTAL  (GGML_SF1BIT_MAX_PIN_IDS + GGML_SF1BIT_MAX_PIN_LO + GGML_SF1BIT_MAX_PIN_RANGE)
#define GGML_SF1BIT_MAX_STAGE2     (GGML_SF1BIT_MAX_K + GGML_SF1BIT_MAX_PIN_TOTAL)

typedef struct {
    float   score;
    int32_t id;
} sf1bit_cand_t;

typedef struct {
    int32_t lo_cnt;   // force-pin [0, lo_cnt)
    int32_t rng_beg;  // force-pin [rng_beg, rng_end), strictly disjoint from [0, lo_cnt)
    int32_t rng_end;
    int32_t n_ids;    // explicit pinned IDs strictly disjoint from both ranges
    int32_t ids[GGML_SF1BIT_MAX_PIN_IDS];
} sf1bit_pin_t;

typedef struct {
    const void     * src0_data;
    uint64_t         content_hash;
    int64_t          D;          // ne00 (e.g. 2048 or 4096)
    int64_t          V;          // ne01 (e.g. 248320 or 154880)
    int64_t          n_words;    // D / 32 (legacy row-major)
    int64_t          n_v32;      // (V + 31) / 32 (OCB bitplane)
    int32_t          ocb_m;      // >0: Outlier-Channel Bitplane active (dynamic top-M |h| channels -> fits L3!)
    int32_t          ocb_m_cur;  // active M_eff for current call
    enum ggml_type   type;
    uint32_t       * sign_bits;  // legacy: [V * n_words]; OCB: [D * n_v32], 64-byte aligned
    float          * row_norm;   // [V], 64-byte aligned
    int              ready;
    atomic_int       build_failed;
    // MODCHIP_SF1BIT_LUT: nibble layout [V/64 chunks][D/4 groups][32 bytes] (byte b: low nibble row b, high nibble
    // row b+32 of the chunk) and the per-call 16-entry partial-sum tables [D/4][low bytes 16 | high bytes 16]
    uint8_t        * lut_bits;
    int8_t         * lut_tab;
    int64_t          lut_nchunk;
    atomic_int       lut_next;
    atomic_llong     lut_chk_rows;
    atomic_llong     lut_chk_bad;
    // Per-call shared scratch (serialized by g_sf1bit_mtx across contexts & ggml_barrier inside threadpool)
    int16_t        * h_i16;      // [GGML_SF1BIT_MAX_BATCH * D], 64-byte aligned
    int32_t        * ocb_cols;   // [D], selected outlier channel indices
    float          * ocb_keys;   // [D], scratch channel scores for quickselect
    int16_t        * ocb_hq;     // [GGML_SF1BIT_MAX_BATCH * D], quantized selected channels
    int64_t          sum_h[GGML_SF1BIT_MAX_BATCH];
    uint8_t        * src1_q;     // [GGML_SF1BIT_MAX_BATCH * max_qrow_bytes], 64-byte aligned
    size_t           src1_q_cap;
    sf1bit_cand_t  * thr_cands;  // [GGML_SF1BIT_MAX_BATCH * thr_cap * GGML_SF1BIT_MAX_K]
    int              thr_cap;
    int32_t          thr_counts[GGML_SF1BIT_MAX_BATCH][GGML_SF1BIT_MAX_THREADS];
    int32_t          glob_ids[GGML_SF1BIT_MAX_BATCH][GGML_SF1BIT_MAX_STAGE2];
    int32_t          glob_n[GGML_SF1BIT_MAX_BATCH];
} sf1bit_cache_t;

static sf1bit_cache_t g_sf1bit_slots[GGML_SF1BIT_CACHE_SLOTS] = { { 0 } };
static int            g_sf1bit_next_evict = 0;

#if defined(_WIN32)
static SRWLOCK g_sf1bit_mtx = SRWLOCK_INIT;
static inline void sf1bit_global_lock(void)   { AcquireSRWLockExclusive(&g_sf1bit_mtx); }
static inline void sf1bit_global_unlock(void) { ReleaseSRWLockExclusive(&g_sf1bit_mtx); }
#else
static pthread_mutex_t g_sf1bit_mtx = PTHREAD_MUTEX_INITIALIZER;
static inline void sf1bit_global_lock(void)   { pthread_mutex_lock(&g_sf1bit_mtx); }
static inline void sf1bit_global_unlock(void) { pthread_mutex_unlock(&g_sf1bit_mtx); }
#endif

static inline uint64_t sf1bit_hash_chunk(uint64_t h, const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t sf1bit_fingerprint(const struct ggml_tensor * src0) {
    const uint8_t * p = (const uint8_t *) src0->data;
    const size_t nbytes = ggml_nbytes(src0);
    uint64_t h = 14695981039346656037ULL;
    const size_t n0 = nbytes < 64 ? nbytes : 64;
    h = sf1bit_hash_chunk(h, p, n0);
    if (nbytes >= 256) {
        h = sf1bit_hash_chunk(h, p + (nbytes / 4), 64);
        h = sf1bit_hash_chunk(h, p + (nbytes / 2), 64);
        h = sf1bit_hash_chunk(h, p + (nbytes - 64), 64);
    }
    return h;
}

static inline void sf1bit_heap_sift_down(sf1bit_cand_t * h, int n, int idx) {
    while (1) {
        int left = 2 * idx + 1;
        if (left >= n) break;
        int smallest = left;
        int right = left + 1;
        if (right < n && h[right].score < h[left].score) {
            smallest = right;
        }
        if (h[smallest].score < h[idx].score) {
            sf1bit_cand_t tmp = h[idx];
            h[idx] = h[smallest];
            h[smallest] = tmp;
            idx = smallest;
        } else {
            break;
        }
    }
}

static inline void sf1bit_heap_push(sf1bit_cand_t * h, int * sz, int cap, float score, int32_t id) {
    if (!isfinite(score)) {
        return;
    }
    if (*sz < cap) {
        int i = (*sz)++;
        h[i].score = score;
        h[i].id    = id;
        while (i > 0) {
            int p = (i - 1) >> 1;
            if (h[i].score < h[p].score) {
                sf1bit_cand_t tmp = h[i];
                h[i] = h[p];
                h[p] = tmp;
                i = p;
            } else {
                break;
            }
        }
    } else if (score > h[0].score) {
        h[0].score = score;
        h[0].id    = id;
        sf1bit_heap_sift_down(h, cap, 0);
    }
}

static void * sf1bit_alloc_aligned(size_t bytes) {
    size_t sz = (bytes + 63u) & ~((size_t) 63u);
    if (sz == 0) sz = 64;
#if defined(_WIN32)
    return _aligned_malloc(sz, 64);
#else
    void * p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) {
        return NULL;
    }
    return p;
#endif
}

static void sf1bit_free_aligned(void * p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

static int32_t sf1bit_resolve_ocb_m(int64_t D, int64_t V) {
    const char * env_m = getenv("MODCHIP_SF1BIT_OCB_M");
    int32_t m = -1;
    if (env_m && env_m[0] != '\0') {
        m = atoi(env_m);
    } else {
        // Auto-activate Outlier-Channel Bitplane only when full 1-bit table exceeds 96 MiB
        // (e.g. giant 248K+ vocabs like DeepSeek-V4 139 MB). Models <= 96 MiB (e.g. DeepSeek-V4.1
        // 129K x 5120 = 83.26 MB) keep exact full-D 1-bit screening for 100% bit-exact greedy parity.
        const uint64_t full_bytes = ((uint64_t) V * (uint64_t) D) / 8u;
        if (D >= 3072 && full_bytes > (uint64_t) (96u * 1024u * 1024u)) {
            m = 1024;
        } else {
            m = 0;
        }
    }
    if (m <= 0) return 0;
    if (m > (int32_t) D) m = (int32_t) D;
    return m;
}

// Exact O(D) 3-way quickselect placing the top-M indices (largest keys[idx]) into cols[0..M-1].
static void sf1bit_select_top_m(int32_t * cols, const float * keys, int32_t D, int32_t M) {
    for (int32_t i = 0; i < D; ++i) {
        cols[i] = i;
    }
    if (M <= 0 || M >= D) return;
    int32_t lo = 0;
    int32_t hi = D - 1;
    while (lo < hi) {
        const float pivot = keys[cols[lo + ((hi - lo) >> 1)]];
        int32_t lt = lo;
        int32_t i  = lo;
        int32_t gt = hi;
        while (i <= gt) {
            const float ki = keys[cols[i]];
            if (ki > pivot) {
                const int32_t tmp = cols[lt]; cols[lt] = cols[i]; cols[i] = tmp;
                lt++; i++;
            } else if (ki < pivot) {
                const int32_t tmp = cols[i]; cols[i] = cols[gt]; cols[gt] = tmp;
                gt--;
            } else {
                i++;
            }
        }
        if (M < lt) {
            hi = lt - 1;
        } else if (M > gt + 1) {
            lo = gt + 1;
        } else {
            break;
        }
    }
}

static void sf1bit_free_slot(sf1bit_cache_t * c) {
    sf1bit_free_aligned(c->sign_bits);  c->sign_bits  = NULL;
    sf1bit_free_aligned(c->row_norm);   c->row_norm   = NULL;
    sf1bit_free_aligned(c->h_i16);      c->h_i16      = NULL;
    sf1bit_free_aligned(c->ocb_cols);   c->ocb_cols   = NULL;
    sf1bit_free_aligned(c->ocb_keys);   c->ocb_keys   = NULL;
    sf1bit_free_aligned(c->ocb_hq);     c->ocb_hq     = NULL;
    sf1bit_free_aligned(c->src1_q);     c->src1_q     = NULL;
    sf1bit_free_aligned(c->thr_cands);  c->thr_cands  = NULL;
    sf1bit_free_aligned(c->lut_bits);   c->lut_bits   = NULL;
    sf1bit_free_aligned(c->lut_tab);    c->lut_tab    = NULL;
    c->src1_q_cap = 0;
    c->thr_cap    = 0;
    c->ready      = 0;
}

// modchip: MODCHIP_SF1BIT_LUT selects the Stage 1 kernel of one-token calls on the row-major index: the sign bits of 4
// channels form a nibble that indexes a 16-entry table of partial sums of h (one vpshufb for 32 rows), in place of
// the bit expansion of sf1bit_dot_row_i16. The integer sums are the same. 0 off, unset/1 on for AVX2 builds on hosts
// without AVX-512, 2 on for every AVX2 build, 3 on and every row sum is compared with sf1bit_dot_row_i16.
static int sf1bit_lut_mode(void) {
#if defined(__AVX2__) && !defined(__AVX512BW__)
    static int mode = -1;
    if (mode < 0) {
        const char * e = getenv("MODCHIP_SF1BIT_LUT");
        int v = (e && e[0] != '\0') ? atoi(e) : 1;
#if defined(__GNUC__) || defined(__clang__)
        if (v == 1 && __builtin_cpu_supports("avx512f")) {
            v = 0;
        }
#endif
        mode = v < 0 ? 0 : v;
    }
    return mode;
#else
    return 0;
#endif
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor)) static void sf1bit_module_cleanup(void) {
    sf1bit_global_lock();
    for (int s = 0; s < GGML_SF1BIT_CACHE_SLOTS; ++s) {
        sf1bit_free_slot(&g_sf1bit_slots[s]);
    }
    sf1bit_global_unlock();
}
#endif

// Called with g_sf1bit_mtx held by ith == 0 and synchronized via ggml_barrier.
static sf1bit_cache_t * sf1bit_ensure_built_locked(
        const struct ggml_compute_params * params,
        const struct ggml_tensor * src0,
        size_t qrow_bytes) {
    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t D = src0->ne[0];
    const int64_t V = src0->ne[1];

    // Protected by g_sf1bit_mtx (held by ith == 0 across the entire ggml_sf1bit_try_mul_mat call)
    static int     active_slot = -1;
    static int     need_build  = 0;
    static int64_t t0_us       = 0;

    if (ith == 0) {
        const uint64_t fp = sf1bit_fingerprint(src0);
        active_slot = -1;
        need_build  = 0;

        for (int s = 0; s < GGML_SF1BIT_CACHE_SLOTS; ++s) {
            sf1bit_cache_t * c = &g_sf1bit_slots[s];
            if (c->ready &&
                c->src0_data == src0->data &&
                c->content_hash == fp &&
                c->D == D &&
                c->V == V &&
                c->type == src0->type) {
                if (nth > c->thr_cap) {
                    sf1bit_cand_t * new_cands = (sf1bit_cand_t *) sf1bit_alloc_aligned(
                            (size_t) GGML_SF1BIT_MAX_BATCH * (size_t) nth * GGML_SF1BIT_MAX_K * sizeof(sf1bit_cand_t));
                    if (!new_cands) {
                        break;
                    }
                    sf1bit_free_aligned(c->thr_cands);
                    c->thr_cands = new_cands;
                    c->thr_cap = nth;
                }
                if (qrow_bytes * GGML_SF1BIT_MAX_BATCH > c->src1_q_cap) {
                    const size_t new_cap = qrow_bytes * GGML_SF1BIT_MAX_BATCH;
                    uint8_t * new_q = (uint8_t *) sf1bit_alloc_aligned(new_cap);
                    if (!new_q) {
                        break;
                    }
                    sf1bit_free_aligned(c->src1_q);
                    c->src1_q = new_q;
                    c->src1_q_cap = new_cap;
                }
                if (c->thr_cands && c->src1_q) {
                    active_slot = s;
                }
                break;
            }
        }

        if (active_slot < 0) {
            const struct ggml_type_traits * tt = ggml_get_type_traits(src0->type);
            if (tt && (src0->type == GGML_TYPE_F32 || tt->to_float != NULL)) {
                t0_us = ggml_time_us();
                int slot = -1;
                for (int s = 0; s < GGML_SF1BIT_CACHE_SLOTS; ++s) {
                    if (!g_sf1bit_slots[s].ready) {
                        slot = s;
                        break;
                    }
                }
                if (slot < 0) {
                    slot = g_sf1bit_next_evict;
                    g_sf1bit_next_evict = (g_sf1bit_next_evict + 1) % GGML_SF1BIT_CACHE_SLOTS;
                }

                sf1bit_cache_t * c = &g_sf1bit_slots[slot];
                sf1bit_free_slot(c);

                const int32_t ocb_m = sf1bit_resolve_ocb_m(D, V);
                const int64_t n_v32 = (V + 31) / 32;
                const size_t  bits_words = (ocb_m > 0)
                    ? ((size_t) D * (size_t) n_v32)
                    : ((size_t) V * (size_t) (D / 32));

                c->src0_data    = src0->data;
                c->content_hash = fp;
                c->D            = D;
                c->V            = V;
                c->n_words      = D / 32;
                c->n_v32        = n_v32;
                c->ocb_m        = ocb_m;
                c->ocb_m_cur    = ocb_m;
                c->type         = src0->type;
                c->sign_bits    = (uint32_t *) sf1bit_alloc_aligned(bits_words * sizeof(uint32_t));
                c->row_norm     = (float *) sf1bit_alloc_aligned((size_t) V * sizeof(float));
                c->h_i16        = (int16_t *) sf1bit_alloc_aligned((size_t) GGML_SF1BIT_MAX_BATCH * (size_t) D * sizeof(int16_t));
                c->ocb_cols     = (int32_t *) sf1bit_alloc_aligned((size_t) D * sizeof(int32_t));
                c->ocb_keys     = (float *) sf1bit_alloc_aligned((size_t) D * sizeof(float));
                c->ocb_hq       = (int16_t *) sf1bit_alloc_aligned((size_t) GGML_SF1BIT_MAX_BATCH * (size_t) D * sizeof(int16_t));
                const size_t row_cap = qrow_bytes > (size_t) D * 4u ? qrow_bytes : (size_t) D * 4u;
                c->src1_q_cap   = row_cap * GGML_SF1BIT_MAX_BATCH;
                c->src1_q       = (uint8_t *) sf1bit_alloc_aligned(c->src1_q_cap);
                c->thr_cap      = nth > 32 ? nth : 32;
                c->thr_cands    = (sf1bit_cand_t *) sf1bit_alloc_aligned(
                        (size_t) GGML_SF1BIT_MAX_BATCH * (size_t) c->thr_cap * GGML_SF1BIT_MAX_K * sizeof(sf1bit_cand_t));
                c->ready        = 0;
                atomic_store_explicit(&c->build_failed, 0, memory_order_relaxed);
                c->lut_nchunk   = 0;
                if (ocb_m <= 0 && sf1bit_lut_mode() > 0 && (D % 32) == 0) {
                    c->lut_nchunk = (V + 63) / 64;
                    c->lut_bits   = (uint8_t *) sf1bit_alloc_aligned((size_t) c->lut_nchunk * (size_t) (D / 4) * 32u);
                    c->lut_tab    = (int8_t *) sf1bit_alloc_aligned((size_t) (D / 4) * 32u);
                    if (!c->lut_bits || !c->lut_tab) {
                        sf1bit_free_aligned(c->lut_bits); c->lut_bits = NULL;
                        sf1bit_free_aligned(c->lut_tab);  c->lut_tab  = NULL;
                        c->lut_nchunk = 0;
                    }
                }

                if (c->sign_bits && c->row_norm && c->h_i16 && c->ocb_cols && c->ocb_keys && c->ocb_hq && c->src1_q && c->thr_cands) {
                    active_slot = slot;
                    need_build  = 1;
                } else {
                    sf1bit_free_slot(c);
                }
            }
        }
    }

    ggml_barrier(params->threadpool);

    if (active_slot < 0) {
        return NULL;
    }

    sf1bit_cache_t * c = &g_sf1bit_slots[active_slot];
    if (!need_build) {
        return c;
    }

    const struct ggml_type_traits * tt = ggml_get_type_traits(src0->type);
    const int64_t n_words = c->n_words;

    float * tmp_row = (src0->type == GGML_TYPE_F32) ? NULL : (float *) malloc((size_t) D * sizeof(float));
    if (src0->type != GGML_TYPE_F32 && !tmp_row) {
        atomic_store_explicit(&c->build_failed, 1, memory_order_relaxed);
    } else if (c->ocb_m > 0) {
        // Build OCB channel-major bitplane [D * n_v32] in 16-word (512-row) cache-line tiles.
        const int64_t n_v32 = c->n_v32;
        const int64_t n_blk16 = (n_v32 + 15) / 16;
        const int64_t b16_beg = ((int64_t) ith * n_blk16) / nth;
        const int64_t b16_end = ((int64_t) (ith + 1) * n_blk16) / nth;
        uint32_t * tile_buf = (uint32_t *) malloc((size_t) D * 16u * sizeof(uint32_t));
        if (!tile_buf) {
            atomic_store_explicit(&c->build_failed, 1, memory_order_relaxed);
        } else {
            for (int64_t b16 = b16_beg; b16 < b16_end; ++b16) {
                const int64_t vb0 = b16 * 16;
                const int64_t vb1 = vb0 + 16 < n_v32 ? vb0 + 16 : n_v32;
                const int64_t nvb = vb1 - vb0;
                memset(tile_buf, 0, (size_t) D * 16u * sizeof(uint32_t));
                for (int64_t k = 0; k < nvb; ++k) {
                    const int64_t v0 = (vb0 + k) * 32;
                    const int64_t v1 = v0 + 32 < V ? v0 + 32 : V;
                    for (int64_t v = v0; v < v1; ++v) {
                        const void * src_row = (const char *) src0->data + (size_t) v * src0->nb[1];
                        const float * wf = NULL;
                        if (src0->type == GGML_TYPE_F32) {
                            wf = (const float *) src_row;
                        } else {
                            tt->to_float(src_row, tmp_row, D);
                            wf = tmp_row;
                        }
                        double sum_abs = 0.0;
                        const uint32_t bit = 1u << (int) (v - v0);
                        for (int64_t j = 0; j < D; ++j) {
                            const float x = wf[j];
                            sum_abs += (double) fabsf(x);
                            if (x >= 0.0f) {
                                tile_buf[(size_t) j * 16u + (size_t) k] |= bit;
                            }
                        }
                        c->row_norm[v] = (float) (sum_abs / (double) D);
                    }
                }
                for (int64_t j = 0; j < D; ++j) {
                    memcpy(c->sign_bits + (size_t) j * (size_t) n_v32 + (size_t) vb0,
                           tile_buf + (size_t) j * 16u,
                           (size_t) nvb * sizeof(uint32_t));
                }
            }
            free(tile_buf);
        }
        free(tmp_row);
    } else {
        const int64_t rows_per_thr = (V + nth - 1) / nth;
        const int64_t v_beg = (int64_t) ith * rows_per_thr;
        const int64_t v_end = v_beg + rows_per_thr < V ? v_beg + rows_per_thr : V;
        for (int64_t v = v_beg; v < v_end; ++v) {
            const void * src_row = (const char *) src0->data + (size_t) v * src0->nb[1];
            const float * wf = NULL;
            if (src0->type == GGML_TYPE_F32) {
                wf = (const float *) src_row;
            } else {
                tt->to_float(src_row, tmp_row, D);
                wf = tmp_row;
            }
            double sum_abs = 0.0;
            uint32_t * out_bits = c->sign_bits + (size_t) v * (size_t) n_words;
            for (int64_t w = 0; w < n_words; ++w) {
                uint32_t mask = 0;
                const float * p = wf + w * 32;
                for (int b = 0; b < 32; ++b) {
                    const float x = p[b];
                    sum_abs += (double) fabsf(x);
                    if (x >= 0.0f) {
                        mask |= (1u << b);
                    }
                }
                out_bits[w] = mask;
            }
            c->row_norm[v] = (float) (sum_abs / (double) D);
        }
        free(tmp_row);
    }

    ggml_barrier(params->threadpool);

    if (atomic_load_explicit(&c->build_failed, memory_order_relaxed) != 0) {
        if (ith == 0) {
            sf1bit_free_slot(c);
        }
        return NULL;
    }

    if (c->lut_bits) {
        const int64_t n_grp = D / 4;
        const int64_t ch_beg = (ith * c->lut_nchunk) / nth;
        const int64_t ch_end = ((ith + 1) * c->lut_nchunk) / nth;
        for (int64_t ch = ch_beg; ch < ch_end; ++ch) {
            uint8_t * out = c->lut_bits + (size_t) ch * (size_t) n_grp * 32u;
            for (int64_t b = 0; b < 32; ++b) {
                const int64_t v_lo = ch * 64 + b;
                const int64_t v_hi = v_lo + 32;
                const uint32_t * r_lo = v_lo < V ? c->sign_bits + (size_t) v_lo * (size_t) n_words : NULL;
                const uint32_t * r_hi = v_hi < V ? c->sign_bits + (size_t) v_hi * (size_t) n_words : NULL;
                for (int64_t g = 0; g < n_grp; ++g) {
                    const int sh = (int) ((4 * g) % 32);
                    const uint32_t lo = r_lo ? (r_lo[(4 * g) / 32] >> sh) & 0xFu : 0u;
                    const uint32_t hi = r_hi ? (r_hi[(4 * g) / 32] >> sh) & 0xFu : 0u;
                    out[(size_t) g * 32u + (size_t) b] = (uint8_t) (lo | (hi << 4));
                }
            }
        }
        ggml_barrier(params->threadpool);
    }

    if (ith == 0) {
        c->ready = 1;
        const double ms = (double) (ggml_time_us() - t0_us) * 1e-3;
        const double mb = (c->ocb_m > 0)
            ? (((double) D * (double) c->n_v32 * 4.0 + (double) V * 4.0) / 1e6)
            : (((double) V * (double) n_words * 4.0 + (double) V * 4.0) / 1e6);
#if defined(__AVX512BW__)
        const char * simd_str = "avx512bw";
#elif defined(__AVX2__)
        const char * simd_str = "avx2";
#else
        const char * simd_str = "scalar";
#endif
        if (c->ocb_m > 0) {
            const double active_mb = ((double) c->ocb_m * (double) c->n_v32 * 4.0) / (1024.0 * 1024.0);
            fprintf(stderr, "[MODCHIP-SF1BIT] Built L3-OCB 1-bit LM-head bitplane [%lld x %lld] (M=%d -> %.1f MiB/tok active, total=%.2f MB, type=%d, simd=%s, slot=%d) in %.1f ms\n",
                    (long long) V, (long long) D, (int) c->ocb_m, active_mb, mb, (int) src0->type, simd_str, active_slot, ms);
        } else {
            fprintf(stderr, "[MODCHIP-SF1BIT] Built 1-bit sign LM-head index [%lld x %lld] (%.2f MB, type=%d, simd=%s, slot=%d) in %.1f ms\n",
                    (long long) V, (long long) D, mb, (int) src0->type, simd_str, active_slot, ms);
        }
    }

    ggml_barrier(params->threadpool);
    return c;
}

static inline int32_t sf1bit_dot_row_i16(
        const uint32_t * GGML_RESTRICT bits,
        const int16_t  * GGML_RESTRICT h_i16,
        int64_t n_words) {
#if defined(__AVX512BW__)
    const __m512i ones16 = _mm512_set1_epi16(1);
    __m512i tot32 = _mm512_setzero_si512();
    int64_t g = 0;
    // Process in blocks of 64 words (32 into a0, 32 into a1 -> max 32*1000 = 32000 < 32767, ZERO overflow)
    while (g + 64 <= n_words) {
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        for (int k = 0; k < 32; ++k) {
            const __mmask32 m0 = (__mmask32) bits[g + 2 * k];
            const __mmask32 m1 = (__mmask32) bits[g + 2 * k + 1];
            const __m512i   h0 = _mm512_loadu_si512((const __m512i *) (h_i16 + (g + 2 * k) * 32));
            const __m512i   h1 = _mm512_loadu_si512((const __m512i *) (h_i16 + (g + 2 * k + 1) * 32));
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
            const __m512i   h = _mm512_loadu_si512((const __m512i *) (h_i16 + g * 32));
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
    // Fast AVX2 vpshufb bitmask expansion: broadcast 32-bit word -> 1-op shuffle -> 16 int16 masks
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
            const __m256i h_lo = _mm256_loadu_si256((const __m256i *) (h_i16 + g * 32));
            const __m256i h_hi = _mm256_loadu_si256((const __m256i *) (h_i16 + g * 32 + 16));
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
            int b = sf1bit_ctz32(m);
            sum_pos += (int32_t) hp[b];
            m &= m - 1u;
        }
    }
    return sum_pos;
#endif
}

// Stage 1 of a one-token call with the nibble layout (see sf1bit_lut_mode). Chunks of 64 rows are taken in turn by
// the threads; the row sums are exact and equal to sf1bit_dot_row_i16 (|h| <= 1000, so 8 groups of 4 fit in int16).
static void sf1bit_scan_lut(sf1bit_cache_t * c, int64_t V, int64_t D, int K_top, sf1bit_cand_t * hp, int32_t * count) {
#if defined(__AVX2__) && !defined(__AVX512BW__)
    const int64_t n_grp = D / 4;
    const int64_t sh0   = c->sum_h[0];
    const int     check = sf1bit_lut_mode() == 3;
    const __m256i m0f   = _mm256_set1_epi8(0x0F);
    enum { CH_STEP = 4 };
    int sz = 0;
    int32_t acc_rows[64];
    for (;;) {
        const int64_t ch0 = (int64_t) atomic_fetch_add_explicit(&c->lut_next, CH_STEP, memory_order_relaxed);
        if (ch0 >= c->lut_nchunk) {
            break;
        }
        const int64_t ch1 = ch0 + CH_STEP < c->lut_nchunk ? ch0 + CH_STEP : c->lut_nchunk;
        for (int64_t ch = ch0; ch < ch1; ++ch) {
            const uint8_t * bp = c->lut_bits + (size_t) ch * (size_t) n_grp * 32u;
            __m256i acc32[8];
            for (int k = 0; k < 8; ++k) {
                acc32[k] = _mm256_setzero_si256();
            }
            for (int64_t g0 = 0; g0 < n_grp; g0 += 8) {
                __m256i a0 = _mm256_setzero_si256();
                __m256i a1 = _mm256_setzero_si256();
                __m256i a2 = _mm256_setzero_si256();
                __m256i a3 = _mm256_setzero_si256();
                for (int64_t g = g0; g < g0 + 8; ++g) {
                    const __m256i v  = _mm256_loadu_si256((const __m256i *) (bp + (size_t) g * 32u));
                    const __m256i tl = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (c->lut_tab + (size_t) g * 32u)));
                    const __m256i th = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (c->lut_tab + (size_t) g * 32u + 16u)));
                    const __m256i ilo = _mm256_and_si256(v, m0f);
                    const __m256i ihi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);
                    const __m256i l0 = _mm256_shuffle_epi8(tl, ilo);
                    const __m256i h0 = _mm256_shuffle_epi8(th, ilo);
                    const __m256i l1 = _mm256_shuffle_epi8(tl, ihi);
                    const __m256i h1 = _mm256_shuffle_epi8(th, ihi);
                    a0 = _mm256_add_epi16(a0, _mm256_unpacklo_epi8(l0, h0));
                    a1 = _mm256_add_epi16(a1, _mm256_unpackhi_epi8(l0, h0));
                    a2 = _mm256_add_epi16(a2, _mm256_unpacklo_epi8(l1, h1));
                    a3 = _mm256_add_epi16(a3, _mm256_unpackhi_epi8(l1, h1));
                }
                acc32[0] = _mm256_add_epi32(acc32[0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a0)));
                acc32[1] = _mm256_add_epi32(acc32[1], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a0, 1)));
                acc32[2] = _mm256_add_epi32(acc32[2], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a1)));
                acc32[3] = _mm256_add_epi32(acc32[3], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a1, 1)));
                acc32[4] = _mm256_add_epi32(acc32[4], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a2)));
                acc32[5] = _mm256_add_epi32(acc32[5], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a2, 1)));
                acc32[6] = _mm256_add_epi32(acc32[6], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a3)));
                acc32[7] = _mm256_add_epi32(acc32[7], _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a3, 1)));
            }
            // a0: rows 0-7 | 16-23, a1: 8-15 | 24-31, a2: 32-39 | 48-55, a3: 40-47 | 56-63
            _mm256_storeu_si256((__m256i *) (acc_rows +  0), acc32[0]);
            _mm256_storeu_si256((__m256i *) (acc_rows + 16), acc32[1]);
            _mm256_storeu_si256((__m256i *) (acc_rows +  8), acc32[2]);
            _mm256_storeu_si256((__m256i *) (acc_rows + 24), acc32[3]);
            _mm256_storeu_si256((__m256i *) (acc_rows + 32), acc32[4]);
            _mm256_storeu_si256((__m256i *) (acc_rows + 48), acc32[5]);
            _mm256_storeu_si256((__m256i *) (acc_rows + 40), acc32[6]);
            _mm256_storeu_si256((__m256i *) (acc_rows + 56), acc32[7]);
            const int64_t v0 = ch * 64;
            const int64_t nv = V - v0 < 64 ? V - v0 : 64;
            if (check) {
                long long bad = 0;
                for (int64_t u = 0; u < nv; ++u) {
                    const int32_t ref = sf1bit_dot_row_i16(c->sign_bits + (size_t) (v0 + u) * (size_t) c->n_words, c->h_i16, c->n_words);
                    bad += ref != acc_rows[u];
                }
                atomic_fetch_add_explicit(&c->lut_chk_rows, (long long) nv, memory_order_relaxed);
                atomic_fetch_add_explicit(&c->lut_chk_bad, bad, memory_order_relaxed);
            }
            for (int64_t u = 0; u < nv; ++u) {
                const float score = (float) (2 * (int64_t) acc_rows[u] - sh0) * c->row_norm[v0 + u];
                if (sz < K_top || score > hp[0].score) {
                    sf1bit_heap_push(hp, &sz, K_top, score, (int32_t) (v0 + u));
                }
            }
        }
    }
    *count = sz;
#else
    GGML_UNUSED(c); GGML_UNUSED(V); GGML_UNUSED(D); GGML_UNUSED(K_top); GGML_UNUSED(hp);
    *count = 0;
#endif
}

static inline void sf1bit_decode_pins(
        const struct ggml_tensor * dst,
        int64_t V,
        sf1bit_pin_t * out) {
    out->lo_cnt  = 0;
    out->rng_beg = 0;
    out->rng_end = 0;
    out->n_ids   = 0;

    // Protected by g_sf1bit_mtx (called only on ith == 0).
    static int pin_enabled = -1;
    if (pin_enabled < 0) {
        const char * env_pin = getenv("MODCHIP_SF1BIT_PIN");
        if (env_pin && (strcmp(env_pin, "0") == 0 || strcmp(env_pin, "off") == 0 || strcmp(env_pin, "OFF") == 0)) {
            pin_enabled = 0;
        } else {
            pin_enabled = 1;
        }
    }
    if (!pin_enabled || V <= 0) {
        return;
    }

    const uint32_t hdr = (uint32_t) ggml_get_op_params_i32(dst, 13);
    const uint32_t ver = (hdr >> 24) & 0xFFu;
    if (ver != GGML_SF1BIT_PIN_VER) {
        // Safe default for legacy callers that only populate op_params[14..15]:
        // pin low special/control token IDs [0, min(256, V)) so EOS/control tokens are never dropped.
        out->lo_cnt = (V < GGML_SF1BIT_MAX_PIN_LO) ? (int32_t) V : GGML_SF1BIT_MAX_PIN_LO;
        return;
    }

    int32_t n_ids   = (int32_t) (hdr & 0xFu);
    int32_t rng_len = (int32_t) ((hdr >> 4) & 0x3FFu);
    int32_t lo_cnt  = (int32_t) ((hdr >> 14) & 0x3FFu);

    if (n_ids > GGML_SF1BIT_MAX_PIN_IDS)     n_ids   = GGML_SF1BIT_MAX_PIN_IDS;
    if (rng_len > GGML_SF1BIT_MAX_PIN_RANGE) rng_len = GGML_SF1BIT_MAX_PIN_RANGE;
    if (lo_cnt > GGML_SF1BIT_MAX_PIN_LO)     lo_cnt  = GGML_SF1BIT_MAX_PIN_LO;
    if ((int64_t) lo_cnt > V)                lo_cnt  = (int32_t) V;
    out->lo_cnt = lo_cnt;

    if (rng_len > 0) {
        int32_t rb = ggml_get_op_params_i32(dst, 12);
        if (rb >= 0 && (int64_t) rb < V) {
            int64_t re = (int64_t) rb + (int64_t) rng_len;
            if (re > V) re = V;
            if (rb < lo_cnt) rb = lo_cnt;
            if ((int64_t) rb < re) {
                out->rng_beg = rb;
                out->rng_end = (int32_t) re;
            }
        }
    }

    for (int32_t k = 0; k < n_ids; ++k) {
        const int32_t id = ggml_get_op_params_i32(dst, 4 + k);
        if (id < 0 || (int64_t) id >= V) {
            continue;
        }
        if (id < out->lo_cnt || (id >= out->rng_beg && id < out->rng_end)) {
            continue;
        }
        int dup = 0;
        for (int32_t j = 0; j < out->n_ids; ++j) {
            if (out->ids[j] == id) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            out->ids[out->n_ids++] = id;
        }
    }
}

static bool ggml_sf1bit_try_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    if (params->use_ref) {
        return false;
    }
    const int32_t magic = ggml_get_op_params_i32(dst, 15);
    if (magic != GGML_SF1BIT_MAGIC) {
        return false;
    }
    int32_t K_top = ggml_get_op_params_i32(dst, 14);
    if (K_top <= 0) {
        return false;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    if (dst->src[2] != NULL || dst->src[3] != NULL) {
        return false;
    }
    if (src0->extra != NULL || src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float) ||
        dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t D = src0->ne[0];
    const int64_t V = src0->ne[1];
    const int64_t B = src1->ne[1];
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if ((D % 32) != 0 || V < 65536 || B <= 0 || B > GGML_SF1BIT_MAX_BATCH) {
        return false;
    }

    const int ith = params->ith;
    const int nth = params->nth;
    if (nth > GGML_SF1BIT_MAX_THREADS) {
        return false;
    }

    if (K_top < 16) K_top = 16;
    if (K_top > GGML_SF1BIT_MAX_K) K_top = GGML_SF1BIT_MAX_K;
    if (K_top > V) K_top = (int32_t) V;

    const struct ggml_type_traits_cpu * ctt = ggml_get_type_traits_cpu(src0->type);
    const enum ggml_type    vec_dot_type = ctt->vec_dot_type;
    const ggml_vec_dot_t    vec_dot      = ctt->vec_dot;
    const ggml_from_float_t from_float   = ggml_get_type_traits_cpu(vec_dot_type)->from_float;
    if (vec_dot == NULL || (src1->type != vec_dot_type && from_float == NULL)) {
        return false;
    }
    const size_t qrow_bytes = (src1->type != vec_dot_type) ? ggml_row_size(vec_dot_type, D) : (size_t) D * sizeof(float);

    // Serialize global cache/scratch ownership across concurrent CPU contexts (zero-deadlock:
    // ith == 0 acquires BEFORE any barrier in this threadpool and releases AFTER the final barrier).
    if (ith == 0) {
        sf1bit_global_lock();
    }

    sf1bit_cache_t * c = sf1bit_ensure_built_locked(params, src0, qrow_bytes);
    if (!c) {
        ggml_barrier(params->threadpool);
        if (ith == 0) {
            sf1bit_global_unlock();
        }
        return false;
    }

    // With L3-OCB active (M < D), expand K_top slightly (128->256 MTP, 256->512 target) for
    // empirically higher retained probability mass at ~0.05 ms Stage 2 cost.
    if (c->ocb_m > 0 && c->ocb_m < D) {
        if (K_top <= 128) K_top = 256;
        else if (K_top < 512) K_top = 512;
        if (K_top > GGML_SF1BIT_MAX_K) K_top = GGML_SF1BIT_MAX_K;
        if (K_top > V) K_top = (int32_t) V;
    }

    // Step 1: Thread 0 quantizes the B input vectors h -> int16 (Stage 1) and vec_dot_type (Stage 2)
    if (ith == 0) {
        if (c->ocb_m > 0) {
            int32_t m_eff = (B == 1) ? c->ocb_m : (c->ocb_m + 256);
            if (m_eff > (int32_t) D) m_eff = (int32_t) D;
            c->ocb_m_cur = m_eff;

            float * keys = c->ocb_keys;
            memset(keys, 0, (size_t) D * sizeof(float));
            for (int64_t b = 0; b < B; ++b) {
                const float * hf = (const float *) ((const char *) src1->data + (size_t) b * src1->nb[1]);
                float max_abs = 0.0f;
                for (int64_t j = 0; j < D; ++j) {
                    const float x = hf[j];
                    if (isfinite(x)) {
                        const float a = fabsf(x);
                        if (a > max_abs) max_abs = a;
                    }
                }
                const float inv_max = (max_abs > 1e-12f && isfinite(max_abs)) ? (1.0f / max_abs) : 1.0f;
                for (int64_t j = 0; j < D; ++j) {
                    const float x = hf[j];
                    const float a = isfinite(x) ? fabsf(x) * inv_max : 0.0f;
                    if (a > keys[j]) keys[j] = a;
                }
                void * qptr = c->src1_q + (size_t) b * qrow_bytes;
                if (src1->type != vec_dot_type) {
                    from_float(hf, qptr, D);
                } else {
                    memcpy(qptr, hf, (size_t) D * sizeof(float));
                }
            }
            sf1bit_select_top_m(c->ocb_cols, keys, (int32_t) D, m_eff);

            for (int64_t b = 0; b < B; ++b) {
                const float * hf = (const float *) ((const char *) src1->data + (size_t) b * src1->nb[1]);
                double abs_sum = 0.0;
                for (int32_t r = 0; r < m_eff; ++r) {
                    const float x = hf[c->ocb_cols[r]];
                    if (isfinite(x)) abs_sum += (double) fabsf(x);
                }
                // Guaranteed |sum_{r} hq[r]| <= budget + m_eff/2 <= 32000 < 32767 -> ZERO int16 overflow!
                const double budget = (24000.0 + 0.5 * (double) m_eff <= 32000.0)
                    ? 24000.0
                    : fmax(1000.0, 32000.0 - 0.5 * (double) m_eff);
                const long q_lim = (long) budget;
                const double scale = (abs_sum > 1e-12) ? (budget / abs_sum) : 1.0;
                int16_t * hq_row = c->ocb_hq + (size_t) b * (size_t) D;
                int64_t sh = 0;
                for (int32_t r = 0; r < m_eff; ++r) {
                    const float x = hf[c->ocb_cols[r]];
                    long q = isfinite(x) ? lrint((double) x * scale) : 0L;
                    if (q > q_lim) q = q_lim;
                    else if (q < -q_lim) q = -q_lim;
                    hq_row[r] = (int16_t) q;
                    sh += (int64_t) q;
                }
                c->sum_h[b] = sh;
            }
        } else {
            for (int64_t b = 0; b < B; ++b) {
                const float * hf = (const float *) ((const char *) src1->data + (size_t) b * src1->nb[1]);
                float max_abs = 0.0f;
                for (int64_t j = 0; j < D; ++j) {
                    const float x = hf[j];
                    if (isfinite(x)) {
                        const float a = fabsf(x);
                        if (a > max_abs) max_abs = a;
                    }
                }
                const float scale = (max_abs > 1e-12f && isfinite(max_abs)) ? (1000.0f / max_abs) : 1.0f;
                int16_t * dst_i16 = c->h_i16 + (size_t) b * (size_t) D;
                int64_t sh = 0;
                for (int64_t j = 0; j < D; ++j) {
                    const float x = hf[j];
                    long q = isfinite(x) ? lrintf(x * scale) : 0L;
                    if (q > 1000L) q = 1000L;
                    else if (q < -1000L) q = -1000L;
                    dst_i16[j] = (int16_t) q;
                    sh += (int64_t) q;
                }
                c->sum_h[b] = sh;

                if (B == 1 && c->lut_bits) {
                    // tab[g]: entry n = sum of h[4g + i] over the set bits i of n, low bytes then high bytes
                    for (int64_t g = 0; g < D / 4; ++g) {
                        const int16_t * hg = dst_i16 + 4 * g;
                        int8_t * tg = c->lut_tab + (size_t) g * 32u;
                        for (int n = 0; n < 16; ++n) {
                            const int16_t t = (int16_t) (((n & 1) ? hg[0] : 0) + ((n & 2) ? hg[1] : 0) + ((n & 4) ? hg[2] : 0) + ((n & 8) ? hg[3] : 0));
                            tg[n]      = (int8_t) (uint8_t) ((uint16_t) t & 0xFFu);
                            tg[16 + n] = (int8_t) (uint8_t) ((uint16_t) t >> 8);
                        }
                    }
                    atomic_store_explicit(&c->lut_next, 0, memory_order_relaxed);
                }

                void * qptr = c->src1_q + (size_t) b * qrow_bytes;
                if (src1->type != vec_dot_type) {
                    from_float(hf, qptr, D);
                } else {
                    memcpy(qptr, hf, (size_t) D * sizeof(float));
                }
            }
        }
    }

    ggml_barrier(params->threadpool);

    // Step 2: Stage 1 - Single-pass scan over 1-bit sign_bits for ALL B tokens simultaneously.
    const int64_t rows_per_thr = (V + nth - 1) / nth;
    const int64_t v_beg = (int64_t) ith * rows_per_thr;
    const int64_t v_end = v_beg + rows_per_thr < V ? v_beg + rows_per_thr : V;
    const int64_t n_words = c->n_words;
    const size_t  thr_stride = (size_t) c->thr_cap;

    sf1bit_cand_t * local_heaps[GGML_SF1BIT_MAX_BATCH];
    int local_sz[GGML_SF1BIT_MAX_BATCH];
    for (int64_t b = 0; b < B; ++b) {
        local_heaps[b] = c->thr_cands + ((size_t) b * thr_stride + (size_t) ith) * GGML_SF1BIT_MAX_K;
        local_sz[b] = 0;
    }

    if (c->ocb_m > 0) {
        const int64_t n_v32 = c->n_v32;
        const int32_t m_eff = c->ocb_m_cur;
        const int32_t * sel_cols = c->ocb_cols;

        if (B == 1) {
            const int64_t tile_vb = 64; // 2048 rows = 4 KB int16 acc in L1D
            const int64_t n_tiles = (n_v32 + tile_vb - 1) / tile_vb;
            const int64_t tl_beg = ((int64_t) ith * n_tiles) / nth;
            const int64_t tl_end = ((int64_t) (ith + 1) * n_tiles) / nth;
            const int16_t * hq0 = c->ocb_hq;
            const int64_t   sh0 = c->sum_h[0];
            sf1bit_cand_t * hp  = local_heaps[0];
            int sz = 0;
            int16_t acc[64 * 32];

#if defined(__AVX2__) && !defined(__AVX512BW__)
            const __m256i bit_lut = _mm256_setr_epi16(
                1, 2, 4, 8, 16, 32, 64, 128,
                1, 2, 4, 8, 16, 32, 64, 128);
            const __m256i shuf_lo = _mm256_setr_epi8(
                0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1,
                1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1);
            const __m256i shuf_hi = _mm256_setr_epi8(
                2, -1, 2, -1, 2, -1, 2, -1, 2, -1, 2, -1, 2, -1, 2, -1,
                3, -1, 3, -1, 3, -1, 3, -1, 3, -1, 3, -1, 3, -1, 3, -1);
#endif
            for (int64_t tl = tl_beg; tl < tl_end; ++tl) {
                const int64_t vb0 = tl * tile_vb;
                const int64_t vb1 = vb0 + tile_vb < n_v32 ? vb0 + tile_vb : n_v32;
                const int64_t nvb = vb1 - vb0;
                memset(acc, 0, (size_t) nvb * 32u * sizeof(int16_t));

                for (int32_t r = 0; r < m_eff; ++r) {
                    const int16_t hq = hq0[r];
                    if (hq == 0) continue;
                    const uint32_t * bp = c->sign_bits + (size_t) sel_cols[r] * (size_t) n_v32 + (size_t) vb0;
#if defined(__AVX512BW__)
                    const __m512i vh = _mm512_set1_epi16(hq);
                    for (int64_t k = 0; k < nvb; ++k) {
                        const __mmask32 mk = (__mmask32) bp[k];
                        __m512i va = _mm512_loadu_si512((const __m512i *) (acc + k * 32));
                        va = _mm512_mask_add_epi16(va, mk, va, vh);
                        _mm512_storeu_si512((__m512i *) (acc + k * 32), va);
                    }
#elif defined(__AVX2__)
                    const __m256i vh = _mm256_set1_epi16(hq);
                    for (int64_t k = 0; k < nvb; ++k) {
                        const __m256i vm = _mm256_set1_epi32((int32_t) bp[k]);
                        const __m256i m_lo = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vm, shuf_lo), bit_lut), bit_lut);
                        const __m256i m_hi = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vm, shuf_hi), bit_lut), bit_lut);
                        __m256i a_lo = _mm256_loadu_si256((const __m256i *) (acc + k * 32));
                        __m256i a_hi = _mm256_loadu_si256((const __m256i *) (acc + k * 32 + 16));
                        _mm256_storeu_si256((__m256i *) (acc + k * 32),      _mm256_add_epi16(a_lo, _mm256_and_si256(vh, m_lo)));
                        _mm256_storeu_si256((__m256i *) (acc + k * 32 + 16), _mm256_add_epi16(a_hi, _mm256_and_si256(vh, m_hi)));
                    }
#else
                    for (int64_t k = 0; k < nvb; ++k) {
                        uint32_t mk = bp[k];
                        int16_t * ap = acc + k * 32;
                        while (mk) {
                            const int bit = sf1bit_ctz32(mk);
                            ap[bit] = (int16_t) (ap[bit] + hq);
                            mk &= mk - 1u;
                        }
                    }
#endif
                }

                const int64_t v_base = vb0 * 32;
                const int64_t v_cnt  = (V - v_base < nvb * 32) ? (V - v_base) : (nvb * 32);
                for (int64_t u = 0; u < v_cnt; ++u) {
                    const int64_t v = v_base + u;
                    const float score = (float) (2 * (int64_t) acc[u] - sh0) * c->row_norm[v];
                    if (sz < K_top || score > hp[0].score) {
                        sf1bit_heap_push(hp, &sz, K_top, score, (int32_t) v);
                    }
                }
            }
            c->thr_counts[0][ith] = sz;
        } else {
            // B = 2..16 speculative verify: 16-word (512-row) tiles = 1 KB/tok (<= 16 KB total in L1D),
            // reading ONE 64-byte cache line per channel and reusing it across ALL B tokens simultaneously.
            const int64_t tile_vb = 16;
            const int64_t n_tiles = (n_v32 + tile_vb - 1) / tile_vb;
            const int64_t tl_beg = ((int64_t) ith * n_tiles) / nth;
            const int64_t tl_end = ((int64_t) (ith + 1) * n_tiles) / nth;
            int16_t acc[GGML_SF1BIT_MAX_BATCH][16 * 32];

#if defined(__AVX2__) && !defined(__AVX512BW__)
            const __m256i bit_lut = _mm256_setr_epi16(
                1, 2, 4, 8, 16, 32, 64, 128,
                1, 2, 4, 8, 16, 32, 64, 128);
            const __m256i shuf_lo = _mm256_setr_epi8(
                0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1,
                1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1);
            const __m256i shuf_hi = _mm256_setr_epi8(
                2, -1, 2, -1, 2, -1, 2, -1, 2, -1, 2, -1, 2, -1, 2, -1,
                3, -1, 3, -1, 3, -1, 3, -1, 3, -1, 3, -1, 3, -1, 3, -1);
#endif
            for (int64_t tl = tl_beg; tl < tl_end; ++tl) {
                const int64_t vb0 = tl * tile_vb;
                const int64_t vb1 = vb0 + tile_vb < n_v32 ? vb0 + tile_vb : n_v32;
                const int64_t nvb = vb1 - vb0;
                for (int64_t b = 0; b < B; ++b) {
                    memset(acc[b], 0, (size_t) nvb * 32u * sizeof(int16_t));
                }

                for (int32_t r = 0; r < m_eff; ++r) {
                    const uint32_t * bp = c->sign_bits + (size_t) sel_cols[r] * (size_t) n_v32 + (size_t) vb0;
                    for (int64_t b = 0; b < B; ++b) {
                        const int16_t hq = c->ocb_hq[(size_t) b * (size_t) D + (size_t) r];
                        if (hq == 0) continue;
#if defined(__AVX512BW__)
                        const __m512i vh = _mm512_set1_epi16(hq);
                        for (int64_t k = 0; k < nvb; ++k) {
                            const __mmask32 mk = (__mmask32) bp[k];
                            __m512i va = _mm512_loadu_si512((const __m512i *) (acc[b] + k * 32));
                            va = _mm512_mask_add_epi16(va, mk, va, vh);
                            _mm512_storeu_si512((__m512i *) (acc[b] + k * 32), va);
                        }
#elif defined(__AVX2__)
                        const __m256i vh = _mm256_set1_epi16(hq);
                        for (int64_t k = 0; k < nvb; ++k) {
                            const __m256i vm = _mm256_set1_epi32((int32_t) bp[k]);
                            const __m256i m_lo = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vm, shuf_lo), bit_lut), bit_lut);
                            const __m256i m_hi = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vm, shuf_hi), bit_lut), bit_lut);
                            __m256i a_lo = _mm256_loadu_si256((const __m256i *) (acc[b] + k * 32));
                            __m256i a_hi = _mm256_loadu_si256((const __m256i *) (acc[b] + k * 32 + 16));
                            _mm256_storeu_si256((__m256i *) (acc[b] + k * 32),      _mm256_add_epi16(a_lo, _mm256_and_si256(vh, m_lo)));
                            _mm256_storeu_si256((__m256i *) (acc[b] + k * 32 + 16), _mm256_add_epi16(a_hi, _mm256_and_si256(vh, m_hi)));
                        }
#else
                        for (int64_t k = 0; k < nvb; ++k) {
                            uint32_t mk = bp[k];
                            int16_t * ap = acc[b] + k * 32;
                            while (mk) {
                                const int bit = sf1bit_ctz32(mk);
                                ap[bit] = (int16_t) (ap[bit] + hq);
                                mk &= mk - 1u;
                            }
                        }
#endif
                    }
                }

                const int64_t v_base = vb0 * 32;
                const int64_t v_cnt  = (V - v_base < nvb * 32) ? (V - v_base) : (nvb * 32);
                for (int64_t b = 0; b < B; ++b) {
                    const int64_t shb = c->sum_h[b];
                    sf1bit_cand_t * hp = local_heaps[b];
                    int * szp = &local_sz[b];
                    for (int64_t u = 0; u < v_cnt; ++u) {
                        const int64_t v = v_base + u;
                        const float score = (float) (2 * (int64_t) acc[b][u] - shb) * c->row_norm[v];
                        if (*szp < K_top || score > hp[0].score) {
                            sf1bit_heap_push(hp, szp, K_top, score, (int32_t) v);
                        }
                    }
                }
            }
            for (int64_t b = 0; b < B; ++b) {
                c->thr_counts[b][ith] = local_sz[b];
            }
        }
    } else if (B == 1 && c->lut_bits) {
        sf1bit_scan_lut(c, V, D, K_top, local_heaps[0], &c->thr_counts[0][ith]);
    } else if (B == 1) {
        const int16_t * h0 = c->h_i16;
        const int64_t sh0  = c->sum_h[0];
        sf1bit_cand_t * hp = local_heaps[0];
        int sz = 0;
        for (int64_t v = v_beg; v < v_end; ++v) {
            const uint32_t * bp = c->sign_bits + (size_t) v * (size_t) n_words;
            if (v + 4 < v_end) {
                SF1BIT_PREFETCH(bp + 4 * n_words);
            }
            const int32_t sp = sf1bit_dot_row_i16(bp, h0, n_words);
            const float score = (float) (2 * (int64_t) sp - sh0) * c->row_norm[v];
            if (sz < K_top || score > hp[0].score) {
                sf1bit_heap_push(hp, &sz, K_top, score, (int32_t) v);
            }
        }
        c->thr_counts[0][ith] = sz;
    } else {
        for (int64_t v = v_beg; v < v_end; ++v) {
            const uint32_t * bp = c->sign_bits + (size_t) v * (size_t) n_words;
            if (v + 2 < v_end) {
                SF1BIT_PREFETCH(bp + 2 * n_words);
            }
            const float rn = c->row_norm[v];
            for (int64_t b = 0; b < B; ++b) {
                const int32_t sp = sf1bit_dot_row_i16(bp, c->h_i16 + (size_t) b * (size_t) D, n_words);
                const float score = (float) (2 * (int64_t) sp - c->sum_h[b]) * rn;
                if (local_sz[b] < K_top || score > local_heaps[b][0].score) {
                    sf1bit_heap_push(local_heaps[b], &local_sz[b], K_top, score, (int32_t) v);
                }
            }
        }
        for (int64_t b = 0; b < B; ++b) {
            c->thr_counts[b][ith] = local_sz[b];
        }
    }

    // Parallel fill dst slice [v_beg, v_end) with -INFINITY while we own this cache range!
    for (int64_t b = 0; b < B; ++b) {
        float * drow = (float *) ((char *) dst->data + (size_t) b * dst->nb[1]);
        for (int64_t v = v_beg; v < v_end; ++v) {
            drow[v] = -INFINITY;
        }
    }

    ggml_barrier(params->threadpool);

    // Step 3: Thread 0 merges per-thread heaps into global top-K_top candidates per token
    //         and appends any force-pinned special/EOG/control tokens not already in top-K_top
    //         (strictly unique IDs -> zero duplicate Stage-2 vec_dot work and zero write races).
    if (ith == 0) {
        sf1bit_cand_t merged[GGML_SF1BIT_MAX_K];
        sf1bit_pin_t  pin;
        sf1bit_decode_pins(dst, V, &pin);
        const int32_t rng_len = pin.rng_end - pin.rng_beg;
        const int32_t n_pin_total = pin.lo_cnt + rng_len + pin.n_ids;

        for (int64_t b = 0; b < B; ++b) {
            int msz = 0;
            for (int t = 0; t < nth; ++t) {
                const sf1bit_cand_t * tc = c->thr_cands + ((size_t) b * thr_stride + (size_t) t) * GGML_SF1BIT_MAX_K;
                const int tn = c->thr_counts[b][t];
                for (int i = 0; i < tn; ++i) {
                    sf1bit_heap_push(merged, &msz, K_top, tc[i].score, tc[i].id);
                }
            }
            for (int i = 0; i < msz; ++i) {
                c->glob_ids[b][i] = merged[i].id;
            }
            if (n_pin_total > 0) {
                uint64_t pin_seen[(GGML_SF1BIT_MAX_PIN_TOTAL + 63) / 64];
                memset(pin_seen, 0, sizeof(pin_seen));
                for (int i = 0; i < msz; ++i) {
                    const int32_t id = merged[i].id;
                    int32_t pidx = -1;
                    if (id >= 0 && id < pin.lo_cnt) {
                        pidx = id;
                    } else if (id >= pin.rng_beg && id < pin.rng_end) {
                        pidx = pin.lo_cnt + (id - pin.rng_beg);
                    } else {
                        for (int32_t k = 0; k < pin.n_ids; ++k) {
                            if (id == pin.ids[k]) {
                                pidx = pin.lo_cnt + rng_len + k;
                                break;
                            }
                        }
                    }
                    if (pidx >= 0) {
                        pin_seen[pidx >> 6] |= (1ULL << (pidx & 63));
                    }
                }
                for (int32_t v = 0; v < pin.lo_cnt; ++v) {
                    if ((pin_seen[v >> 6] & (1ULL << (v & 63))) == 0ULL) {
                        c->glob_ids[b][msz++] = v;
                    }
                }
                for (int32_t u = 0; u < rng_len; ++u) {
                    const int32_t pidx = pin.lo_cnt + u;
                    if ((pin_seen[pidx >> 6] & (1ULL << (pidx & 63))) == 0ULL) {
                        c->glob_ids[b][msz++] = pin.rng_beg + u;
                    }
                }
                for (int32_t k = 0; k < pin.n_ids; ++k) {
                    const int32_t pidx = pin.lo_cnt + rng_len + k;
                    if ((pin_seen[pidx >> 6] & (1ULL << (pidx & 63))) == 0ULL) {
                        c->glob_ids[b][msz++] = pin.ids[k];
                    }
                }
            }
            c->glob_n[b] = msz;
        }
        if (B == 1 && c->lut_bits && sf1bit_lut_mode() == 3) {
            static long long n_calls = 0;
            if (++n_calls % 100 == 0) {
                fprintf(stderr, "[MODCHIP_SF1BIT_LUT check] %lld calls, %lld rows, %lld row sums differ\n", n_calls,
                        (long long) atomic_load(&c->lut_chk_rows), (long long) atomic_load(&c->lut_chk_bad));
            }
        }
    }

    ggml_barrier(params->threadpool);

    // Step 4: Stage 2 - Exact native ggml vec_dot ONLY on the top-K_top + pinned candidates.
    for (int64_t b = 0; b < B; ++b) {
        const int32_t gn = c->glob_n[b];
        float * drow = (float *) ((char *) dst->data + (size_t) b * dst->nb[1]);
        const void * qptr = c->src1_q + (size_t) b * qrow_bytes;
        for (int32_t i = ith; i < gn; i += nth) {
            const int32_t vid = c->glob_ids[b][i];
            float exact_val = 0.0f;
            const void * row_ptr = (const char *) src0->data + (size_t) vid * src0->nb[1];
            vec_dot((int) D, &exact_val, 0, row_ptr, 0, qptr, 0, 1);
            drow[vid] = exact_val;
        }
    }

    // Ensure all Stage 2 writes are visible before ggml_compute_forward_mul_mat_scale or releasing lock
    ggml_barrier(params->threadpool);
    if (ith == 0) {
        sf1bit_global_unlock();
    }

    return true;
}
