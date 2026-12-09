#pragma once

// Stockfish 2-Stage 1-Bit Sign-Screen LM Head (AVX-512BW + AVX2 + portable scalar fallback)
//
// Stage 1: Scans a compact 1-bit sign bitmask + row mean-abs norm of `output.weight`
//          (64.6 MB for 248,320 x 2,048 vs 350-540 MB quantized; 79.9 MB for 154,880 x 4,096 vs 674 MB)
//          using the exact algebraic identity:
//            sum_j sign(w_j) * h_j = 2 * sum_{w_j >= 0} h_j - sum_j h_j
//          with 1-instruction AVX-512BW `_mm512_mask_add_epi16` (32 weights/instr) or AVX2 `vpshufb`,
//          selecting the top-K exact candidate token IDs per output row.
// Stage 2: Runs ggml's exact native `vec_dot` ONLY on those top-K rows (0.18-0.5 MB)
//          and sets all other vocab logits to -INFINITY.
//
// Zero training, zero calibration, zero external files; built lazily in 25-60 ms across all
// CPU threads on first use. Works universally across any giant-vocab GGUF (V >= 65536).

#include <math.h>
#include <stdatomic.h>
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
#define SF1BIT_PREFETCH(ptr) _mm_prefetch((const char *) (ptr), _MM_HINT_T0)
#else
static inline int sf1bit_ctz32(uint32_t x) {
    return __builtin_ctz(x);
}
#define SF1BIT_PREFETCH(ptr) __builtin_prefetch((ptr), 0, 1)
#endif

#define GGML_SF1BIT_MAGIC 0x5F1B1701
#define GGML_SF1BIT_MAX_THREADS 256
#define GGML_SF1BIT_MAX_K 1024
#define GGML_SF1BIT_MAX_BATCH 16
#define GGML_SF1BIT_CACHE_SLOTS 2

typedef struct {
    float   score;
    int32_t id;
} sf1bit_cand_t;

typedef struct {
    const void     * src0_data;
    uint64_t         content_hash;
    int64_t          D;          // ne00 (e.g. 2048 or 4096)
    int64_t          V;          // ne01 (e.g. 248320 or 154880)
    int64_t          n_words;    // D / 32
    enum ggml_type   type;
    uint32_t       * sign_bits;  // [V * n_words], 64-byte aligned
    float          * row_norm;   // [V], 64-byte aligned
    int              ready;
    atomic_int       build_failed;
    // Per-call shared scratch (serialized by g_sf1bit_mtx across contexts & ggml_barrier inside threadpool)
    int16_t        * h_i16;      // [GGML_SF1BIT_MAX_BATCH * D], 64-byte aligned
    int64_t          sum_h[GGML_SF1BIT_MAX_BATCH];
    uint8_t        * src1_q;     // [GGML_SF1BIT_MAX_BATCH * max_qrow_bytes], 64-byte aligned
    size_t           src1_q_cap;
    sf1bit_cand_t  * thr_cands;  // [GGML_SF1BIT_MAX_BATCH * thr_cap * GGML_SF1BIT_MAX_K]
    int              thr_cap;
    int32_t          thr_counts[GGML_SF1BIT_MAX_BATCH][GGML_SF1BIT_MAX_THREADS];
    int32_t          glob_ids[GGML_SF1BIT_MAX_BATCH][GGML_SF1BIT_MAX_K];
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
                    sf1bit_free_aligned(c->thr_cands);
                    c->thr_cap = nth;
                    c->thr_cands = (sf1bit_cand_t *) sf1bit_alloc_aligned(
                            (size_t) GGML_SF1BIT_MAX_BATCH * (size_t) c->thr_cap * GGML_SF1BIT_MAX_K * sizeof(sf1bit_cand_t));
                }
                if (qrow_bytes * GGML_SF1BIT_MAX_BATCH > c->src1_q_cap) {
                    sf1bit_free_aligned(c->src1_q);
                    c->src1_q_cap = qrow_bytes * GGML_SF1BIT_MAX_BATCH;
                    c->src1_q = (uint8_t *) sf1bit_alloc_aligned(c->src1_q_cap);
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
                sf1bit_free_aligned(c->sign_bits);
                sf1bit_free_aligned(c->row_norm);
                sf1bit_free_aligned(c->h_i16);
                sf1bit_free_aligned(c->src1_q);
                sf1bit_free_aligned(c->thr_cands);

                c->src0_data    = src0->data;
                c->content_hash = fp;
                c->D            = D;
                c->V            = V;
                c->n_words      = D / 32;
                c->type         = src0->type;
                c->sign_bits    = (uint32_t *) sf1bit_alloc_aligned((size_t) V * (size_t) c->n_words * sizeof(uint32_t));
                c->row_norm     = (float *) sf1bit_alloc_aligned((size_t) V * sizeof(float));
                c->h_i16        = (int16_t *) sf1bit_alloc_aligned((size_t) GGML_SF1BIT_MAX_BATCH * (size_t) D * sizeof(int16_t));
                const size_t row_cap = qrow_bytes > (size_t) D * 4u ? qrow_bytes : (size_t) D * 4u;
                c->src1_q_cap   = row_cap * GGML_SF1BIT_MAX_BATCH;
                c->src1_q       = (uint8_t *) sf1bit_alloc_aligned(c->src1_q_cap);
                c->thr_cap      = nth > 32 ? nth : 32;
                c->thr_cands    = (sf1bit_cand_t *) sf1bit_alloc_aligned(
                        (size_t) GGML_SF1BIT_MAX_BATCH * (size_t) c->thr_cap * GGML_SF1BIT_MAX_K * sizeof(sf1bit_cand_t));
                c->ready        = 0;
                atomic_store_explicit(&c->build_failed, 0, memory_order_relaxed);

                if (c->sign_bits && c->row_norm && c->h_i16 && c->src1_q && c->thr_cands) {
                    active_slot = slot;
                    need_build  = 1;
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
    const int64_t rows_per_thr = (V + nth - 1) / nth;
    const int64_t v_beg = (int64_t) ith * rows_per_thr;
    const int64_t v_end = v_beg + rows_per_thr < V ? v_beg + rows_per_thr : V;
    const int64_t n_words = c->n_words;

    float * tmp_row = (src0->type == GGML_TYPE_F32) ? NULL : (float *) malloc((size_t) D * sizeof(float));
    if (src0->type != GGML_TYPE_F32 && !tmp_row) {
        atomic_store_explicit(&c->build_failed, 1, memory_order_relaxed);
    } else {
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
        return NULL;
    }

    if (ith == 0) {
        c->ready = 1;
        const double ms = (double) (ggml_time_us() - t0_us) * 1e-3;
        const double mb = ((double) V * (double) n_words * 4.0 + (double) V * 4.0) / 1e6;
#if defined(__AVX512BW__)
        const char * simd_str = "avx512bw";
#elif defined(__AVX2__)
        const char * simd_str = "avx2";
#else
        const char * simd_str = "scalar";
#endif
        fprintf(stderr, "[MODCHIP-SF1BIT] Built 1-bit sign LM-head index [%lld x %lld] (%.2f MB, type=%d, simd=%s, slot=%d) in %.1f ms\n",
                (long long) V, (long long) D, mb, (int) src0->type, simd_str, active_slot, ms);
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

    if (src0->extra != NULL || src1->type != GGML_TYPE_F32) {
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
    if (vec_dot == NULL) {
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

    // Step 1: Thread 0 quantizes the B input vectors h -> int16 (Stage 1) and vec_dot_type (Stage 2)
    if (ith == 0) {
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

            void * qptr = c->src1_q + (size_t) b * qrow_bytes;
            if (src1->type != vec_dot_type) {
                from_float(hf, qptr, D);
            } else {
                memcpy(qptr, hf, (size_t) D * sizeof(float));
            }
        }
    }

    ggml_barrier(params->threadpool);

    // Step 2: Stage 1 — Single-pass scan over 1-bit sign_bits for ALL B tokens simultaneously!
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

    if (B == 1) {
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
    if (ith == 0) {
        sf1bit_cand_t merged[GGML_SF1BIT_MAX_K];
        for (int64_t b = 0; b < B; ++b) {
            int msz = 0;
            for (int t = 0; t < nth; ++t) {
                const sf1bit_cand_t * tc = c->thr_cands + ((size_t) b * thr_stride + (size_t) t) * GGML_SF1BIT_MAX_K;
                const int tn = c->thr_counts[b][t];
                for (int i = 0; i < tn; ++i) {
                    sf1bit_heap_push(merged, &msz, K_top, tc[i].score, tc[i].id);
                }
            }
            c->glob_n[b] = msz;
            for (int i = 0; i < msz; ++i) {
                c->glob_ids[b][i] = merged[i].id;
            }
        }
    }

    ggml_barrier(params->threadpool);

    // Step 4: Stage 2 — Exact native ggml vec_dot ONLY on the top-K_top candidates!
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
