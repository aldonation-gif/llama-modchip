#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-quants.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "simd-mappings.h"

#include "../../quants.h"
#include "../../ggml-cpu-impl.h"

#include <math.h>
#include <string.h>
#include <assert.h>
#include <stdlib.h> // for qsort
#include <stdio.h>  // for GGML_ASSERT

#define GROUP_MAX_EPS 1e-15f
#define GROUP_MAX_EPS_IQ3_XXS 1e-8f
#define GROUP_MAX_EPS_IQ2_S 1e-8f
#define GROUP_MAX_EPS_IQ1_M 1e-7f
#define GROUP_MAX_EPS_IQ1_S 1e-12f

#define UNUSED GGML_UNUSED

#if defined(_MSC_VER)
#include <intrin.h>
static inline int mc_ctz32(unsigned int v) {
    unsigned long idx = 0;
    _BitScanForward(&idx, v);
    return (int) idx;
}
#else
#define mc_ctz32(v) __builtin_ctz(v)
#endif

// some compilers don't provide _mm256_set_m128i, e.g. gcc 7
#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)

#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__SSSE3__)
// multiply int8_t, add results pairwise twice
static inline __m128i mul_sum_i8_pairs(const __m128i x, const __m128i y) {
    // Get absolute values of x vectors
    const __m128i ax = _mm_sign_epi8(x, x);
    // Sign the values of the y vectors
    const __m128i sy = _mm_sign_epi8(y, x);
    // Perform multiplication and create 16-bit values
    const __m128i dot = _mm_maddubs_epi16(ax, sy);
    const __m128i ones = _mm_set1_epi16(1);
    return _mm_madd_epi16(ones, dot);
}

#if __AVX__ || __AVX2__ || __AVX512F__
// horizontally add 8 floats
static inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

#if defined(__AVX512F__)
static inline __m512 mc_insertf32x8_hi(const __m512 lo, const __m256 hi) {
    return _mm512_castpd_ps(_mm512_insertf64x4(_mm512_castps_pd(lo), _mm256_castps_pd(hi), 1));
}

static inline float hsum_float_16(const __m512 x) {
    return hsum_float_8(_mm256_add_ps(_mm512_castps512_ps256(x), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(x), 1))));
}
#endif

// horizontally add 8 int32_t
static inline int hsum_i32_8(const __m256i a) {
    const __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extractf128_si256(a, 1));
    const __m128i hi64 = _mm_unpackhi_epi64(sum128, sum128);
    const __m128i sum64 = _mm_add_epi32(hi64, sum128);
    const __m128i hi32  = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}

// horizontally add 4 int32_t
static inline int hsum_i32_4(const __m128i a) {
    const __m128i hi64 = _mm_unpackhi_epi64(a, a);
    const __m128i sum64 = _mm_add_epi32(hi64, a);
    const __m128i hi32  = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}

#if defined(__AVX2__) || defined(__AVX512F__)
static inline __m256i mul_add_epi8(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

// spread 32 bits to 32 bytes { 0x00, 0xFF }
static inline __m256i bytes_from_bits_32(const uint8_t * x) {
    uint32_t x32;
    memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(
            0x0303030303030303, 0x0202020202020202,
            0x0101010101010101, 0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}

// Unpack 32 4-bit fields into 32 bytes
// The output vector contains 32 bytes, each one in [ 0 .. 15 ] interval
static inline __m256i bytes_from_nibbles_32(const uint8_t * rsi)
{
    const __m128i tmp = _mm_loadu_si128((const __m128i *)rsi);
    const __m256i bytes = MM256_SET_M128I(_mm_srli_epi16(tmp, 4), tmp);
    const __m256i lowMask = _mm256_set1_epi8( 0xF );
    return _mm256_and_si256(lowMask, bytes);
}

// add int16_t pairwise and return as float vector
static inline __m256 sum_i16_pairs_float(const __m256i x) {
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i summed_pairs = _mm256_madd_epi16(ones, x);
    return _mm256_cvtepi32_ps(summed_pairs);
}

static inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i summed_pairs = _mm256_dpbusd_epi32(zero, ax, sy);
    return _mm256_cvtepi32_ps(summed_pairs);
#elif defined(__AVXVNNI__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i summed_pairs = _mm256_dpbusd_avx_epi32(zero, ax, sy);
    return _mm256_cvtepi32_ps(summed_pairs);
#else
    // Perform multiplication and create 16-bit values
    const __m256i dot = _mm256_maddubs_epi16(ax, sy);
    return sum_i16_pairs_float(dot);
#endif
}

// multiply int8_t, add results pairwise twice and return as float vector
static inline __m256 mul_sum_i8_pairs_float(const __m256i x, const __m256i y) {
#if __AVXVNNIINT8__
    const __m256i zero = _mm256_setzero_si256();
    const __m256i summed_pairs = _mm256_dpbssd_epi32(zero, x, y);
    return _mm256_cvtepi32_ps(summed_pairs);
#else
    // Get absolute values of x vectors
    const __m256i ax = _mm256_sign_epi8(x, x);
    // Sign the values of the y vectors
    const __m256i sy = _mm256_sign_epi8(y, x);
    return mul_sum_us8_pairs_float(ax, sy);
#endif
}

static inline __m128i packNibbles( __m256i bytes )
{
    // Move bits within 16-bit lanes from 0000_abcd_0000_efgh into 0000_0000_abcd_efgh
#if __AVX512F__
    const __m256i bytes_srli_4 = _mm256_srli_epi16(bytes, 4);   // 0000_0000_abcd_0000
    bytes = _mm256_or_si256(bytes, bytes_srli_4);               // 0000_abcd_abcd_efgh
    return _mm256_cvtepi16_epi8(bytes);                         // abcd_efgh
#else
    const __m256i lowByte = _mm256_set1_epi16( 0xFF );
    __m256i high = _mm256_andnot_si256( lowByte, bytes );
    __m256i low = _mm256_and_si256( lowByte, bytes );
    high = _mm256_srli_epi16( high, 4 );
    bytes = _mm256_or_si256( low, high );

    // Compress uint16_t lanes into bytes
    __m128i r0 = _mm256_castsi256_si128( bytes );
    __m128i r1 = _mm256_extracti128_si256( bytes, 1 );
    return _mm_packus_epi16( r0, r1 );
#endif
}
#elif defined(__AVX__)
static inline __m128i packNibbles( __m128i bytes1, __m128i bytes2 )
{
    // Move bits within 16-bit lanes from 0000_abcd_0000_efgh into 0000_0000_abcd_efgh
    const __m128i lowByte = _mm_set1_epi16( 0xFF );
    __m128i high = _mm_andnot_si128( lowByte, bytes1 );
    __m128i low = _mm_and_si128( lowByte, bytes1 );
    high = _mm_srli_epi16( high, 4 );
    bytes1 = _mm_or_si128( low, high );
    high = _mm_andnot_si128( lowByte, bytes2 );
    low = _mm_and_si128( lowByte, bytes2 );
    high = _mm_srli_epi16( high, 4 );
    bytes2 = _mm_or_si128( low, high );

    return _mm_packus_epi16( bytes1, bytes2);
}

static inline __m128i mul_add_epi8_sse(const __m128i x, const __m128i y) {
    const __m128i ax = _mm_sign_epi8(x, x);
    const __m128i sy = _mm_sign_epi8(y, x);
    return _mm_maddubs_epi16(ax, sy);
}

// spread 32 bits to 32 bytes { 0x00, 0xFF }
static inline __m256i bytes_from_bits_32(const uint8_t * x) {
    uint32_t x32;
    memcpy(&x32, x, sizeof(uint32_t));
    const __m128i shuf_maskl = _mm_set_epi64x(0x0101010101010101, 0x0000000000000000);
    const __m128i shuf_maskh = _mm_set_epi64x(0x0303030303030303, 0x0202020202020202);
    __m128i bytesl = _mm_shuffle_epi8(_mm_set1_epi32(x32), shuf_maskl);
    __m128i bytesh = _mm_shuffle_epi8(_mm_set1_epi32(x32), shuf_maskh);
    const __m128i bit_mask = _mm_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytesl = _mm_or_si128(bytesl, bit_mask);
    bytesh = _mm_or_si128(bytesh, bit_mask);
    bytesl = _mm_cmpeq_epi8(bytesl, _mm_set1_epi64x(-1));
    bytesh = _mm_cmpeq_epi8(bytesh, _mm_set1_epi64x(-1));
    return MM256_SET_M128I(bytesh, bytesl);
}

// Unpack 32 4-bit fields into 32 bytes
// The output vector contains 32 bytes, each one in [ 0 .. 15 ] interval
static inline __m256i bytes_from_nibbles_32(const uint8_t * rsi)
{
    // Load 16 bytes from memory
    __m128i tmpl = _mm_loadu_si128((const __m128i *)rsi);
    __m128i tmph = _mm_srli_epi16(tmpl, 4);
    const __m128i lowMask = _mm_set1_epi8(0xF);
    tmpl = _mm_and_si128(lowMask, tmpl);
    tmph = _mm_and_si128(lowMask, tmph);
    return MM256_SET_M128I(tmph, tmpl);
}

// add int16_t pairwise and return as float vector
static inline __m256 sum_i16_pairs_float(const __m128i xh, const __m128i xl) {
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i summed_pairsl = _mm_madd_epi16(ones, xl);
    const __m128i summed_pairsh = _mm_madd_epi16(ones, xh);
    const __m256i summed_pairs = MM256_SET_M128I(summed_pairsh, summed_pairsl);
    return _mm256_cvtepi32_ps(summed_pairs);
}

static inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
    const __m128i axl = _mm256_castsi256_si128(ax);
    const __m128i axh = _mm256_extractf128_si256(ax, 1);
    const __m128i syl = _mm256_castsi256_si128(sy);
    const __m128i syh = _mm256_extractf128_si256(sy, 1);
    // Perform multiplication and create 16-bit values
    const __m128i dotl = _mm_maddubs_epi16(axl, syl);
    const __m128i doth = _mm_maddubs_epi16(axh, syh);
    return sum_i16_pairs_float(doth, dotl);
}

// multiply int8_t, add results pairwise twice and return as float vector
static inline __m256 mul_sum_i8_pairs_float(const __m256i x, const __m256i y) {
    const __m128i xl = _mm256_castsi256_si128(x);
    const __m128i xh = _mm256_extractf128_si256(x, 1);
    const __m128i yl = _mm256_castsi256_si128(y);
    const __m128i yh = _mm256_extractf128_si256(y, 1);
    // Get absolute values of x vectors
    const __m128i axl = _mm_sign_epi8(xl, xl);
    const __m128i axh = _mm_sign_epi8(xh, xh);
    // Sign the values of the y vectors
    const __m128i syl = _mm_sign_epi8(yl, xl);
    const __m128i syh = _mm_sign_epi8(yh, xh);
    // Perform multiplication and create 16-bit values
    const __m128i dotl = _mm_maddubs_epi16(axl, syl);
    const __m128i doth = _mm_maddubs_epi16(axh, syh);
    return sum_i16_pairs_float(doth, dotl);
}

// larger version of mul_sum_i8_pairs_float where x and y are each represented by four 128-bit vectors
static inline __m256 mul_sum_i8_quad_float(const __m128i x_1_0, const __m128i x_1_1, const __m128i x_2_0, const __m128i x_2_1,
                                           const __m128i y_1_0, const __m128i y_1_1, const __m128i y_2_0, const __m128i y_2_1) {
    const __m128i mone = _mm_set1_epi16(1);

    const __m128i p16_1_0 = mul_add_epi8_sse(x_1_0, y_1_0);
    const __m128i p16_1_1 = mul_add_epi8_sse(x_1_1, y_1_1);
    const __m128i p16_2_0 = mul_add_epi8_sse(x_2_0, y_2_0);
    const __m128i p16_2_1 = mul_add_epi8_sse(x_2_1, y_2_1);
    const __m128i p_1_0 = _mm_madd_epi16(p16_1_0, mone);
    const __m128i p_1_1 = _mm_madd_epi16(p16_1_1, mone);
    const __m128i p_2_0 = _mm_madd_epi16(p16_2_0, mone);
    const __m128i p_2_1 = _mm_madd_epi16(p16_2_1, mone);
    const __m128i p_1 = _mm_add_epi32(p_1_0, p_1_1);
    const __m128i p_2 = _mm_add_epi32(p_2_0, p_2_1);
    return _mm256_cvtepi32_ps(MM256_SET_M128I(p_2, p_1));
}

// quad fp16 delta calculation
static inline __m256 quad_fp16_delta_float(const float x0, const float y0, const float x1, const float y1) {
    // GGML_CPU_FP16_TO_FP32 is faster than Intel F16C
    return _mm256_set_m128(_mm_set1_ps(GGML_CPU_FP16_TO_FP32(x1) * GGML_CPU_FP16_TO_FP32(y1)),
                           _mm_set1_ps(GGML_CPU_FP16_TO_FP32(x0) * GGML_CPU_FP16_TO_FP32(y0)));
}

static inline __m256 quad_mx_delta_float(const uint8_t x0, const float y0, const uint8_t x1, const float y1) {
    return _mm256_set_m128(_mm_set1_ps(GGML_CPU_E8M0_TO_FP32_HALF(x1) * GGML_CPU_FP16_TO_FP32(y1)),
                           _mm_set1_ps(GGML_CPU_E8M0_TO_FP32_HALF(x0) * GGML_CPU_FP16_TO_FP32(y0)));
}
#endif
#elif defined(__SSSE3__)
static inline __m128i bytes_from_bits_16(const uint8_t * x) {
    uint16_t x16;
    memcpy(&x16, x, sizeof(uint16_t));

    const __m128i shuf_mask = _mm_set_epi64x(0x0101010101010101, 0x0000000000000000);
    __m128i bytes = _mm_shuffle_epi8(_mm_set1_epi16((short) x16), shuf_mask);
    const __m128i bit_mask = _mm_set_epi64x(0x7fbfdfeff7fbfdfe, 0x7fbfdfeff7fbfdfe);
    bytes = _mm_or_si128(bytes, bit_mask);

    return _mm_cmpeq_epi8(bytes, _mm_set1_epi64x(-1));
}

// horizontally add 4x4 floats
static inline float hsum_float_4x4(const __m128 a, const __m128 b, const __m128 c, const __m128 d) {
    __m128 res_0 =_mm_hadd_ps(a, b);
    __m128 res_1 =_mm_hadd_ps(c, d);
    __m128 res =_mm_hadd_ps(res_0, res_1);
    res =_mm_hadd_ps(res, res);
    res =_mm_hadd_ps(res, res);

    return _mm_cvtss_f32(res);
}
#endif // __AVX__ || __AVX2__ || __AVX512F__
#endif // defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__SSSE3__)

#if defined(__AVX2__) && defined(__F16C__)
// modchip: MODCHIP_Q8_0_DIV8=0 quantizes one q8_0 block at a time; unset or 1: the scales of 8 blocks with one divps
// pair and one cvtps_ph (faster on the E-cores, where the two scalar divisions per block were the bottleneck) on
// hosts without AVX-512, 2: everywhere. Same bytes.
static bool mc_q8_0_div8_enabled(void) {
    static int en = -1;
    if (en < 0) {
        const char * e = getenv("MODCHIP_Q8_0_DIV8");
        const int v = (e && e[0] != '\0') ? atoi(e) : 1;
        en = (v == 2 || (v == 1 && !ggml_cpu_has_avx512())) ? 1 : 0;
    }
    return en == 1;
}
#endif

void quantize_row_q8_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(QK8_0 == 32);
    assert(k % QK8_0 == 0);
    const int nb = k / QK8_0;

    block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__AVX2__) || defined(__AVX__)
    int ib = 0;
#if defined(__AVX2__) && defined(__F16C__)
    if (nb >= 8 && mc_q8_0_div8_enabled()) {
        // per block the max(abs) of below; d and id of 8 blocks as vectors (IEEE division: same values), then the
        // multiply, convert and pack of below
        const __m256  signBit = _mm256_set1_ps( -0.0f );
        const __m256i perm    = _mm256_setr_epi32( 0, 4, 1, 5, 2, 6, 3, 7 );
        for (; ib + 8 <= nb; ib += 8) {
            float mx[8];
            for (int b = 0; b < 8; ++b) {
                const float * xb = x + (ib + b)*QK8_0;
                __m256 maxAbs = _mm256_andnot_ps( signBit, _mm256_loadu_ps( xb ) );
                maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, _mm256_loadu_ps( xb + 8 ) ) );
                maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, _mm256_loadu_ps( xb + 16 ) ) );
                maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, _mm256_loadu_ps( xb + 24 ) ) );
                __m128 max4 = _mm_max_ps( _mm256_extractf128_ps( maxAbs, 1 ), _mm256_castps256_ps128( maxAbs ) );
                max4 = _mm_max_ps( max4, _mm_movehl_ps( max4, max4 ) );
                max4 = _mm_max_ss( max4, _mm_movehdup_ps( max4 ) );
                mx[b] = _mm_cvtss_f32( max4 );
            }
            const __m256 vmx = _mm256_loadu_ps( mx );
            const __m256 vd  = _mm256_div_ps( vmx, _mm256_set1_ps( 127.f ) );
            const __m256 vid = _mm256_blendv_ps( _mm256_setzero_ps(), _mm256_div_ps( _mm256_set1_ps( 127.f ), vmx ),
                                                 _mm256_cmp_ps( vmx, _mm256_setzero_ps(), _CMP_NEQ_UQ ) );
            uint16_t dh[8];
            float    idv[8];
            _mm_storeu_si128( (__m128i *) dh, _mm256_cvtps_ph( vd, 0 ) );
            _mm256_storeu_ps( idv, vid );
            for (int b = 0; b < 8; ++b) {
                const float * xb = x + (ib + b)*QK8_0;
                y[ib + b].d = dh[b];
                const __m256 mul = _mm256_set1_ps( idv[b] );
                __m256i i0 = _mm256_cvtps_epi32( _mm256_mul_ps( _mm256_loadu_ps( xb ), mul ) );
                __m256i i1 = _mm256_cvtps_epi32( _mm256_mul_ps( _mm256_loadu_ps( xb + 8 ), mul ) );
                __m256i i2 = _mm256_cvtps_epi32( _mm256_mul_ps( _mm256_loadu_ps( xb + 16 ), mul ) );
                __m256i i3 = _mm256_cvtps_epi32( _mm256_mul_ps( _mm256_loadu_ps( xb + 24 ), mul ) );
                i0 = _mm256_packs_epi32( i0, i1 );
                i2 = _mm256_packs_epi32( i2, i3 );
                i0 = _mm256_packs_epi16( i0, i2 );
                _mm256_storeu_si256( (__m256i *) y[ib + b].qs, _mm256_permutevar8x32_epi32( i0, perm ) );
            }
        }
        x += ib*QK8_0;
    }
#endif
    for (int i = ib; i < nb; i++) {
        // Load elements into 4 AVX vectors
        __m256 v0 = _mm256_loadu_ps( x );
        __m256 v1 = _mm256_loadu_ps( x + 8 );
        __m256 v2 = _mm256_loadu_ps( x + 16 );
        __m256 v3 = _mm256_loadu_ps( x + 24 );
        x += 32;

        // Compute max(abs(e)) for the block
        const __m256 signBit = _mm256_set1_ps( -0.0f );
        __m256 maxAbs = _mm256_andnot_ps( signBit, v0 );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v1 ) );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v2 ) );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v3 ) );

        __m128 max4 = _mm_max_ps( _mm256_extractf128_ps( maxAbs, 1 ), _mm256_castps256_ps128( maxAbs ) );
        max4 = _mm_max_ps( max4, _mm_movehl_ps( max4, max4 ) );
        max4 = _mm_max_ss( max4, _mm_movehdup_ps( max4 ) );
        const float maxScalar = _mm_cvtss_f32( max4 );

        // Quantize these floats
        const float d = maxScalar / 127.f;
        y[i].d = GGML_CPU_FP32_TO_FP16(d);
        const float id = ( maxScalar != 0.0f ) ? 127.f / maxScalar : 0.0f;
        const __m256 mul = _mm256_set1_ps( id );

        // Apply the multiplier and convert directly to integers (uses round-to-nearest-even MXCSR default)
        v0 = _mm256_mul_ps( v0, mul );
        v1 = _mm256_mul_ps( v1, mul );
        v2 = _mm256_mul_ps( v2, mul );
        v3 = _mm256_mul_ps( v3, mul );

        __m256i i0 = _mm256_cvtps_epi32( v0 );
        __m256i i1 = _mm256_cvtps_epi32( v1 );
        __m256i i2 = _mm256_cvtps_epi32( v2 );
        __m256i i3 = _mm256_cvtps_epi32( v3 );

#if defined(__AVX2__)
        // Convert int32 to int16
        i0 = _mm256_packs_epi32( i0, i1 );	// 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7, 12, 13, 14, 15
        i2 = _mm256_packs_epi32( i2, i3 );	// 16, 17, 18, 19,  24, 25, 26, 27,  20, 21, 22, 23, 28, 29, 30, 31
                                            // Convert int16 to int8
        i0 = _mm256_packs_epi16( i0, i2 );	// 0, 1, 2, 3,  8, 9, 10, 11,  16, 17, 18, 19,  24, 25, 26, 27,  4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31

        // We got our precious signed bytes, but the order is now wrong
        // These AVX2 pack instructions process 16-byte pieces independently
        // The following instruction is fixing the order
        const __m256i perm = _mm256_setr_epi32( 0, 4, 1, 5, 2, 6, 3, 7 );
        i0 = _mm256_permutevar8x32_epi32( i0, perm );

        _mm256_storeu_si256((__m256i *)y[i].qs, i0);
#else
        // Since we don't have in AVX some necessary functions,
        // we split the registers in half and call AVX2 analogs from SSE
        __m128i ni0 = _mm256_castsi256_si128( i0 );
        __m128i ni1 = _mm256_extractf128_si256( i0, 1);
        __m128i ni2 = _mm256_castsi256_si128( i1 );
        __m128i ni3 = _mm256_extractf128_si256( i1, 1);
        __m128i ni4 = _mm256_castsi256_si128( i2 );
        __m128i ni5 = _mm256_extractf128_si256( i2, 1);
        __m128i ni6 = _mm256_castsi256_si128( i3 );
        __m128i ni7 = _mm256_extractf128_si256( i3, 1);

        // Convert int32 to int16
        ni0 = _mm_packs_epi32( ni0, ni1 );
        ni2 = _mm_packs_epi32( ni2, ni3 );
        ni4 = _mm_packs_epi32( ni4, ni5 );
        ni6 = _mm_packs_epi32( ni6, ni7 );
        // Convert int16 to int8
        ni0 = _mm_packs_epi16( ni0, ni2 );
        ni4 = _mm_packs_epi16( ni4, ni6 );

        _mm_storeu_si128((__m128i *)(y[i].qs +  0), ni0);
        _mm_storeu_si128((__m128i *)(y[i].qs + 16), ni4);
#endif
    }
#else
    GGML_UNUSED(nb);
    // scalar
    quantize_row_q8_0_ref(x, y, k);
#endif
}

void quantize_row_q8_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK8_1 == 0);
    const int nb = k / QK8_1;

    block_q8_1 * GGML_RESTRICT y = vy;
#if defined(__AVX2__) || defined(__AVX__)
    for (int i = 0; i < nb; i++) {
        // Load elements into 4 AVX vectors
        __m256 v0 = _mm256_loadu_ps( x );
        __m256 v1 = _mm256_loadu_ps( x + 8 );
        __m256 v2 = _mm256_loadu_ps( x + 16 );
        __m256 v3 = _mm256_loadu_ps( x + 24 );
        x += 32;

        // Compute max(abs(e)) for the block
        const __m256 signBit = _mm256_set1_ps( -0.0f );
        __m256 maxAbs = _mm256_andnot_ps( signBit, v0 );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v1 ) );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v2 ) );
        maxAbs = _mm256_max_ps( maxAbs, _mm256_andnot_ps( signBit, v3 ) );

        __m128 max4 = _mm_max_ps( _mm256_extractf128_ps( maxAbs, 1 ), _mm256_castps256_ps128( maxAbs ) );
        max4 = _mm_max_ps( max4, _mm_movehl_ps( max4, max4 ) );
        max4 = _mm_max_ss( max4, _mm_movehdup_ps( max4 ) );
        const float max_scalar = _mm_cvtss_f32( max4 );

        // Quantize these floats
        const float d = max_scalar / 127.f;
        y[i].d = GGML_CPU_FP32_TO_FP16(d);
        const float id = ( max_scalar != 0.0f ) ? 127.f / max_scalar : 0.0f;
        const __m256 mul = _mm256_set1_ps( id );

        // Apply the multiplier and convert directly to integers (uses round-to-nearest-even MXCSR default)
        v0 = _mm256_mul_ps( v0, mul );
        v1 = _mm256_mul_ps( v1, mul );
        v2 = _mm256_mul_ps( v2, mul );
        v3 = _mm256_mul_ps( v3, mul );

        __m256i i0 = _mm256_cvtps_epi32( v0 );
        __m256i i1 = _mm256_cvtps_epi32( v1 );
        __m256i i2 = _mm256_cvtps_epi32( v2 );
        __m256i i3 = _mm256_cvtps_epi32( v3 );

#if defined(__AVX2__)
        // Compute the sum of the quants and set y[i].s
        y[i].s = GGML_CPU_FP32_TO_FP16(d * hsum_i32_8(_mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3))));

        // Convert int32 to int16
        i0 = _mm256_packs_epi32( i0, i1 );	// 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7, 12, 13, 14, 15
        i2 = _mm256_packs_epi32( i2, i3 );	// 16, 17, 18, 19,  24, 25, 26, 27,  20, 21, 22, 23, 28, 29, 30, 31
                                            // Convert int16 to int8
        i0 = _mm256_packs_epi16( i0, i2 );	// 0, 1, 2, 3,  8, 9, 10, 11,  16, 17, 18, 19,  24, 25, 26, 27,  4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31

        // We got our precious signed bytes, but the order is now wrong
        // These AVX2 pack instructions process 16-byte pieces independently
        // The following instruction is fixing the order
        const __m256i perm = _mm256_setr_epi32( 0, 4, 1, 5, 2, 6, 3, 7 );
        i0 = _mm256_permutevar8x32_epi32( i0, perm );

        _mm256_storeu_si256((__m256i *)y[i].qs, i0);
#else
        // Since we don't have in AVX some necessary functions,
        // we split the registers in half and call AVX2 analogs from SSE
        __m128i ni0 = _mm256_castsi256_si128( i0 );
        __m128i ni1 = _mm256_extractf128_si256( i0, 1);
        __m128i ni2 = _mm256_castsi256_si128( i1 );
        __m128i ni3 = _mm256_extractf128_si256( i1, 1);
        __m128i ni4 = _mm256_castsi256_si128( i2 );
        __m128i ni5 = _mm256_extractf128_si256( i2, 1);
        __m128i ni6 = _mm256_castsi256_si128( i3 );
        __m128i ni7 = _mm256_extractf128_si256( i3, 1);

        // Compute the sum of the quants and set y[i].s
        const __m128i s0 = _mm_add_epi32(_mm_add_epi32(ni0, ni1), _mm_add_epi32(ni2, ni3));
        const __m128i s1 = _mm_add_epi32(_mm_add_epi32(ni4, ni5), _mm_add_epi32(ni6, ni7));
        y[i].s = GGML_CPU_FP32_TO_FP16(d * hsum_i32_4(_mm_add_epi32(s0, s1)));

        // Convert int32 to int16
        ni0 = _mm_packs_epi32( ni0, ni1 );
        ni2 = _mm_packs_epi32( ni2, ni3 );
        ni4 = _mm_packs_epi32( ni4, ni5 );
        ni6 = _mm_packs_epi32( ni6, ni7 );
        // Convert int16 to int8
        ni0 = _mm_packs_epi16( ni0, ni2 );
        ni4 = _mm_packs_epi16( ni4, ni6 );

        _mm_storeu_si128((__m128i *)(y[i].qs +  0), ni0);
        _mm_storeu_si128((__m128i *)(y[i].qs + 16), ni4);
#endif
    }
#else
    GGML_UNUSED(nb);
    // scalar
    quantize_row_q8_1_ref(x, y, k);
#endif
}

void quantize_row_q8_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    assert(k % QK_K == 0);
    const int64_t nb = k / QK_K;
    block_q8_K * GGML_RESTRICT y = (block_q8_K *)vy;
    const __m512i v_127 = _mm512_set1_epi32(127);

    for (int64_t i = 0; i < nb; ++i) {
        __m512 v[16];
        __m512 vmax_abs = _mm512_setzero_ps();
        for (int g = 0; g < 16; ++g) {
            v[g] = _mm512_loadu_ps(x + 16 * g);
            vmax_abs = _mm512_max_ps(vmax_abs, _mm512_abs_ps(v[g]));
        }
        const float amax = _mm512_reduce_max_ps(vmax_abs);
        if (!amax) {
            y[i].d = 0.0f;
            memset(y[i].qs, 0, QK_K);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        const __m512 v_amax = _mm512_set1_ps(amax);
        float max_val = 0.0f;
        for (int g = 0; g < 16; ++g) {
            const __mmask16 m = _mm512_cmpeq_ps_mask(_mm512_abs_ps(v[g]), v_amax);
            if (m) {
                max_val = x[16 * g + mc_ctz32(m)];
                break;
            }
        }
        const float iscale = -127.0f / max_val;
        const __m512 v_iscale = _mm512_set1_ps(iscale);

        for (int g = 0; g < 4; ++g) {
            const __m512i i0 = _mm512_min_epi32(v_127, _mm512_cvtps_epi32(_mm512_mul_ps(v[4*g + 0], v_iscale)));
            const __m512i i1 = _mm512_min_epi32(v_127, _mm512_cvtps_epi32(_mm512_mul_ps(v[4*g + 1], v_iscale)));
            const __m512i i2 = _mm512_min_epi32(v_127, _mm512_cvtps_epi32(_mm512_mul_ps(v[4*g + 2], v_iscale)));
            const __m512i i3 = _mm512_min_epi32(v_127, _mm512_cvtps_epi32(_mm512_mul_ps(v[4*g + 3], v_iscale)));

            _mm_storeu_si128((__m128i *)(y[i].qs + 64*g +  0), _mm512_cvtepi32_epi8(i0));
            _mm_storeu_si128((__m128i *)(y[i].qs + 64*g + 16), _mm512_cvtepi32_epi8(i1));
            _mm_storeu_si128((__m128i *)(y[i].qs + 64*g + 32), _mm512_cvtepi32_epi8(i2));
            _mm_storeu_si128((__m128i *)(y[i].qs + 64*g + 48), _mm512_cvtepi32_epi8(i3));

            const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(i0), _mm512_extracti64x4_epi64(i0, 1));
            const __m256i s1 = _mm256_add_epi32(_mm512_castsi512_si256(i1), _mm512_extracti64x4_epi64(i1, 1));
            const __m256i s2 = _mm256_add_epi32(_mm512_castsi512_si256(i2), _mm512_extracti64x4_epi64(i2, 1));
            const __m256i s3 = _mm256_add_epi32(_mm512_castsi512_si256(i3), _mm512_extracti64x4_epi64(i3, 1));
            const __m256i h01 = _mm256_hadd_epi32(s0, s1);
            const __m256i h23 = _mm256_hadd_epi32(s2, s3);
            const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
            const __m128i bsum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
            _mm_storeu_si64(&y[i].bsums[4*g], _mm_packs_epi32(bsum4, bsum4));
        }
        y[i].d = 1.0f / iscale;
        x += QK_K;
    }
#else
    quantize_row_q8_K_ref(x, vy, k);
#endif
}

//===================================== Dot products =================================

//
// Helper functions
//

#if __AVX__ || __AVX2__ || __AVX512F__

// shuffles to pick the required scales in dot products
static inline __m256i get_scale_shuffle_q3k(int i) {
    static const uint8_t k_shuffle[128] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    };
    return _mm256_loadu_si256((const __m256i*)k_shuffle + i);
}
static inline __m256i get_scale_shuffle_k4(int i) {
    static const uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };
    return _mm256_loadu_si256((const __m256i*)k_shuffle + i);
}
static inline __m128i get_scale_shuffle(int i) {
    static const uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
    };
    return _mm_loadu_si128((const __m128i*)k_shuffle + i);
}
#endif

void ggml_vec_dot_q1_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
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

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);
    const bool nt_pf = ggml_cpu_nt_stream_active;
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        if (nt_pf && ib + 4 < nb) {
            _mm_prefetch((const char *) &x[ib + 4], _MM_HINT_NTA);
        }
        const float d0 = GGML_CPU_FP16_TO_FP32(x[ib].d);
        uint64_t bits01, bits23;
        memcpy(&bits01, &x[ib].qs[0], sizeof(uint64_t));
        memcpy(&bits23, &x[ib].qs[8], sizeof(uint64_t));
        const block_q8_0 * GGML_RESTRICT y_ptr = &y[ib * 4];

        const __m512i u01  = _mm512_maskz_set1_epi8((__mmask64) bits01, 2);
        const __m512i u23  = _mm512_maskz_set1_epi8((__mmask64) bits23, 2);
        const __m512i qy01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y_ptr[0].qs)),
                _mm256_loadu_si256((const __m256i *) y_ptr[1].qs), 1);
        const __m512i qy23 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y_ptr[2].qs)),
                _mm256_loadu_si256((const __m256i *) y_ptr[3].qs), 1);

        const __m512i s01 = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, u01, qy01), _mm512_dpbusd_epi32(zero512, ones512, qy01));
        const __m512i s23 = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, u23, qy23), _mm512_dpbusd_epi32(zero512, ones512, qy23));

        const __m512 sc01 = mc_insertf32x8_hi(
                _mm512_castps256_ps512(_mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(y_ptr[0].d))),
                _mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(y_ptr[1].d)));
        const __m512 sc23 = mc_insertf32x8_hi(
                _mm512_castps256_ps512(_mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(y_ptr[2].d))),
                _mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(y_ptr[3].d)));

        acc0 = _mm512_fmadd_ps(sc01, _mm512_cvtepi32_ps(s01), acc0);
        acc1 = _mm512_fmadd_ps(sc23, _mm512_cvtepi32_ps(s23), acc1);
    }

    *s = hsum_float_16(_mm512_add_ps(acc0, acc1));
#elif defined(__AVX2__)
    const __m256i ones_8 = _mm256_set1_epi8(1);
    const __m256i ones_16 = _mm256_set1_epi16(1);
    const __m256i byte_shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_masks = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, (char) -128, 1, 2, 4, 8, 16, 32, 64, (char) -128,
            1, 2, 4, 8, 16, 32, 64, (char) -128, 1, 2, 4, 8, 16, 32, 64, (char) -128);
    const __m256i zero = _mm256_setzero_si256();
    const bool nt_pf = ggml_cpu_nt_stream_active;
    __m256 acc = _mm256_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        if (nt_pf && ib + 4 < nb) {
            _mm_prefetch((const char *) &x[ib + 4], _MM_HINT_NTA);
        }
        const float d0 = GGML_CPU_FP16_TO_FP32(x[ib].d);
        const block_q8_0 * GGML_RESTRICT y_ptr = &y[ib * 4];

        __m256 acc_block;
        {
            uint32_t qs32_0;
            memcpy(&qs32_0, x[ib].qs, sizeof(qs32_0));
            const __m256i qy = _mm256_loadu_si256((const __m256i *) y_ptr[0].qs);
            const __m256i sm = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qs32_0), byte_shuf), bit_masks), zero);
            const __m256i sy = _mm256_sub_epi8(_mm256_xor_si256(qy, sm), sm);
            const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_8, sy), ones_16);
            acc_block = _mm256_mul_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y_ptr[0].d)), _mm256_cvtepi32_ps(s32));
        }
        for (int K = 1; K < 4; ++K) {
            uint32_t qs32_k;
            memcpy(&qs32_k, x[ib].qs + K * 4, sizeof(qs32_k));
            const __m256i qy = _mm256_loadu_si256((const __m256i *) y_ptr[K].qs);
            const __m256i sm = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qs32_k), byte_shuf), bit_masks), zero);
            const __m256i sy = _mm256_sub_epi8(_mm256_xor_si256(qy, sm), sm);
            const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_8, sy), ones_16);
            acc_block = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y_ptr[K].d)), _mm256_cvtepi32_ps(s32), acc_block);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d0), acc_block, acc);
    }

    *s = hsum_float_8(acc);
#elif defined(__AVX__)
    const __m128i ones_8 = _mm_set1_epi8(1);
    const __m128i ones_16 = _mm_set1_epi16(1);
    const __m128i zero = _mm_setzero_si128();
    __m256 acc = _mm256_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[ib].d);
        const block_q8_0 * GGML_RESTRICT y_ptr = &y[ib * 4];
        __m256 acc_block;
        {
            const __m256i bit_mask = bytes_from_bits_32(&x[ib].qs[0]);
            const __m128i bit_mask_0 = _mm256_castsi256_si128(bit_mask);
            const __m128i bit_mask_1 = _mm256_extractf128_si256(bit_mask, 1);
            const __m128i qy_0 = _mm_loadu_si128((const __m128i *) &y_ptr[0].qs[0]);
            const __m128i qy_1 = _mm_loadu_si128((const __m128i *) &y_ptr[0].qs[16]);
            const __m128i sign_mask_0 = _mm_cmpeq_epi8(bit_mask_0, zero);
            const __m128i sign_mask_1 = _mm_cmpeq_epi8(bit_mask_1, zero);
            const __m128i sy_0 = _mm_sub_epi8(_mm_xor_si128(qy_0, sign_mask_0), sign_mask_0);
            const __m128i sy_1 = _mm_sub_epi8(_mm_xor_si128(qy_1, sign_mask_1), sign_mask_1);
            const __m128i sum16_0 = _mm_maddubs_epi16(ones_8, sy_0);
            const __m128i sum16_1 = _mm_maddubs_epi16(ones_8, sy_1);
            const __m128i sum32_0 = _mm_madd_epi16(sum16_0, ones_16);
            const __m128i sum32_1 = _mm_madd_epi16(sum16_1, ones_16);
            const __m256 q = _mm256_cvtepi32_ps(MM256_SET_M128I(sum32_1, sum32_0));
            acc_block = _mm256_mul_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y_ptr[0].d)), q);
        }
        for(int K = 1; K < 4; ++K) {
            const __m256i bit_mask = bytes_from_bits_32(&x[ib].qs[(K) * 4]);
            const __m128i bit_mask_0 = _mm256_castsi256_si128(bit_mask);
            const __m128i bit_mask_1 = _mm256_extractf128_si256(bit_mask, 1);
            const __m128i qy_0 = _mm_loadu_si128((const __m128i *) &y_ptr[(K)].qs[0]);
            const __m128i qy_1 = _mm_loadu_si128((const __m128i *) &y_ptr[(K)].qs[16]);
            const __m128i sign_mask_0 = _mm_cmpeq_epi8(bit_mask_0, zero);
            const __m128i sign_mask_1 = _mm_cmpeq_epi8(bit_mask_1, zero);
            const __m128i sy_0 = _mm_sub_epi8(_mm_xor_si128(qy_0, sign_mask_0), sign_mask_0);
            const __m128i sy_1 = _mm_sub_epi8(_mm_xor_si128(qy_1, sign_mask_1), sign_mask_1);
            const __m128i sum16_0 = _mm_maddubs_epi16(ones_8, sy_0);
            const __m128i sum16_1 = _mm_maddubs_epi16(ones_8, sy_1);
            const __m128i sum32_0 = _mm_madd_epi16(sum16_0, ones_16);
            const __m128i sum32_1 = _mm_madd_epi16(sum16_1, ones_16);
            const __m256 q = _mm256_cvtepi32_ps(MM256_SET_M128I(sum32_1, sum32_0));
            acc_block = _mm256_add_ps(acc_block, _mm256_mul_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y_ptr[(K)].d)), q));
        }
#undef Q1_AVX_BLOCK

        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_set1_ps(d0), acc_block));
    }

    *s = hsum_float_8(acc);
#elif defined(__SSSE3__)
    const __m128i ones_8 = _mm_set1_epi8(1);
    const __m128i ones_16 = _mm_set1_epi16(1);
    const __m128i zero = _mm_setzero_si128();
    __m128 acc_0 = _mm_setzero_ps();
    __m128 acc_1 = _mm_setzero_ps();
    __m128 acc_2 = _mm_setzero_ps();
    __m128 acc_3 = _mm_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        const __m128 d0 = _mm_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d));
        const block_q8_0 * GGML_RESTRICT y_ptr = &y[ib * 4];

#define Q1_SSSE3_BLOCK(QS_OFF, Y_IDX, ACC) \
        { \
            const __m128i bit_mask_0 = bytes_from_bits_16(&x[ib].qs[(QS_OFF) + 0]); \
            const __m128i bit_mask_1 = bytes_from_bits_16(&x[ib].qs[(QS_OFF) + 2]); \
            const __m128i qy_0 = _mm_loadu_si128((const __m128i *) &y_ptr[(Y_IDX)].qs[0]); \
            const __m128i qy_1 = _mm_loadu_si128((const __m128i *) &y_ptr[(Y_IDX)].qs[16]); \
            const __m128i sign_mask_0 = _mm_cmpeq_epi8(bit_mask_0, zero); \
            const __m128i sign_mask_1 = _mm_cmpeq_epi8(bit_mask_1, zero); \
            const __m128i sy_0 = _mm_sub_epi8(_mm_xor_si128(qy_0, sign_mask_0), sign_mask_0); \
            const __m128i sy_1 = _mm_sub_epi8(_mm_xor_si128(qy_1, sign_mask_1), sign_mask_1); \
            const __m128i sum_0 = _mm_madd_epi16(_mm_maddubs_epi16(ones_8, sy_0), ones_16); \
            const __m128i sum_1 = _mm_madd_epi16(_mm_maddubs_epi16(ones_8, sy_1), ones_16); \
            const __m128 q = _mm_cvtepi32_ps(_mm_add_epi32(sum_0, sum_1)); \
            (ACC) = _mm_add_ps((ACC), _mm_mul_ps(_mm_mul_ps(d0, _mm_set1_ps(GGML_CPU_FP16_TO_FP32(y_ptr[(Y_IDX)].d))), q)); \
        }
        Q1_SSSE3_BLOCK(0,  0, acc_0)
        Q1_SSSE3_BLOCK(4,  1, acc_1)
        Q1_SSSE3_BLOCK(8,  2, acc_2)
        Q1_SSSE3_BLOCK(12, 3, acc_3)
#undef Q1_SSSE3_BLOCK
    }

    *s = hsum_float_4x4(acc_0, acc_1, acc_2, acc_3);
#else
    UNUSED(nb);
    UNUSED(x);
    UNUSED(y);
    ggml_vec_dot_q1_0_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
// Unpack all 64 2-bit weights of one Q2_0 block (16 bytes) into 64 unsigned bytes in [0..3]:
// lower 256-bit lane = weights 0..31 (y[0]), upper 256-bit lane = weights 32..63 (y[1]).
static inline __m512i q2_0_unpack_64_avx512(const uint8_t * qs) {
    __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) qs));
    v = _mm512_or_si512(v, _mm512_slli_epi32(v, 12));
    v = _mm512_or_si512(v, _mm512_slli_epi32(v,  6));
    return _mm512_and_si512(v, _mm512_set1_epi32(0x03030303));
}

static inline __m512 q2_0_acc_block_avx512(const block_q2_0 * x, const block_q8_0 * y, __m512 acc, __m512i zero512, __m512i ones512) {
    const float   dx = GGML_CPU_FP16_TO_FP32(x->d); // preserves signed FP16 scale d
    const __m512i v  = q2_0_unpack_64_avx512(x->qs);
    const __m512i qy = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y[0].qs)),
            _mm256_loadu_si256((const __m256i *) y[1].qs), 1);
    const __m512i p  = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, v, qy), _mm512_dpbusd_epi32(zero512, ones512, qy));
    const __m512  sc = mc_insertf32x8_hi(
            _mm512_castps256_ps512(_mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(y[0].d))),
            _mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(y[1].d)));
    return _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(p), acc);
}
#elif defined(__AVX2__) || defined(__AVX512F__)
// four consecutive Q2_0 weights per byte: byte b becomes b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3 (OR, never add: the overlapping copies only touch masked-off bits)
static inline __m256i q2_0_unpack_32_avx2(const uint8_t * qs) {
#if defined(__AVX512VBMI__) && defined(__AVX512VL__)
    const __m256i shifts = _mm256_setr_epi8(
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
            32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62);
    const __m256i bits = _mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i *) qs));
    return _mm256_and_si256(_mm256_multishift_epi64_epi8(shifts, bits), _mm256_set1_epi8(3));
#else
    __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) qs));
    v = _mm256_or_si256(v, _mm256_slli_epi32(v, 12));
    v = _mm256_or_si256(v, _mm256_slli_epi32(v,  6));
    return _mm256_and_si256(v, _mm256_set1_epi32(0x03030303));
#endif
}

// modchip: q2_0 x q8_0 for K <= 4 columns sharing the unpack of the weights. (v - 1) * y is taken as |v - 1| * sign(y, v - 1):
// one dot per 32 values instead of the dot and the sum of y (same int32 lanes). Blocks alternate between two accumulators
// (even and odd blocks), the same for 1 and K columns, so the results are bit-identical.
static inline __attribute__((always_inline)) void mc_vec_dot_q2_0_q8_0_blk(const block_q2_0 * GGML_RESTRICT x,
        const block_q8_0 * const * GGML_RESTRICT y, const int i, const int K, __m256 * GGML_RESTRICT acc) {
    const __m256i ones8 = _mm256_set1_epi8(1);
    const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
    for (int h = 0; h < 2; ++h) {
        const __m256i v  = q2_0_unpack_32_avx2(x[i].qs + 8 * h);
        const __m256i w  = _mm256_sub_epi8(v, ones8);
        const __m256i qa = _mm256_abs_epi8(w);
        for (int k = 0; k < K; ++k) {
            const __m256i yq = _mm256_loadu_si256((const __m256i *) y[k][2 * i + h].qs);
            // one column: v . y - 1 . y (fewer uops on the E-cores, which split 256-bit ops); more: |w| . sign(y, w)
            const __m256i sy = _mm256_sign_epi8(yq, w);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            const __m256i p = K == 1 ? _mm256_sub_epi32(_mm256_dpbusd_epi32(_mm256_setzero_si256(), v, yq), _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones8, yq))
                                     : _mm256_dpbusd_epi32(_mm256_setzero_si256(), qa, sy);
#elif defined(__AVXVNNI__)
            const __m256i p = K == 1 ? _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), v, yq), _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones8, yq))
                                     : _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), qa, sy);
#else
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(qa, sy), _mm256_set1_epi16(1));
#endif
            const __m256 d = _mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(y[k][2 * i + h].d));
#if defined(__FMA__)
            acc[k] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p), acc[k]);
#else
            acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(d, _mm256_cvtepi32_ps(p)));
#endif
        }
    }
}

static inline __attribute__((always_inline)) void mc_vec_dot_q2_0_q8_0_1xK(int n, float * GGML_RESTRICT s,
        const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    const int nb = n / QK2_0;
    const block_q2_0 * GGML_RESTRICT x = (const block_q2_0 *) vx;
    const block_q8_0 * y[4];
    const bool nt_pf = ggml_cpu_nt_stream_active;
    __m256 acc0[4], acc1[4];
    for (int k = 0; k < K; ++k) {
        y[k] = (const block_q8_0 *) vy[k];
        acc0[k] = _mm256_setzero_ps();
        acc1[k] = _mm256_setzero_ps();
    }
    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if (nt_pf && i + 6 < nb) {
            _mm_prefetch((const char *) &x[i + 6], _MM_HINT_NTA);
        }
        mc_vec_dot_q2_0_q8_0_blk(x, y, i,     K, acc0);
        mc_vec_dot_q2_0_q8_0_blk(x, y, i + 1, K, acc1);
    }
    if (i < nb) {
        mc_vec_dot_q2_0_q8_0_blk(x, y, i, K, acc0);
    }
    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(_mm256_add_ps(acc0[k], acc1[k]));
    }
}
#endif

void ggml_vec_dot_q2_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    assert(n % QK2_0 == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;
    const int nb = n / QK2_0;
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);
    const bool nt_pf = ggml_cpu_nt_stream_active;

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 1 < nb; i += 2) {
        if (nt_pf && i + 6 < nb) {
            _mm_prefetch((const char *) &x[i + 6], _MM_HINT_NTA);
        }
        acc0 = q2_0_acc_block_avx512(x + i + 0, y + 2*i + 0, acc0, zero512, ones512);
        acc1 = q2_0_acc_block_avx512(x + i + 1, y + 2*i + 2, acc1, zero512, ones512);
    }
    if (i < nb) {
        acc0 = q2_0_acc_block_avx512(x + i, y + 2*i, acc0, zero512, ones512);
    }

    *s = hsum_float_16(_mm512_add_ps(acc0, acc1));
#elif defined(__AVX2__)
    assert(n % QK2_0 == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const void * vys[1] = { vy };
    mc_vec_dot_q2_0_q8_0_1xK(n, s, vx, vys, 1);
#else
    ggml_vec_dot_q2_0_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q4_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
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

#if defined(__AVXVNNI__) && defined(__AVX2__) && defined(__F16C__) && defined(__FMA__) && !defined(__AVX512F__)
    const bool nt_pf = ggml_cpu_nt_stream_active;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m256i v8 = _mm256_set1_epi8(8);
    const __m256i vzero = _mm256_setzero_si256();

    for (; ib + 1 < nb; ib += 2) {
        if (nt_pf && ib + 8 < nb) {
            _mm_prefetch((const char *)&x[ib + 8], _MM_HINT_NTA);
        }
        const __m256 d0 = _mm256_set1_ps(_cvtsh_ss(x[ib + 0].d) * _cvtsh_ss(y[ib + 0].d));
        const __m256 d1 = _mm256_set1_ps(_cvtsh_ss(x[ib + 1].d) * _cvtsh_ss(y[ib + 1].d));

        const __m256i qx0 = bytes_from_nibbles_32(x[ib + 0].qs);
        const __m256i qx1 = bytes_from_nibbles_32(x[ib + 1].qs);
        const __m256i qy0 = _mm256_loadu_si256((const __m256i *) y[ib + 0].qs);
        const __m256i qy1 = _mm256_loadu_si256((const __m256i *) y[ib + 1].qs);

        const __m256i p0 = _mm256_dpbusd_avx_epi32(vzero, qx0, qy0);
        const __m256i s0 = _mm256_dpbusd_avx_epi32(vzero, v8,  qy0);
        const __m256i p1 = _mm256_dpbusd_avx_epi32(vzero, qx1, qy1);
        const __m256i s1 = _mm256_dpbusd_avx_epi32(vzero, v8,  qy1);

        acc0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(_mm256_sub_epi32(p0, s0)), acc0);
        acc1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(_mm256_sub_epi32(p1, s1)), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; ib < nb; ++ib) {
        const __m256 d = _mm256_set1_ps(_cvtsh_ss(x[ib].d) * _cvtsh_ss(y[ib].d));
        const __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        const __m256i qy = _mm256_loadu_si256((const __m256i *) y[ib].qs);
        const __m256i p = _mm256_dpbusd_avx_epi32(vzero, qx, qy);
        const __m256i s_bias = _mm256_dpbusd_avx_epi32(vzero, v8, qy);
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(_mm256_sub_epi32(p, s_bias)), acc);
    }
    sumf = hsum_float_8(acc);
#elif defined(__AVX2__)
    const bool nt_pf = ggml_cpu_nt_stream_active;
    // Initialize accumulator with zeros
    __m256 acc = _mm256_setzero_ps();

    // Main loop
    for (; ib < nb; ++ib) {
#if defined(__AVX2__) || defined(__AVX512F__)
        // RouteCrack Non-Temporal prefetch: protect L3 KV cache from weight streaming pollution
        if (nt_pf && ib + 4 < nb) {
            _mm_prefetch((const char *)&x[ib + 4], _MM_HINT_NTA);
        }
#endif
        /* Compute combined scale for the block */
        const __m256 d = _mm256_set1_ps( GGML_CPU_FP16_TO_FP32(x[ib].d) * GGML_CPU_FP16_TO_FP32(y[ib].d) );

        __m256i qx = bytes_from_nibbles_32(x[ib].qs);

        // Now we have a vector with bytes in [ 0 .. 15 ] interval. Offset them into [ -8 .. +7 ] interval.
        const __m256i off = _mm256_set1_epi8( 8 );
        qx = _mm256_sub_epi8( qx, off );

        __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);

        const __m256 q = mul_sum_i8_pairs_float(qx, qy);

        /* Multiply q with scale and accumulate */
        acc = _mm256_fmadd_ps( d, q, acc );
    }

    sumf = hsum_float_8(acc);
#elif defined(__AVX__)
    __m256 accum = _mm256_setzero_ps();
    for (; ib + 1 < nb; ib += 2) {
        const __m128i q4bits_1 = _mm_loadu_si128((const __m128i *)x[ib + 0].qs);
        const __m128i q4bits_2 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);
        const __m128i q8b_1_0 = _mm_loadu_si128((const __m128i *)y[ib + 0].qs);
        const __m128i q8b_1_1 = _mm_loadu_si128((const __m128i *)y[ib + 0].qs + 1);
        const __m128i q8b_2_0 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs);
        const __m128i q8b_2_1 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs + 1);

        const __m128i q4b_1_0 = _mm_sub_epi8(_mm_and_si128(_mm_set1_epi8(15), q4bits_1), _mm_set1_epi8(8));
        const __m128i q4b_1_1 = _mm_sub_epi8(_mm_and_si128(_mm_set1_epi8(15), _mm_srli_epi16(q4bits_1, 4)), _mm_set1_epi8(8));
        const __m128i q4b_2_0 = _mm_sub_epi8(_mm_and_si128(_mm_set1_epi8(15), q4bits_2), _mm_set1_epi8(8));
        const __m128i q4b_2_1 = _mm_sub_epi8(_mm_and_si128(_mm_set1_epi8(15), _mm_srli_epi16(q4bits_2, 4)), _mm_set1_epi8(8));

        const __m128i p16_1_0 = mul_add_epi8_sse(q4b_1_0, q8b_1_0);
        const __m128i p16_1_1 = mul_add_epi8_sse(q4b_1_1, q8b_1_1);
        const __m128i p16_2_0 = mul_add_epi8_sse(q4b_2_0, q8b_2_0);
        const __m128i p16_2_1 = mul_add_epi8_sse(q4b_2_1, q8b_2_1);
        const __m128i p_1 = _mm_add_epi16(p16_1_0, p16_1_1);
        const __m128i p_2 = _mm_add_epi16(p16_2_0, p16_2_1);
        const __m256 p =  sum_i16_pairs_float(p_2, p_1);

        const __m256 deltas = quad_fp16_delta_float(x[ib].d, y[ib].d, x[ib + 1].d, y[ib + 1].d);
        accum = _mm256_add_ps(_mm256_mul_ps(deltas, p), accum);
    }

    sumf = hsum_float_8(accum);
#elif defined(__SSSE3__)
    // set constants
    const __m128i lowMask = _mm_set1_epi8(0xF);
    const __m128i off = _mm_set1_epi8(8);

    // Initialize accumulator with zeros
    __m128 acc_0 = _mm_setzero_ps();
    __m128 acc_1 = _mm_setzero_ps();
    __m128 acc_2 = _mm_setzero_ps();
    __m128 acc_3 = _mm_setzero_ps();

    for (; ib + 1 < nb; ib += 2) {
        _mm_prefetch((const char *) (&x[ib] + sizeof(block_q4_0)), _MM_HINT_T0);
        _mm_prefetch((const char *) (&y[ib] + sizeof(block_q8_0)), _MM_HINT_T0);

        // Compute combined scale for the block 0 and 1
        const __m128 d_0_1 = _mm_set1_ps( GGML_CPU_FP16_TO_FP32(x[ib].d) * GGML_CPU_FP16_TO_FP32(y[ib].d) );

        const __m128i tmp_0_1 = _mm_loadu_si128((const __m128i *)x[ib].qs);

        __m128i bx_0 = _mm_and_si128(lowMask, tmp_0_1);
        __m128i by_0 = _mm_loadu_si128((const __m128i *)y[ib].qs);
        bx_0 = _mm_sub_epi8(bx_0, off);
        const __m128i i32_0 = mul_sum_i8_pairs(bx_0, by_0);

        __m128i bx_1 = _mm_and_si128(lowMask, _mm_srli_epi64(tmp_0_1, 4));
        __m128i by_1 = _mm_loadu_si128((const __m128i *)(y[ib].qs + 16));
        bx_1 = _mm_sub_epi8(bx_1, off);
        const __m128i i32_1 = mul_sum_i8_pairs(bx_1, by_1);

        _mm_prefetch((const char *) (&x[ib] + 2 * sizeof(block_q4_0)), _MM_HINT_T0);
        _mm_prefetch((const char *) (&y[ib] + 2 * sizeof(block_q8_0)), _MM_HINT_T0);

        // Compute combined scale for the block 2 and 3
        const __m128 d_2_3 = _mm_set1_ps( GGML_CPU_FP16_TO_FP32(x[ib + 1].d) * GGML_CPU_FP16_TO_FP32(y[ib + 1].d) );

        const __m128i tmp_2_3 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);

        __m128i bx_2 = _mm_and_si128(lowMask, tmp_2_3);
        __m128i by_2 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs);
        bx_2 = _mm_sub_epi8(bx_2, off);
        const __m128i i32_2 = mul_sum_i8_pairs(bx_2, by_2);

        __m128i bx_3 = _mm_and_si128(lowMask, _mm_srli_epi64(tmp_2_3, 4));
        __m128i by_3 = _mm_loadu_si128((const __m128i *)(y[ib + 1].qs + 16));
        bx_3 = _mm_sub_epi8(bx_3, off);
        const __m128i i32_3 = mul_sum_i8_pairs(bx_3, by_3);

        // Convert int32_t to float
        __m128 p0 = _mm_cvtepi32_ps(i32_0);
        __m128 p1 = _mm_cvtepi32_ps(i32_1);
        __m128 p2 = _mm_cvtepi32_ps(i32_2);
        __m128 p3 = _mm_cvtepi32_ps(i32_3);

        // Apply the scale
        __m128 p0_d = _mm_mul_ps( d_0_1, p0 );
        __m128 p1_d = _mm_mul_ps( d_0_1, p1 );
        __m128 p2_d = _mm_mul_ps( d_2_3, p2 );
        __m128 p3_d = _mm_mul_ps( d_2_3, p3 );

        // Acummulate
        acc_0 = _mm_add_ps(p0_d, acc_0);
        acc_1 = _mm_add_ps(p1_d, acc_1);
        acc_2 = _mm_add_ps(p2_d, acc_2);
        acc_3 = _mm_add_ps(p3_d, acc_3);
    }

    sumf = hsum_float_4x4(acc_0, acc_1, acc_2, acc_3);

#endif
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

void ggml_vec_dot_q4_1_q8_1(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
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

#if defined(__AVXVNNI__) && defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    float summs0 = 0.0f;
    float summs1 = 0.0f;
    const __m256i vzero = _mm256_setzero_si256();

    for (; ib + 1 < nb; ib += 2) {
        const __m256 d0d1_0 = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib + 0].d) * GGML_CPU_FP16_TO_FP32(y[ib + 0].d));
        const __m256 d0d1_1 = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib + 1].d) * GGML_CPU_FP16_TO_FP32(y[ib + 1].d));
        summs0 += GGML_CPU_FP16_TO_FP32(x[ib + 0].m) * GGML_CPU_FP16_TO_FP32(y[ib + 0].s);
        summs1 += GGML_CPU_FP16_TO_FP32(x[ib + 1].m) * GGML_CPU_FP16_TO_FP32(y[ib + 1].s);

        const __m256i qx0 = bytes_from_nibbles_32(x[ib + 0].qs);
        const __m256i qx1 = bytes_from_nibbles_32(x[ib + 1].qs);
        const __m256i qy0 = _mm256_loadu_si256((const __m256i *) y[ib + 0].qs);
        const __m256i qy1 = _mm256_loadu_si256((const __m256i *) y[ib + 1].qs);

        const __m256i p0 = _mm256_dpbusd_avx_epi32(vzero, qx0, qy0);
        const __m256i p1 = _mm256_dpbusd_avx_epi32(vzero, qx1, qy1);

        acc0 = _mm256_fmadd_ps(d0d1_0, _mm256_cvtepi32_ps(p0), acc0);
        acc1 = _mm256_fmadd_ps(d0d1_1, _mm256_cvtepi32_ps(p1), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    float summs = summs0 + summs1;
    for (; ib < nb; ++ib) {
        const __m256 d0d1 = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d) * GGML_CPU_FP16_TO_FP32(y[ib].d));
        summs += GGML_CPU_FP16_TO_FP32(x[ib].m) * GGML_CPU_FP16_TO_FP32(y[ib].s);
        const __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        const __m256i qy = _mm256_loadu_si256((const __m256i *) y[ib].qs);
        acc = _mm256_fmadd_ps(d0d1, _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(vzero, qx, qy)), acc);
    }
    *s = hsum_float_8(acc) + summs;
#elif defined(__AVX2__) || defined(__AVX__)
    // Initialize accumulator with zeros
    __m256 acc = _mm256_setzero_ps();

    float summs = 0;

    // Main loop
    for (; ib < nb; ++ib) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[ib].d);
        const float d1 = GGML_CPU_FP16_TO_FP32(y[ib].d);

        summs += GGML_CPU_FP16_TO_FP32(x[ib].m) * GGML_CPU_FP16_TO_FP32(y[ib].s);

        const __m256 d0v = _mm256_set1_ps( d0 );
        const __m256 d1v = _mm256_set1_ps( d1 );

        // Compute combined scales
        const __m256 d0d1 = _mm256_mul_ps( d0v, d1v );

        // Load 16 bytes, and unpack 4 bit fields into bytes, making 32 bytes
        const __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        const __m256i qy = _mm256_loadu_si256( (const __m256i *)y[ib].qs );

        const __m256 xy = mul_sum_us8_pairs_float(qx, qy);

        // Accumulate d0*d1*x*y
#if defined(__AVX2__)
        acc = _mm256_fmadd_ps( d0d1, xy, acc );
#else
        acc = _mm256_add_ps( _mm256_mul_ps( d0d1, xy ), acc );
#endif
    }

    *s = hsum_float_8(acc) + summs;
#else
    UNUSED(nb);
    UNUSED(x);
    UNUSED(y);
    UNUSED(ib);
    ggml_vec_dot_q4_1_q8_1_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_mxfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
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

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const bool nt_pf = ggml_cpu_nt_stream_active;
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_fp4), _mm_set1_epi8(16));
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);
    const __m512i m4b512 = _mm512_set1_epi8(0x0f);
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i bias512 = _mm512_set1_epi8(16);
    __m512 accum512 = _mm512_setzero_ps();

    for (; ib + 1 < nb; ib += 2) {
        if (nt_pf && ib + 16 < nb) {
            _mm_prefetch((const char *) &x[ib + 16], _MM_HINT_NTA);
        }
        const __m128i q4_0 = _mm_loadu_si128((const __m128i *) x[ib + 0].qs);
        const __m128i q4_1 = _mm_loadu_si128((const __m128i *) x[ib + 1].qs);
        const __m256i nib0 = MM256_SET_M128I(_mm_srli_epi16(q4_0, 4), q4_0);
        const __m256i nib1 = MM256_SET_M128I(_mm_srli_epi16(q4_1, 4), q4_1);
        const __m512i nib01 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(nib0), nib1, 1), m4b512);
        const __m512i u01   = _mm512_shuffle_epi8(lut512, nib01);
        const __m512i qy01  = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y[ib + 0].qs)),
                _mm256_loadu_si256((const __m256i *) y[ib + 1].qs), 1);
        const __m512i p01   = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, u01, qy01), _mm512_dpbusd_epi32(zero512, bias512, qy01));
        const __m512  sc01  = mc_insertf32x8_hi(
                _mm512_castps256_ps512(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib + 0].d) * GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 0].e))),
                _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib + 1].d) * GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 1].e)));
        accum512 = _mm512_fmadd_ps(sc01, _mm512_cvtepi32_ps(p01), accum512);
    }

    sumf = hsum_float_16(accum512);
#elif defined(__AVXVNNI__) && defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
    const bool nt_pf = ggml_cpu_nt_stream_active;
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_fp4), _mm_set1_epi8(16));
    const __m256i lut256 = _mm256_set_m128i(lut128, lut128);
    const __m256i bias16 = _mm256_set1_epi8(16);
    const __m256i zero256 = _mm256_setzero_si256();
    const __m128i m4b128 = _mm_set1_epi8(0x0f);

    __m256 accum0 = _mm256_setzero_ps();
    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();
    __m256 accum3 = _mm256_setzero_ps();

    for (; ib + 3 < nb; ib += 4) {
        if (nt_pf && ib + 16 < nb) {
            _mm_prefetch((const char *) &x[ib + 16], _MM_HINT_NTA);
        }
        const __m128i q0 = _mm_loadu_si128((const __m128i *) x[ib + 0].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *) x[ib + 1].qs);
        const __m128i q2 = _mm_loadu_si128((const __m128i *) x[ib + 2].qs);
        const __m128i q3 = _mm_loadu_si128((const __m128i *) x[ib + 3].qs);
        const __m256i u0 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q0, 4), m4b128), _mm_and_si128(q0, m4b128)));
        const __m256i u1 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q1, 4), m4b128), _mm_and_si128(q1, m4b128)));
        const __m256i u2 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q2, 4), m4b128), _mm_and_si128(q2, m4b128)));
        const __m256i u3 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q3, 4), m4b128), _mm_and_si128(q3, m4b128)));
        const __m256i q8_0 = _mm256_loadu_si256((const __m256i *) y[ib + 0].qs);
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) y[ib + 1].qs);
        const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) y[ib + 2].qs);
        const __m256i q8_3 = _mm256_loadu_si256((const __m256i *) y[ib + 3].qs);
        const __m256i p0 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, u0, q8_0), _mm256_dpbusd_avx_epi32(zero256, bias16, q8_0));
        const __m256i p1 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, u1, q8_1), _mm256_dpbusd_avx_epi32(zero256, bias16, q8_1));
        const __m256i p2 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, u2, q8_2), _mm256_dpbusd_avx_epi32(zero256, bias16, q8_2));
        const __m256i p3 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, u3, q8_3), _mm256_dpbusd_avx_epi32(zero256, bias16, q8_3));
        accum0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(y[ib + 0].d) * GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 0].e)), _mm256_cvtepi32_ps(p0), accum0);
        accum1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(y[ib + 1].d) * GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 1].e)), _mm256_cvtepi32_ps(p1), accum1);
        accum2 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(y[ib + 2].d) * GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 2].e)), _mm256_cvtepi32_ps(p2), accum2);
        accum3 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(y[ib + 3].d) * GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 3].e)), _mm256_cvtepi32_ps(p3), accum3);
    }
    for (; ib < nb; ++ib) {
        const __m128i q0 = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m256i u0 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q0, 4), m4b128), _mm_and_si128(q0, m4b128)));
        const __m256i q8_0 = _mm256_loadu_si256((const __m256i *) y[ib].qs);
        const __m256i p0 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, u0, q8_0), _mm256_dpbusd_avx_epi32(zero256, bias16, q8_0));
        accum0 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(y[ib].d) * GGML_CPU_E8M0_TO_FP32_HALF(x[ib].e)), _mm256_cvtepi32_ps(p0), accum0);
    }

    sumf = hsum_float_8(_mm256_add_ps(_mm256_add_ps(accum0, accum1), _mm256_add_ps(accum2, accum3)));
#elif defined __AVX2__
    const bool nt_pf = ggml_cpu_nt_stream_active;

    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_fp4);
    const __m128i m4b  = _mm_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();

    for (; ib + 1 < nb; ib += 2) {
        if (ib + 6 < nb) {
            if (nt_pf) {
                _mm_prefetch((const char *)&x[ib + 6], _MM_HINT_NTA);
            }
            _mm_prefetch((const char *)&y[ib + 6], _MM_HINT_T0);
        }
        const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*)x[ib + 0].qs);
        const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*)x[ib + 1].qs);
        const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *)y[ib + 0].qs);
        const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *)y[ib + 1].qs);
        const __m256i q4b_1 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                              _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
        const __m256i q4b_2 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                              _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
        const __m256i p16_1 = mul_add_epi8(q4b_1, q8b_1);
        const __m256i p16_2 = mul_add_epi8(q4b_2, q8b_2);
        const __m256i p_1 = _mm256_madd_epi16(p16_1, mone);
        const __m256i p_2 = _mm256_madd_epi16(p16_2, mone);
        const __m256 scale0 = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib + 0].d)*GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 0].e));
        const __m256 scale1 = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib + 1].d)*GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 1].e));
        accum1 = _mm256_fmadd_ps(scale0, _mm256_cvtepi32_ps(p_1), accum1);
        accum2 = _mm256_fmadd_ps(scale1, _mm256_cvtepi32_ps(p_2), accum2);
    }

    sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));

#elif defined __AVX__
    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_fp4);
    const __m128i m4b  = _mm_set1_epi8(0x0f);

    __m256 accum = _mm256_setzero_ps();
    for (; ib + 1 < nb; ib += 2) {
        const __m128i q4bits_1 = _mm_loadu_si128((const __m128i *)x[ib + 0].qs);
        const __m128i q4bits_2 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);
        const __m128i q8b_1_0 = _mm_loadu_si128((const __m128i *)y[ib + 0].qs);
        const __m128i q8b_1_1 = _mm_loadu_si128((const __m128i *)y[ib + 0].qs + 1);
        const __m128i q8b_2_0 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs);
        const __m128i q8b_2_1 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs + 1);

        const __m128i q4b_1_0 = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b));
        const __m128i q4b_1_1 = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b));
        const __m128i q4b_2_0 = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b));
        const __m128i q4b_2_1 = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b));

        const __m256 p = mul_sum_i8_quad_float(q4b_1_0, q4b_1_1, q4b_2_0, q4b_2_1, q8b_1_0, q8b_1_1, q8b_2_0, q8b_2_1);
        const __m256 deltas = quad_mx_delta_float(x[ib].e, y[ib].d, x[ib + 1].e, y[ib + 1].d);
        accum = _mm256_add_ps(_mm256_mul_ps(deltas, p), accum);
    }

    sumf = hsum_float_8(accum);

#endif
    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_E8M0_TO_FP32_HALF(x[ib].e);
        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +          0] * kvalues_fp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * kvalues_fp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void ggml_vec_dot_nvfp4_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_NVFP4 == 0);

    const block_nvfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_NVFP4;
    int ib = 0;
    float sumf = 0;

#if defined(__AVXVNNI__) && defined(__AVX2__) && defined(__F16C__) && defined(__FMA__) && !defined(__AVX512F__)
    const __m128i lut128  = _mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_fp4), _mm_set1_epi8(16));
    const __m128i m4b     = _mm_set1_epi8(0x0f);
    const __m256i bias16  = _mm256_set1_epi8(16);
    const __m256i zero256 = _mm256_setzero_si256();

    __m256 accum = _mm256_setzero_ps();
    for (; ib < nb; ++ib) {
        const __m128i q4bits_01 = _mm_loadu_si128((const __m128i *) (x[ib].qs + 0));
        const __m128i q4bits_23 = _mm_loadu_si128((const __m128i *) (x[ib].qs + 16));

        const __m256i q8_01 = _mm256_loadu_si256((const __m256i *) y[2 * ib + 0].qs);
        const __m256i q8_23 = _mm256_loadu_si256((const __m256i *) y[2 * ib + 1].qs);

        const __m128i u01_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(q4bits_01, m4b));
        const __m128i u01_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4bits_01, 4), m4b));
        const __m128i u23_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(q4bits_23, m4b));
        const __m128i u23_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4bits_23, 4), m4b));

        const __m256i u_01 = MM256_SET_M128I(_mm_unpackhi_epi64(u01_lo, u01_hi), _mm_unpacklo_epi64(u01_lo, u01_hi));
        const __m256i u_23 = MM256_SET_M128I(_mm_unpackhi_epi64(u23_lo, u23_hi), _mm_unpacklo_epi64(u23_lo, u23_hi));

        const __m256i p_1 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, u_01, q8_01), _mm256_dpbusd_avx_epi32(zero256, bias16, q8_01));
        const __m256i p_2 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, u_23, q8_23), _mm256_dpbusd_avx_epi32(zero256, bias16, q8_23));

        const float dy0 = _cvtsh_ss(y[2 * ib + 0].d);
        const float dy1 = _cvtsh_ss(y[2 * ib + 1].d);

        const __m256 scales01 = _mm256_set_m128(
                _mm_set1_ps(GGML_CPU_UE4M3_TO_FP32(x[ib].d[1]) * dy0),
                _mm_set1_ps(GGML_CPU_UE4M3_TO_FP32(x[ib].d[0]) * dy0));
        const __m256 scales23 = _mm256_set_m128(
                _mm_set1_ps(GGML_CPU_UE4M3_TO_FP32(x[ib].d[3]) * dy1),
                _mm_set1_ps(GGML_CPU_UE4M3_TO_FP32(x[ib].d[2]) * dy1));

        accum = _mm256_fmadd_ps(scales01, _mm256_cvtepi32_ps(p_1), accum);
        accum = _mm256_fmadd_ps(scales23, _mm256_cvtepi32_ps(p_2), accum);
    }
    sumf = hsum_float_8(accum);

#elif defined(__AVX2__)

    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_fp4);
    const __m128i m4b  = _mm_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);

    __m256 accum = _mm256_setzero_ps();
    for(; ib < nb; ib++){

        const __m128i q4bits_01 = _mm_loadu_si128((const __m128i *)(x[ib].qs + 0));
        const __m128i q4bits_23 = _mm_loadu_si128((const __m128i *)(x[ib].qs + 16));

        const __m256i q8_01 = _mm256_loadu_si256((const __m256i *)y[2*ib + 0].qs);
        const __m256i q8_23 = _mm256_loadu_si256((const __m256i *)y[2*ib + 1].qs);

        const __m128i q4_01_lo = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_01, m4b));
        const __m128i q4_01_hi = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_01, 4), m4b));
        const __m128i q4_23_lo = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_23, m4b));
        const __m128i q4_23_hi = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_23, 4), m4b));

        //reordering
        const __m256i q4_01 = MM256_SET_M128I(_mm_unpackhi_epi64(q4_01_lo,q4_01_hi), _mm_unpacklo_epi64(q4_01_lo,q4_01_hi));
        const __m256i q4_23 = MM256_SET_M128I(_mm_unpackhi_epi64(q4_23_lo,q4_23_hi),_mm_unpacklo_epi64(q4_23_lo,q4_23_hi));

        const __m256i p01 = mul_add_epi8(q4_01,q8_01);
        const __m256i p_1 = _mm256_madd_epi16(p01, mone);

        const __m256i p23 = mul_add_epi8(q4_23,q8_23);
        const __m256i p_2 = _mm256_madd_epi16(p23, mone);

        const float dy0 = GGML_CPU_FP16_TO_FP32(y[2*ib].d);
        const float dy1 = GGML_CPU_FP16_TO_FP32(y[2*ib+1].d);

        const float s0 = GGML_CPU_UE4M3_TO_FP32(x[ib].d[0]) * dy0;
        const float s1 = GGML_CPU_UE4M3_TO_FP32(x[ib].d[1]) * dy0;
        const float s2 = GGML_CPU_UE4M3_TO_FP32(x[ib].d[2]) * dy1;
        const float s3 = GGML_CPU_UE4M3_TO_FP32(x[ib].d[3]) * dy1;

        const __m256 scales01 = _mm256_set_m128(_mm_set1_ps(s1), _mm_set1_ps(s0));
        const __m256 scales23 = _mm256_set_m128(_mm_set1_ps(s3), _mm_set1_ps(s2));

        accum = _mm256_fmadd_ps(scales01, _mm256_cvtepi32_ps(p_1), accum);
        accum = _mm256_fmadd_ps(scales23, _mm256_cvtepi32_ps(p_2), accum);
    }
    sumf = hsum_float_8(accum);

#elif defined(__AVX__)

    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_fp4);
    const __m128i m4b  = _mm_set1_epi8(0x0f);

    __m256 accum = _mm256_setzero_ps();
    for(; ib < nb; ib++){

        const __m128i q4bits_01 = _mm_loadu_si128((const __m128i *)(x[ib].qs + 0));
        const __m128i q4bits_23 = _mm_loadu_si128((const __m128i *)(x[ib].qs + 16));

        const __m128i q8_0 = _mm_loadu_si128((const __m128i *)(y[2*ib + 0].qs + 0));
        const __m128i q8_1 = _mm_loadu_si128((const __m128i *)(y[2*ib + 0].qs + 16));
        const __m128i q8_2 = _mm_loadu_si128((const __m128i *)(y[2*ib + 1].qs + 0));
        const __m128i q8_3 = _mm_loadu_si128((const __m128i *)(y[2*ib + 1].qs + 16));

        const __m128i q4_01_lo = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_01, m4b));
        const __m128i q4_01_hi = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_01, 4), m4b));
        const __m128i q4_23_lo = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_23, m4b));
        const __m128i q4_23_hi = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_23, 4), m4b));

        const __m128i q4_0 = _mm_unpacklo_epi64(q4_01_lo, q4_01_hi);
        const __m128i q4_1 = _mm_unpackhi_epi64(q4_01_lo, q4_01_hi);
        const __m128i q4_2 = _mm_unpacklo_epi64(q4_23_lo, q4_23_hi);
        const __m128i q4_3 = _mm_unpackhi_epi64(q4_23_lo, q4_23_hi);

        const __m128i p0_i32 = mul_sum_i8_pairs(q4_0, q8_0);
        const __m128i p1_i32 = mul_sum_i8_pairs(q4_1, q8_1);
        const __m128i p2_i32 = mul_sum_i8_pairs(q4_2, q8_2);
        const __m128i p3_i32 = mul_sum_i8_pairs(q4_3, q8_3);

        const __m128 p0 = _mm_cvtepi32_ps(p0_i32);
        const __m128 p1 = _mm_cvtepi32_ps(p1_i32);
        const __m128 p2 = _mm_cvtepi32_ps(p2_i32);
        const __m128 p3 = _mm_cvtepi32_ps(p3_i32);

        const __m256 p01 = _mm256_set_m128(p1, p0);
        const __m256 p23 = _mm256_set_m128(p3, p2);

        const float dy0 = GGML_CPU_FP16_TO_FP32(y[2*ib].d);
        const float dy1 = GGML_CPU_FP16_TO_FP32(y[2*ib+1].d);

        const float s0 = GGML_CPU_UE4M3_TO_FP32(x[ib].d[0]) * dy0;
        const float s1 = GGML_CPU_UE4M3_TO_FP32(x[ib].d[1]) * dy0;
        const float s2 = GGML_CPU_UE4M3_TO_FP32(x[ib].d[2]) * dy1;
        const float s3 = GGML_CPU_UE4M3_TO_FP32(x[ib].d[3]) * dy1;

        const __m256 scales01 = _mm256_set_m128(_mm_set1_ps(s1), _mm_set1_ps(s0));
        const __m256 scales23 = _mm256_set_m128(_mm_set1_ps(s3), _mm_set1_ps(s2));

        accum = _mm256_add_ps(accum, _mm256_mul_ps(p01, scales01));
        accum = _mm256_add_ps(accum, _mm256_mul_ps(p23, scales23));
    }
    sumf = hsum_float_8(accum);

#endif

    for (;ib < nb; ++ib) {
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const float d = GGML_CPU_UE4M3_TO_FP32(x[ib].d[s_idx]);
            const int q8_block = s_idx / 2;
            const int q8_off   = (s_idx % 2) * QK_NVFP4_SUB;
            const float dy = GGML_CPU_FP16_TO_FP32(y[2*ib + q8_block].d);

            int sumi_lo = 0, sumi_hi = 0;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                const uint8_t qv = x[ib].qs[s_idx*(QK_NVFP4_SUB/2) + j];
                sumi_lo += y[2*ib + q8_block].qs[q8_off + j +               0] * kvalues_fp4[qv & 0xf];
                sumi_hi += y[2*ib + q8_block].qs[q8_off + j + QK_NVFP4_SUB/2] * kvalues_fp4[qv >>  4];
            }

            sumf += dy * d * (sumi_lo + sumi_hi);
        }
    }
    *s = sumf;
}

void ggml_vec_dot_f8_e4m3_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

#if (defined(__AVX512F__) && defined(__AVX512BW__)) || (defined(__AVX2__) && !defined(__AVX512F__))
    const ggml_fp8_e4m3_t * GGML_RESTRICT x = vx;
    const float * GGML_RESTRICT y = vy;

    float sumf = 0.0f;
    int32_t pos = 0;

#if defined(__AVX512F__)
    __m512 acc[4] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
    for (; pos + 64 <= n; pos += 64) {
        for (int32_t j = 0; j < 4; ++j) {
            const int32_t offset = pos + j*16;
            const __m128i codes  = _mm_loadu_si128((const __m128i *) (x + offset));
            const __m512  ax     = _mm512_i32gather_ps(_mm512_cvtepu8_epi32(codes), ggml_table_f32_f8_e4m3, sizeof(float));
            acc[j] = _mm512_fmadd_ps(ax, _mm512_loadu_ps(y + offset), acc[j]);
        }
    }
    sumf = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(acc[0], acc[2]), _mm512_add_ps(acc[1], acc[3])));
#else
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (; pos + 32 <= n; pos += 32) {
        for (int32_t j = 0; j < 4; ++j) {
            const int32_t offset = pos + j*8;
            const __m128i codes  = _mm_loadl_epi64((const __m128i *) (x + offset));
            const __m256  ax     = _mm256_i32gather_ps(ggml_table_f32_f8_e4m3, _mm256_cvtepu8_epi32(codes), sizeof(float));
            acc[j] = _mm256_fmadd_ps(ax, _mm256_loadu_ps(y + offset), acc[j]);
        }
    }
    sumf = hsum_float_8(_mm256_add_ps(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3])));
#endif

    for (; pos < n; ++pos) {
        sumf += ggml_table_f32_f8_e4m3[x[pos].bits] * y[pos];
    }
    *s = sumf;
#else
    ggml_vec_dot_f8_e4m3_f32_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q5_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    int ib = 0;

    assert(n % qk == 0);
    assert(qk == QK5_0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

#if defined(__AVX2__)
    const bool nt_pf = ggml_cpu_nt_stream_active;
    // Initialize accumulator with zeros
    __m256 acc = _mm256_setzero_ps();

    // Main loop
    for (; ib < nb; ++ib) {
#if defined(__AVX2__) || defined(__AVX512F__)
        // RouteCrack Non-Temporal prefetch: protect L3 KV cache from weight streaming pollution
        if (nt_pf && ib + 4 < nb) {
            _mm_prefetch((const char *)&x[ib + 4], _MM_HINT_NTA);
        }
#endif
        /* Compute combined scale for the block */
        const __m256 d = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d) * GGML_CPU_FP16_TO_FP32(y[ib].d));

        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = bytes_from_bits_32(x[ib].qh);
        bxhi = _mm256_andnot_si256(bxhi, _mm256_set1_epi8((char)0xF0));
        qx = _mm256_or_si256(qx, bxhi);

        __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);

        const __m256 q = mul_sum_i8_pairs_float(qx, qy);

        /* Multiply q with scale and accumulate */
        acc = _mm256_fmadd_ps(d, q, acc);
    }

    *s = hsum_float_8(acc);
#elif defined(__AVX__)
    // Initialize accumulator with zeros
    __m256 acc = _mm256_setzero_ps();
    __m128i mask = _mm_set1_epi8((char)0xF0);

    // Main loop
    for (; ib < nb; ++ib) {
#if defined(__AVX2__) || defined(__AVX512F__)
        // RouteCrack Non-Temporal prefetch: protect L3 KV cache from weight streaming pollution
        if (ggml_cpu_nt_stream_active && ib + 4 < nb) {
            _mm_prefetch((const char *)&x[ib + 4], _MM_HINT_NTA);
        }
#endif
        /* Compute combined scale for the block */
        const __m256 d = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d) * GGML_CPU_FP16_TO_FP32(y[ib].d));

        __m256i bx_0 = bytes_from_nibbles_32(x[ib].qs);
        const __m256i bxhi = bytes_from_bits_32(x[ib].qh);
        __m128i bxhil = _mm256_castsi256_si128(bxhi);
        __m128i bxhih = _mm256_extractf128_si256(bxhi, 1);
        bxhil = _mm_andnot_si128(bxhil, mask);
        bxhih = _mm_andnot_si128(bxhih, mask);
        __m128i bxl = _mm256_castsi256_si128(bx_0);
        __m128i bxh = _mm256_extractf128_si256(bx_0, 1);
        bxl = _mm_or_si128(bxl, bxhil);
        bxh = _mm_or_si128(bxh, bxhih);
        bx_0 = MM256_SET_M128I(bxh, bxl);

        const __m256i by_0 = _mm256_loadu_si256((const __m256i *)y[ib].qs);

        const __m256 q = mul_sum_i8_pairs_float(bx_0, by_0);

        /* Multiply q with scale and accumulate */
        acc = _mm256_add_ps(_mm256_mul_ps(d, q), acc);
    }

    *s = hsum_float_8(acc);
#else
    UNUSED(nb);
    UNUSED(ib);
    UNUSED(x);
    UNUSED(y);
    ggml_vec_dot_q5_0_q8_0_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q5_1_q8_1(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    int ib = 0;

    assert(n % qk == 0);
    assert(qk == QK5_1);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

#if defined(__AVX2__)
    // Initialize accumulator with zeros
    __m256 acc = _mm256_setzero_ps();

    float summs = 0.0f;

    // Main loop
    for (; ib < nb; ++ib) {
        const __m256 dx = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d));

        summs += GGML_CPU_FP16_TO_FP32(x[ib].m) * GGML_CPU_FP16_TO_FP32(y[ib].s);

        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = bytes_from_bits_32(x[ib].qh);
        bxhi = _mm256_and_si256(bxhi, _mm256_set1_epi8(0x10));
        qx = _mm256_or_si256(qx, bxhi);

        const __m256 dy = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib].d));
        const __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);

        const __m256 q = mul_sum_us8_pairs_float(qx, qy);

        acc = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc);
    }

    *s = hsum_float_8(acc) + summs;
#elif defined(__AVX__)
    // Initialize accumulator with zeros
    __m256 acc = _mm256_setzero_ps();
    __m128i mask = _mm_set1_epi8(0x10);

    float summs = 0.0f;

    // Main loop
    for (; ib < nb; ++ib) {
        const __m256 dx = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d));

        summs += GGML_CPU_FP16_TO_FP32(x[ib].m) * GGML_CPU_FP16_TO_FP32(y[ib].s);

        __m256i bx_0 = bytes_from_nibbles_32(x[ib].qs);
        const __m256i bxhi = bytes_from_bits_32(x[ib].qh);
        __m128i bxhil = _mm256_castsi256_si128(bxhi);
        __m128i bxhih = _mm256_extractf128_si256(bxhi, 1);
        bxhil = _mm_and_si128(bxhil, mask);
        bxhih = _mm_and_si128(bxhih, mask);
        __m128i bxl = _mm256_castsi256_si128(bx_0);
        __m128i bxh = _mm256_extractf128_si256(bx_0, 1);
        bxl = _mm_or_si128(bxl, bxhil);
        bxh = _mm_or_si128(bxh, bxhih);
        bx_0 = MM256_SET_M128I(bxh, bxl);

        const __m256 dy = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib].d));
        const __m256i by_0 = _mm256_loadu_si256((const __m256i *)y[ib].qs);

        const __m256 q = mul_sum_us8_pairs_float(bx_0, by_0);

        acc = _mm256_add_ps(_mm256_mul_ps(q, _mm256_mul_ps(dx, dy)), acc);
    }

    *s = hsum_float_8(acc) + summs;
#else
    UNUSED(nb);
    UNUSED(ib);
    UNUSED(x);
    UNUSED(y);
    ggml_vec_dot_q5_1_q8_1_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q8_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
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

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m512i zero512    = _mm512_setzero_si512();
    const __m512i bias128_512 = _mm512_set1_epi8((char) 0x80);
    const bool nt_pf = ggml_cpu_nt_stream_active;
    __m512 acc512 = _mm512_setzero_ps();

    for (; ib + 1 < nb; ib += 2) {
        if (nt_pf && ib + 12 < nb) {
            _mm_prefetch((const char *) &x[ib + 12], _MM_HINT_NTA);
        }
        const __m512i qx01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[ib + 0].qs)),
                _mm256_loadu_si256((const __m256i *) x[ib + 1].qs), 1);
        const __m512i qy01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y[ib + 0].qs)),
                _mm256_loadu_si256((const __m256i *) y[ib + 1].qs), 1);
        const __m512i u01  = _mm512_xor_si512(qx01, bias128_512);
        const __m512i p01  = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, u01, qy01), _mm512_dpbusd_epi32(zero512, bias128_512, qy01));
        const __m512  sc01 = mc_insertf32x8_hi(
                _mm512_castps256_ps512(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib + 0].d) * GGML_CPU_FP16_TO_FP32(y[ib + 0].d))),
                _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib + 1].d) * GGML_CPU_FP16_TO_FP32(y[ib + 1].d)));
        acc512 = _mm512_fmadd_ps(sc01, _mm512_cvtepi32_ps(p01), acc512);
    }

    sumf = hsum_float_16(acc512);
#elif defined(__AVX2__)
    // Initialize accumulator with zeros
    __m256 acc = _mm256_setzero_ps();
    const bool nt_pf = ggml_cpu_nt_stream_active;

    // Main loop
    for (; ib < nb; ++ib) {
        if (nt_pf && ib + 4 < nb) {
            _mm_prefetch((const char *) &x[ib + 4], _MM_HINT_NTA);
        }
        // Compute combined scale for the block
        const __m256 d = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib].d) * GGML_CPU_FP16_TO_FP32(y[ib].d));
        __m256i qx = _mm256_loadu_si256((const __m256i *)x[ib].qs);
        __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);

        const __m256 q = mul_sum_i8_pairs_float(qx, qy);

        // Multiply q with scale and accumulate
        acc = _mm256_fmadd_ps( d, q, acc );
    }

    sumf = hsum_float_8(acc);
#elif defined(__AVX__)
    __m256 accum = _mm256_setzero_ps();

    for (; ib + 1 < nb; ib += 2) {
        const __m128i qx_1_0 = _mm_loadu_si128((const __m128i *)x[ib].qs);
        const __m128i qx_1_1 = _mm_loadu_si128((const __m128i *)x[ib].qs + 1);
        const __m128i qx_2_0 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);
        const __m128i qx_2_1 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs + 1);
        const __m128i qy_1_0 = _mm_loadu_si128((const __m128i *)y[ib].qs);
        const __m128i qy_1_1 = _mm_loadu_si128((const __m128i *)y[ib].qs + 1);
        const __m128i qy_2_0 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs);
        const __m128i qy_2_1 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs + 1);

        const __m256 p = mul_sum_i8_quad_float(qx_1_0, qx_1_1, qx_2_0, qx_2_1, qy_1_0, qy_1_1, qy_2_0, qy_2_1);
        const __m256 deltas = quad_fp16_delta_float(x[ib].d, y[ib].d, x[ib + 1].d, y[ib + 1].d);
        accum = _mm256_add_ps(_mm256_mul_ps(deltas, p), accum);
    }

    sumf = hsum_float_8(accum);
#endif
    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}

void ggml_vec_dot_tq1_0_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq1_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__AVX2__)
    __m256 sumf = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        // 16-bit sums
        __m256i sumi0 = _mm256_setzero_si256();
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();

        // first 32 bytes of 5 elements
        {
            __m256i qx0 = _mm256_loadu_si256((const __m256i *) (x[i].qs));
            // 8-bit multiplies with shifts, masks and adds
            __m256i qx1 = _mm256_add_epi8(qx0, _mm256_add_epi8(qx0, qx0)); // 1 * 3
            __m256i qx2 = _mm256_add_epi8(_mm256_and_si256(_mm256_slli_epi16(qx0, 3), _mm256_set1_epi8(-8)), qx0); // 1 * 9
            __m256i qx3 = _mm256_add_epi8(_mm256_and_si256(_mm256_slli_epi16(qx1, 3), _mm256_set1_epi8(-8)), qx1); // 3 * 9
            __m256i qx4 = _mm256_add_epi8(_mm256_and_si256(_mm256_slli_epi16(qx2, 3), _mm256_set1_epi8(-8)), qx2); // 9 * 9

            // TODO: can _mm256_mulhi_epu16 be faster even if 16-bits?

            // Cancel the +1 from avg so that it behaves like a halving add
            qx0 = _mm256_subs_epu8(qx0, _mm256_set1_epi8(1));
            qx1 = _mm256_subs_epu8(qx1, _mm256_set1_epi8(1));
            qx2 = _mm256_subs_epu8(qx2, _mm256_set1_epi8(1));
            qx3 = _mm256_subs_epu8(qx3, _mm256_set1_epi8(1));
            qx4 = _mm256_subs_epu8(qx4, _mm256_set1_epi8(1));
            // Multiply by 3 and get the top 2 bits
            qx0 = _mm256_avg_epu8(qx0, _mm256_avg_epu8(qx0, _mm256_setzero_si256()));
            qx1 = _mm256_avg_epu8(qx1, _mm256_avg_epu8(qx1, _mm256_setzero_si256()));
            qx2 = _mm256_avg_epu8(qx2, _mm256_avg_epu8(qx2, _mm256_setzero_si256()));
            qx3 = _mm256_avg_epu8(qx3, _mm256_avg_epu8(qx3, _mm256_setzero_si256()));
            qx4 = _mm256_avg_epu8(qx4, _mm256_avg_epu8(qx4, _mm256_setzero_si256()));
            qx0 = _mm256_and_si256(_mm256_srli_epi16(qx0, 6), _mm256_set1_epi8(3));
            qx1 = _mm256_and_si256(_mm256_srli_epi16(qx1, 6), _mm256_set1_epi8(3));
            qx2 = _mm256_and_si256(_mm256_srli_epi16(qx2, 6), _mm256_set1_epi8(3));
            qx3 = _mm256_and_si256(_mm256_srli_epi16(qx3, 6), _mm256_set1_epi8(3));
            qx4 = _mm256_and_si256(_mm256_srli_epi16(qx4, 6), _mm256_set1_epi8(3));

            const __m256i qy0 = _mm256_loadu_si256((const __m256i *) (y[i].qs +   0));
            const __m256i qy1 = _mm256_loadu_si256((const __m256i *) (y[i].qs +  32));
            const __m256i qy2 = _mm256_loadu_si256((const __m256i *) (y[i].qs +  64));
            const __m256i qy3 = _mm256_loadu_si256((const __m256i *) (y[i].qs +  96));
            const __m256i qy4 = _mm256_loadu_si256((const __m256i *) (y[i].qs + 128));

            qx0 = _mm256_maddubs_epi16(qx0, qy0);
            qx1 = _mm256_maddubs_epi16(qx1, qy1);
            qx2 = _mm256_maddubs_epi16(qx2, qy2);
            qx3 = _mm256_maddubs_epi16(qx3, qy3);
            qx4 = _mm256_maddubs_epi16(qx4, qy4);

            sumi0 = _mm256_add_epi16(sumi0, _mm256_add_epi16(qx0, qx1));
            sumi1 = _mm256_add_epi16(sumi1, _mm256_add_epi16(qx2, qx3));
            sumi2 = _mm256_add_epi16(sumi2, qx4);
        }

        // last 16 bytes of 5-element, along with the 4 bytes of 4 elements
        {
            __m128i qx0 = _mm_loadu_si128((const __m128i *) (x[i].qs + 32));
            uint32_t qh;
            memcpy(&qh, x[i].qh, sizeof(qh)); // potentially unaligned
            __m256i qx5_l = _mm256_cvtepu8_epi16(_mm_set1_epi32(qh));
            __m128i qx1 = _mm_add_epi8(qx0, _mm_add_epi8(qx0, qx0)); // 1 * 3
            __m128i qx2 = _mm_add_epi8(_mm_and_si128(_mm_slli_epi16(qx0, 3), _mm_set1_epi8(-8)), qx0); // 1 * 9
            __m128i qx3 = _mm_add_epi8(_mm_and_si128(_mm_slli_epi16(qx1, 3), _mm_set1_epi8(-8)), qx1); // 3 * 9
            __m128i qx4 = _mm_add_epi8(_mm_and_si128(_mm_slli_epi16(qx2, 3), _mm_set1_epi8(-8)), qx2); // 9 * 9
            __m256i qx01 = MM256_SET_M128I(qx1, qx0);
            __m256i qx23 = MM256_SET_M128I(qx3, qx2);

            // avx2 does not have 8-bit multiplies, so 16-bit it is.
            qx5_l = _mm256_mullo_epi16(qx5_l, _mm256_set_epi16(27, 27, 27, 27, 9, 9, 9, 9, 3, 3, 3, 3, 1, 1, 1, 1));
            qx5_l = _mm256_and_si256(qx5_l, _mm256_set1_epi16(0xFF));
            __m128i qx5 = _mm_packus_epi16(_mm256_castsi256_si128(qx5_l), _mm256_extracti128_si256(qx5_l, 1));

            __m256i qx45 = MM256_SET_M128I(qx5, qx4);

            // Cancel the +1 from avg so that it behaves like a halving add
            qx01 = _mm256_subs_epu8(qx01, _mm256_set1_epi8(1));
            qx23 = _mm256_subs_epu8(qx23, _mm256_set1_epi8(1));
            qx45 = _mm256_subs_epu8(qx45, _mm256_set1_epi8(1));
            // Multiply by 3 and get the top 2 bits
            qx01 = _mm256_avg_epu8(qx01, _mm256_avg_epu8(qx01, _mm256_setzero_si256()));
            qx23 = _mm256_avg_epu8(qx23, _mm256_avg_epu8(qx23, _mm256_setzero_si256()));
            qx45 = _mm256_avg_epu8(qx45, _mm256_avg_epu8(qx45, _mm256_setzero_si256()));
            qx01 = _mm256_and_si256(_mm256_srli_epi16(qx01, 6), _mm256_set1_epi8(3));
            qx23 = _mm256_and_si256(_mm256_srli_epi16(qx23, 6), _mm256_set1_epi8(3));
            qx45 = _mm256_and_si256(_mm256_srli_epi16(qx45, 6), _mm256_set1_epi8(3));

            const __m256i qy01 = _mm256_loadu_si256((const __m256i *) (y[i].qs + 160));
            const __m256i qy23 = _mm256_loadu_si256((const __m256i *) (y[i].qs + 192));
            const __m256i qy45 = _mm256_loadu_si256((const __m256i *) (y[i].qs + 224));

            qx01 = _mm256_maddubs_epi16(qx01, qy01);
            qx23 = _mm256_maddubs_epi16(qx23, qy23);
            qx45 = _mm256_maddubs_epi16(qx45, qy45);

            sumi0 = _mm256_add_epi16(sumi0, qx01);
            sumi1 = _mm256_add_epi16(sumi1, qx23);
            sumi2 = _mm256_add_epi16(sumi2, qx45);
        }

        const __m256i ysum = _mm256_loadu_si256((const __m256i *) y[i].bsums);
        const __m256 d = _mm256_set1_ps(y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d));

        sumi0 = _mm256_sub_epi16(sumi0, ysum);
        sumi0 = _mm256_add_epi16(sumi0, _mm256_add_epi16(sumi1, sumi2));
        sumi0 = _mm256_madd_epi16(sumi0, _mm256_set1_epi16(1));

        sumf = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sumi0), d), sumf);
    }

    *s = hsum_float_8(sumf);

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_tq1_0_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_tq2_0_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq2_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__AVX2__)
    __m256 sumf = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        // 16-bit sums, because 256*127 still fits
        __m256i sumi0 = _mm256_setzero_si256();
        __m256i sumi1 = _mm256_setzero_si256();

        for (size_t j = 0; j < sizeof(x->qs); j += 32) {
            __m256i qx0 = _mm256_loadu_si256((const __m256i *) (x[i].qs + j));
            __m256i qx1 = _mm256_srli_epi16(qx0, 2);
            __m256i qx2 = _mm256_srli_epi16(qx0, 4);
            __m256i qx3 = _mm256_srli_epi16(qx0, 6);

            // 0, 1, 2 (should not be 3)
            qx0 = _mm256_and_si256(qx0, _mm256_set1_epi8(3));
            qx1 = _mm256_and_si256(qx1, _mm256_set1_epi8(3));
            qx2 = _mm256_and_si256(qx2, _mm256_set1_epi8(3));
            qx3 = _mm256_and_si256(qx3, _mm256_set1_epi8(3));

            const __m256i qy0 = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*4 +  0));
            const __m256i qy1 = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*4 + 32));
            const __m256i qy2 = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*4 + 64));
            const __m256i qy3 = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*4 + 96));

            qx0 = _mm256_maddubs_epi16(qx0, qy0);
            qx1 = _mm256_maddubs_epi16(qx1, qy1);
            qx2 = _mm256_maddubs_epi16(qx2, qy2);
            qx3 = _mm256_maddubs_epi16(qx3, qy3);

            sumi0 = _mm256_add_epi16(sumi0, _mm256_add_epi16(qx0, qx1));
            sumi1 = _mm256_add_epi16(sumi1, _mm256_add_epi16(qx2, qx3));
        }

        const __m256i ysum = _mm256_loadu_si256((const __m256i *) y[i].bsums);
        const __m256 d = _mm256_set1_ps(y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d));

        sumi0 = _mm256_add_epi16(sumi0, sumi1);
        sumi0 = _mm256_sub_epi16(sumi0, ysum);
        sumi0 = _mm256_madd_epi16(sumi0, _mm256_set1_epi16(1));

        sumf = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sumi0), d), sumf);
    }

    *s = hsum_float_8(sumf);

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_tq2_0_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
// modchip: q2_K x q8_K with one column through the 1xK kernel below (bit-identical, 4 vpdpwssd chains: ~7-10% faster
// in L2). q3_K keeps the kernel here (the 1xK one measured 7% slower on the E-cores). MODCHIP_KQ_VEC1=0: stock q2_K.
static inline __attribute__((always_inline)) void mc_vec_dot_q2_K_q8_K_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K);
static int mc_kq_vec1_state = -1;
static inline int mc_kq_vec1_enabled(void) {
    int v = mc_kq_vec1_state;
    if (v < 0) {
        const char * e = getenv("MODCHIP_KQ_VEC1");
        v = (e && e[0] != '\0') ? (atoi(e) != 0) : 1;
        mc_kq_vec1_state = v;
    }
    return v;
}
#endif

void ggml_vec_dot_q2_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
    if (mc_kq_vec1_enabled()) {
        const void * vys[1] = { vy };
        mc_vec_dot_q2_K_q8_K_1xK_avx2(n, s, vx, vys, 1);
        return;
    }
#endif

#if defined __AVX2__
    const bool nt_pf = ggml_cpu_nt_stream_active;

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);

    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
#if defined(__AVX2__) || defined(__AVX512F__)
        // RouteCrack Non-Temporal prefetch: protect L3 KV cache from Q6_K weight streaming
        if (nt_pf && i + 2 < nb) {
                _mm_prefetch((const char *)&x[i + 2] + 64, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 128, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 192, _MM_HINT_NTA);
        }
#endif

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const uint8_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
        const __m128i mins8 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        const __m256i mins = _mm256_cvtepi8_epi16(mins8);
        const __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i*)y[i].bsums));

        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&dmin), _mm256_cvtepi32_ps(prod), acc);

        const __m256i all_scales = _mm256_cvtepi8_epi16(scales8);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = {MM256_SET_M128I(l_scales, l_scales), MM256_SET_M128I(h_scales, h_scales)};

        __m256i sumi = _mm256_setzero_si256();

        for (int j = 0; j < QK_K/128; ++j) {

            const __m256i q2bits = _mm256_loadu_si256((const __m256i*)q2); q2 += 32;

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            const __m256i q2_0 = _mm256_and_si256(q2bits, m3);
            const __m256i q2_1 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
            const __m256i q2_2 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
            const __m256i q2_3 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);

            __m256i p0 = _mm256_maddubs_epi16(q2_0, q8_0);
            __m256i p1 = _mm256_maddubs_epi16(q2_1, q8_1);
            __m256i p2 = _mm256_maddubs_epi16(q2_2, q8_2);
            __m256i p3 = _mm256_maddubs_epi16(q2_3, q8_3);

            p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(0)), p0);
            p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(1)), p1);
            p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(2)), p2);
            p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(3)), p3);

            p0 = _mm256_add_epi32(p0, p1);
            p2 = _mm256_add_epi32(p2, p3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p2));
        }

        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);

    }

    *s = hsum_float_8(acc);

#elif defined __AVX__

    const __m128i m3 = _mm_set1_epi8(0x3);
    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m128i m2 = _mm_set1_epi8(0x2);

    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {

        const float dall = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const uint8_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        // load mins and scales from block_q2_K.scales[QK_K/16]
        const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m128i scales16 = _mm_and_si128(mins_and_scales, m4);
        const __m128i mins16 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        const __m128i mins_0 = _mm_cvtepi8_epi16(mins16);
        const __m128i mins_1 = _mm_cvtepi8_epi16(_mm_unpackhi_epi64(mins16, mins16));

        // summs = y[i].bsums * (x[i].scales >> 4) in 16bits*8*2 to 32bits*4*2
        const __m128i summs_0 = _mm_madd_epi16(mins_0, _mm_loadu_si128((const __m128i*)&y[i].bsums[0]));
        const __m128i summs_1 = _mm_madd_epi16(mins_1, _mm_loadu_si128((const __m128i*)&y[i].bsums[8]));

        // sumf += -dmin * summs in 32bits*8
        acc = _mm256_add_ps(_mm256_mul_ps(_mm256_broadcast_ss(&dmin), _mm256_cvtepi32_ps(MM256_SET_M128I(summs_1, summs_0))), acc);

        const __m128i scales_0 = _mm_cvtepi8_epi16(scales16);
        const __m128i scales_1 = _mm_cvtepi8_epi16(_mm_unpackhi_epi64(scales16, scales16));
        const __m128i scales[2] = { scales_0, scales_1 };

        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();

        for (int j = 0; j < QK_K/128; ++j) {

            // load Q8 quants int8*16*8 from block_q8_K.qs[QK_K]
            const __m128i q8_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_2 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_3 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_4 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_5 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_6 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_7 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;

            // load 2bits*16*8 from block_q2_K.qs[QK_K/4]
            __m128i q2bits = _mm_loadu_si128((const __m128i*)q2); q2 += 16;
            const __m128i q2_0 = _mm_and_si128(q2bits, m3);
            const __m128i q2_2 = _mm_and_si128(_mm_srli_epi16(q2bits, 2), m3);
            const __m128i q2_4 = _mm_and_si128(_mm_srli_epi16(q2bits, 4), m3);
            const __m128i q2_6 = _mm_and_si128(_mm_srli_epi16(q2bits, 6), m3);
            q2bits = _mm_loadu_si128((const __m128i*)q2); q2 += 16;
            const __m128i q2_1 = _mm_and_si128(q2bits, m3);
            const __m128i q2_3 = _mm_and_si128(_mm_srli_epi16(q2bits, 2), m3);
            const __m128i q2_5 = _mm_and_si128(_mm_srli_epi16(q2bits, 4), m3);
            const __m128i q2_7 = _mm_and_si128(_mm_srli_epi16(q2bits, 6), m3);

            // isuml = q8[l] * ((q2[l] >> shift) & 3) in 8bits*16*8 to 16bits*8*8
            __m128i p0 = _mm_maddubs_epi16(q2_0, q8_0);
            __m128i p1 = _mm_maddubs_epi16(q2_1, q8_1);
            __m128i p2 = _mm_maddubs_epi16(q2_2, q8_2);
            __m128i p3 = _mm_maddubs_epi16(q2_3, q8_3);
            __m128i p4 = _mm_maddubs_epi16(q2_4, q8_4);
            __m128i p5 = _mm_maddubs_epi16(q2_5, q8_5);
            __m128i p6 = _mm_maddubs_epi16(q2_6, q8_6);
            __m128i p7 = _mm_maddubs_epi16(q2_7, q8_7);

            // isum += (x[i].scales[is++] & 0xF) * isuml in 16bits*8*8 to 32bits*4*8
            __m128i shuffle = _mm_set1_epi16(0x0100);
            p0 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p0);
            shuffle = _mm_add_epi16(shuffle, m2);
            p1 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p1);
            shuffle = _mm_add_epi16(shuffle, m2);
            p2 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p2);
            shuffle = _mm_add_epi16(shuffle, m2);
            p3 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p3);
            shuffle = _mm_add_epi16(shuffle, m2);
            p4 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p4);
            shuffle = _mm_add_epi16(shuffle, m2);
            p5 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p5);
            shuffle = _mm_add_epi16(shuffle, m2);
            p6 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p6);
            shuffle = _mm_add_epi16(shuffle, m2);
            p7 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p7);

            p0 = _mm_add_epi32(p0, p1);
            p2 = _mm_add_epi32(p2, p3);
            p4 = _mm_add_epi32(p4, p5);
            p6 = _mm_add_epi32(p6, p7);

            // isum in 32bits*4*2
            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p0, p2));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p4, p6));
        }

        // sumf += dall * isum - dmin * summs in 32bits
        __m256i sumi = MM256_SET_M128I(sumi_1, sumi_0);
        acc = _mm256_add_ps(_mm256_mul_ps(_mm256_broadcast_ss(&dall), _mm256_cvtepi32_ps(sumi)), acc);
    }

    *s = hsum_float_8(acc);

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_q2_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q3_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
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

#if defined __AVX2__
    const bool nt_pf = ggml_cpu_nt_stream_active;

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i mone = _mm256_set1_epi8(1);
    const __m128i m32 = _mm_set1_epi8(32);

    __m256 acc = _mm256_setzero_ps();

    uint32_t aux[3];

    for (int i = 0; i < nb; ++i) {
#if defined(__AVX2__) || defined(__AVX512F__)
        // RouteCrack Non-Temporal prefetch: protect L3 KV cache from Q6_K weight streaming
        if (nt_pf && i + 2 < nb) {
                _mm_prefetch((const char *)&x[i + 2] + 64, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 128, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 192, _MM_HINT_NTA);
        }
#endif

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        // Set up scales
        memcpy(aux, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
                ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4),
                ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4),
                (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4),
                (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = {MM256_SET_M128I(l_scales, l_scales), MM256_SET_M128I(h_scales, h_scales)};

        // high bit
        const __m256i hbits = _mm256_loadu_si256((const __m256i*)x[i].hmask);

        // integer accumulator
        __m256i sumi = _mm256_setzero_si256();

        int bit = 0;
        int is  = 0;

        for (int j = 0; j < QK_K/128; ++j) {
            // load low 2 bits
            const __m256i q3bits = _mm256_loadu_si256((const __m256i*)q3); q3 += 32;

            // prepare low and high bits
            const __m256i q3l_0 = _mm256_and_si256(q3bits, m3);
            const __m256i q3h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
            ++bit;

            const __m256i q3l_1 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 2), m3);
            const __m256i q3h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
            ++bit;

            const __m256i q3l_2 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 4), m3);
            const __m256i q3h_2 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
            ++bit;

            const __m256i q3l_3 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 6), m3);
            const __m256i q3h_3 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
            ++bit;

            // load Q8 quants
            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            // Dot product: we multiply the 2 low bits and 1 high bit part separately, so we can use _mm256_maddubs_epi16,
            // and then subtract. The high bit part has the 2 already subtracted (and so, it is zero if the high bit was not set,
            // and 2 if the high bit was set)
            __m256i q8s_0 = _mm256_maddubs_epi16(q3h_0, q8_0);
            __m256i q8s_1 = _mm256_maddubs_epi16(q3h_1, q8_1);
            __m256i q8s_2 = _mm256_maddubs_epi16(q3h_2, q8_2);
            __m256i q8s_3 = _mm256_maddubs_epi16(q3h_3, q8_3);

            __m256i p16_0 = _mm256_maddubs_epi16(q3l_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q3l_1, q8_1);
            __m256i p16_2 = _mm256_maddubs_epi16(q3l_2, q8_2);
            __m256i p16_3 = _mm256_maddubs_epi16(q3l_3, q8_3);

            p16_0 = _mm256_sub_epi16(p16_0, q8s_0);
            p16_1 = _mm256_sub_epi16(p16_1, q8s_1);
            p16_2 = _mm256_sub_epi16(p16_2, q8s_2);
            p16_3 = _mm256_sub_epi16(p16_3, q8s_3);

            // multiply with scales
            p16_0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(is + 0)), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(is + 1)), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(is + 2)), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(is + 3)), p16_3);

            // accumulate
            p16_0 = _mm256_add_epi32(p16_0, p16_1);
            p16_2 = _mm256_add_epi32(p16_2, p16_3);
            sumi  = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_2));

        }

        // multiply with block scale and accumulate
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);

    }

    *s = hsum_float_8(acc);

#elif defined __AVX__

    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i mone = _mm_set1_epi8(1);
    const __m128i m32 = _mm_set1_epi8(32);
    const __m128i m2 = _mm_set1_epi8(2);

    __m256 acc = _mm256_setzero_ps();

    const uint32_t *aux;

    for (int i = 0; i < nb; ++i) {
#if defined(__AVX2__) || defined(__AVX512F__)
        // RouteCrack Non-Temporal prefetch: protect L3 KV cache from Q6_K weight streaming
        if (ggml_cpu_nt_stream_active && i + 2 < nb) {
                _mm_prefetch((const char *)&x[i + 2] + 64, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 128, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 192, _MM_HINT_NTA);
        }
#endif

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        // Set up scales
        aux = (const uint32_t *)x[i].scales;
        __m128i scales128 = _mm_set_epi32(
                ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4),
                ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4),
                (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4),
                (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m128i scales_0 = _mm_cvtepi8_epi16(scales128);
        const __m128i scales_1 = _mm_cvtepi8_epi16(_mm_unpackhi_epi64(scales128, scales128));
        const __m128i scales[2] = { scales_0, scales_1 };

        // high bit *128*2 from block_q3_K.hmask[QK_K/8]
        const __m128i hbits_0 = _mm_loadu_si128((const __m128i*)&x[i].hmask[0]);
        const __m128i hbits_1 = _mm_loadu_si128((const __m128i*)&x[i].hmask[16]);

        // integer accumulator
        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();

        for (int j = 0; j < QK_K/128; ++j) {
            // load low 2 bits *64*2 from block_q3_K.qs[QK_K/4]
            const __m128i q3bits_0 = _mm_loadu_si128((const __m128i*)q3); q3 += 16;
            const __m128i q3bits_1 = _mm_loadu_si128((const __m128i*)q3); q3 += 16;

            // prepare low and high bits
            const int bit = j << 2;

            const __m128i q3l_0 = _mm_and_si128(q3bits_0, m3);
            const __m128i q3l_1 = _mm_and_si128(q3bits_1, m3);
            const __m128i q3h_0 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_0, _mm_slli_epi16(mone, bit)), bit), 2);
            const __m128i q3h_1 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_1, _mm_slli_epi16(mone, bit)), bit), 2);

            const __m128i q3l_2 = _mm_and_si128(_mm_srli_epi16(q3bits_0, 2), m3);
            const __m128i q3l_3 = _mm_and_si128(_mm_srli_epi16(q3bits_1, 2), m3);
            const __m128i q3h_2 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_0, _mm_slli_epi16(mone, bit+1)), bit+1), 2);
            const __m128i q3h_3 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_1, _mm_slli_epi16(mone, bit+1)), bit+1), 2);

            const __m128i q3l_4 = _mm_and_si128(_mm_srli_epi16(q3bits_0, 4), m3);
            const __m128i q3l_5 = _mm_and_si128(_mm_srli_epi16(q3bits_1, 4), m3);
            const __m128i q3h_4 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_0, _mm_slli_epi16(mone, bit+2)), bit+2), 2);
            const __m128i q3h_5 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_1, _mm_slli_epi16(mone, bit+2)), bit+2), 2);

            const __m128i q3l_6 = _mm_and_si128(_mm_srli_epi16(q3bits_0, 6), m3);
            const __m128i q3l_7 = _mm_and_si128(_mm_srli_epi16(q3bits_1, 6), m3);
            const __m128i q3h_6 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_0, _mm_slli_epi16(mone, bit+3)), bit+3), 2);
            const __m128i q3h_7 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_1, _mm_slli_epi16(mone, bit+3)), bit+3), 2);

            // load Q8 quants from block_q8_K.qs[QK_K]
            const __m128i q8_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_2 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_3 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_4 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_5 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_6 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_7 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;

            // Dot product: we multiply the 2 low bits and 1 high bit part separately, so we can use _mm256_maddubs_epi16,
            // and then subtract. The high bit part has the 2 already subtracted (and so, it is zero if the high bit was not set,
            // and 2 if the high bit was set)
            __m128i q8s_0 = _mm_maddubs_epi16(q3h_0, q8_0);
            __m128i q8s_1 = _mm_maddubs_epi16(q3h_1, q8_1);
            __m128i q8s_2 = _mm_maddubs_epi16(q3h_2, q8_2);
            __m128i q8s_3 = _mm_maddubs_epi16(q3h_3, q8_3);
            __m128i q8s_4 = _mm_maddubs_epi16(q3h_4, q8_4);
            __m128i q8s_5 = _mm_maddubs_epi16(q3h_5, q8_5);
            __m128i q8s_6 = _mm_maddubs_epi16(q3h_6, q8_6);
            __m128i q8s_7 = _mm_maddubs_epi16(q3h_7, q8_7);

            __m128i p16_0 = _mm_maddubs_epi16(q3l_0, q8_0);
            __m128i p16_1 = _mm_maddubs_epi16(q3l_1, q8_1);
            __m128i p16_2 = _mm_maddubs_epi16(q3l_2, q8_2);
            __m128i p16_3 = _mm_maddubs_epi16(q3l_3, q8_3);
            __m128i p16_4 = _mm_maddubs_epi16(q3l_4, q8_4);
            __m128i p16_5 = _mm_maddubs_epi16(q3l_5, q8_5);
            __m128i p16_6 = _mm_maddubs_epi16(q3l_6, q8_6);
            __m128i p16_7 = _mm_maddubs_epi16(q3l_7, q8_7);

            p16_0 = _mm_sub_epi16(p16_0, q8s_0);
            p16_1 = _mm_sub_epi16(p16_1, q8s_1);
            p16_2 = _mm_sub_epi16(p16_2, q8s_2);
            p16_3 = _mm_sub_epi16(p16_3, q8s_3);
            p16_4 = _mm_sub_epi16(p16_4, q8s_4);
            p16_5 = _mm_sub_epi16(p16_5, q8s_5);
            p16_6 = _mm_sub_epi16(p16_6, q8s_6);
            p16_7 = _mm_sub_epi16(p16_7, q8s_7);

            // multiply with scales
            __m128i shuffle = _mm_set1_epi16(0x0100);
            p16_0 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_0);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_1 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_1);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_2 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_2);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_3 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_3);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_4 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_4);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_5 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_5);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_6 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_6);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_7 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_7);

            // accumulate
            p16_0 = _mm_add_epi32(p16_0, p16_1);
            p16_2 = _mm_add_epi32(p16_2, p16_3);
            p16_4 = _mm_add_epi32(p16_4, p16_5);
            p16_6 = _mm_add_epi32(p16_6, p16_7);
            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_0, p16_2));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_4, p16_6));

        }

        // multiply with block scale and accumulate
        __m256i sumi = MM256_SET_M128I(sumi_1, sumi_0);
        acc = _mm256_add_ps(_mm256_mul_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi)), acc);

    }

    *s = hsum_float_8(acc);

#else
    UNUSED(kmask1);
    UNUSED(kmask2);
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_q3_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q4_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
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

#if defined __AVX2__
    const bool nt_pf = ggml_cpu_nt_stream_active;

    const __m256i m4 = _mm256_set1_epi8(0xF);

    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

   for (int i = 0; i < nb; ++i) {
#if defined(__AVX2__) || defined(__AVX512F__)
        // RouteCrack Non-Temporal prefetch: protect L3 KV cache from Q6_K weight streaming
        if (nt_pf && i + 2 < nb) {
                _mm_prefetch((const char *)&x[i + 2] + 64, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 128, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 192, _MM_HINT_NTA);
        }
#endif

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));

        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = MM256_SET_M128I(sc128, sc128);

        __m256i sumi = _mm256_setzero_si256();

        for (int j = 0; j < QK_K/64; ++j) {

            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));

            const __m256i q4bits = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            const __m256i q8l = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            const __m256i q8h = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);
            const __m256i sumj = _mm256_add_epi32(p16l, p16h);

            sumi = _mm256_add_epi32(sumi, sumj);
        }

        __m256 vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);

    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

    *s = hsum_float_8(acc) + _mm_cvtss_f32(acc_m);

#elif defined __AVX__

    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m128i m2 = _mm_set1_epi8(0x2);

    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

   for (int i = 0; i < nb; ++i) {
#if defined(__AVX2__) || defined(__AVX512F__)
        // RouteCrack Non-Temporal prefetch: protect L3 KV cache from Q6_K weight streaming
        if (ggml_cpu_nt_stream_active && i + 2 < nb) {
                _mm_prefetch((const char *)&x[i + 2] + 64, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 128, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 192, _MM_HINT_NTA);
        }
#endif

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m128i utmps = _mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]);
        const __m128i scales = _mm_cvtepu8_epi16(utmps);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_unpackhi_epi64(utmps, utmps));

        const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*)&y[i].bsums[0]);
        const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*)&y[i].bsums[8]);
        const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
        const __m128i prod = _mm_madd_epi16(mins, q8s);
        acc_m = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod)), acc_m);

        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();

        __m128i shuffle = _mm_set1_epi16(0x0100);
        for (int j = 0; j < QK_K/64; ++j) {

            const __m128i scale_l = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);
            const __m128i scale_h = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);

            __m128i q4bits = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4l_0 = _mm_and_si128(q4bits, m4);
            const __m128i q4h_0 = _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4);
            q4bits = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4l_1 = _mm_and_si128(q4bits, m4);
            const __m128i q4h_1 = _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4);

            const __m128i q8l_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16l = _mm_maddubs_epi16(q4l_0, q8l_0);
            p16l = _mm_madd_epi16(scale_l, p16l);
            sumi_0 = _mm_add_epi32(sumi_0, p16l);
            const __m128i q8l_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            p16l = _mm_maddubs_epi16(q4l_1, q8l_1);
            p16l = _mm_madd_epi16(scale_l, p16l);
            sumi_1 = _mm_add_epi32(sumi_1, p16l);

            const __m128i q8h_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16h = _mm_maddubs_epi16(q4h_0, q8h_0);
            p16h = _mm_madd_epi16(scale_h, p16h);
            sumi_0 = _mm_add_epi32(sumi_0, p16h);
            const __m128i q8h_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            p16h = _mm_maddubs_epi16(q4h_1, q8h_1);
            p16h = _mm_madd_epi16(scale_h, p16h);
            sumi_1 = _mm_add_epi32(sumi_1, p16h);

        }

        __m256 vd = _mm256_set1_ps(d);
        __m256i sumi = MM256_SET_M128I(sumi_1, sumi_0);
        acc = _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sumi)), acc);

    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

    *s = hsum_float_8(acc) + _mm_cvtss_f32(acc_m);

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    UNUSED(kmask1);
    UNUSED(kmask2);
    UNUSED(kmask3);
    UNUSED(utmp);
    ggml_vec_dot_q4_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q5_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,  size_t by, int nrc) {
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

#if defined __AVX2__
    const bool nt_pf = ggml_cpu_nt_stream_active;

    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone  = _mm256_set1_epi8(1);

    __m256 acc = _mm256_setzero_ps();

    float summs = 0.f;

    for (int i = 0; i < nb; ++i) {
        if (nt_pf && i + 2 < nb) {
            _mm_prefetch((const char *)&x[i + 2], _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 64, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 128, _MM_HINT_NTA);
        }
        const uint8_t * GGML_RESTRICT q5 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));

        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * _mm_extract_epi32(hsum, 0);

        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = MM256_SET_M128I(sc128, sc128);

        const __m256i hbits = _mm256_loadu_si256((const __m256i*)x[i].qh);
        __m256i hmask = mone;

        __m256i sumi = _mm256_setzero_si256();

        int bit = 0;

        for (int j = 0; j < QK_K/64; ++j) {

            const __m256i scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));

            const __m256i q5bits = _mm256_loadu_si256((const __m256i*)q5); q5 += 32;

            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

#if defined(__AVX512BW__) && defined(__AVX512VL__)
            const __m512i q5_01 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_0), q5_1, 1);
            const __m512i q8_01 = _mm512_loadu_si512((const __m512i*)q8); q8 += 64;
            const __m512i sc_01 = _mm512_inserti64x4(_mm512_castsi256_si512(scale_0), scale_1, 1);
            const __m512i p32   = _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm512_castsi512_si256(p32), _mm512_extracti64x4_epi64(p32, 1)));
#else
            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            __m256i p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);

            p16_0 = _mm256_madd_epi16(scale_0, p16_0);
            p16_1 = _mm256_madd_epi16(scale_1, p16_1);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
#endif

        }

        __m256 vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);

    }

    *s = hsum_float_8(acc) + summs;

#elif defined __AVX__

    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m128i mone  = _mm_set1_epi8(1);
    const __m128i m2 = _mm_set1_epi8(2);

    __m256 acc = _mm256_setzero_ps();

    float summs = 0.f;

    for (int i = 0; i < nb; ++i) {
#if defined(__AVX2__) || defined(__AVX512F__)
        // RouteCrack Non-Temporal prefetch: protect L3 KV cache from Q6_K weight streaming
        if (ggml_cpu_nt_stream_active && i + 2 < nb) {
                _mm_prefetch((const char *)&x[i + 2] + 64, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 128, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 192, _MM_HINT_NTA);
        }
#endif

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const uint8_t * GGML_RESTRICT q5 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m128i utmps = _mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]);
        const __m128i scales = _mm_cvtepu8_epi16(utmps);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_unpackhi_epi64(utmps, utmps));

        const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*)&y[i].bsums[0]);
        const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*)&y[i].bsums[8]);
        const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
        const __m128i prod = _mm_madd_epi16(mins, q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * _mm_extract_epi32(hsum, 0);

        const __m128i hbits_0 = _mm_loadu_si128((const __m128i*)&x[i].qh[0]);
        const __m128i hbits_1 = _mm_loadu_si128((const __m128i*)&x[i].qh[16]);
        __m128i hmask = mone;

        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();

        int bit = 0;

        __m128i shuffle = _mm_set1_epi16(0x0100);
        for (int j = 0; j < QK_K/64; ++j) {

            const __m128i scale_0 = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);
            const __m128i scale_1 = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);

            const __m128i q5bits_0 = _mm_loadu_si128((const __m128i*)q5); q5 += 16;
            const __m128i q5bits_1 = _mm_loadu_si128((const __m128i*)q5); q5 += 16;

            __m128i q5l_0 = _mm_and_si128(q5bits_0, m4);
            __m128i q5l_1 = _mm_and_si128(q5bits_1, m4);
            __m128i q5h_0 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_0, hmask), bit), 4);
            __m128i q5h_1 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_1, hmask), bit++), 4);
            __m128i q5_0  = _mm_add_epi8(q5l_0, q5h_0);
            __m128i q5_1  = _mm_add_epi8(q5l_1, q5h_1);
            hmask = _mm_slli_epi16(hmask, 1);

            __m128i q8_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i q8_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16_0 = _mm_maddubs_epi16(q5_0, q8_0);
            __m128i p16_1 = _mm_maddubs_epi16(q5_1, q8_1);
            p16_0 = _mm_madd_epi16(scale_0, p16_0);
            p16_1 = _mm_madd_epi16(scale_0, p16_1);

            q5l_0 = _mm_and_si128(_mm_srli_epi16(q5bits_0, 4), m4);
            q5l_1 = _mm_and_si128(_mm_srli_epi16(q5bits_1, 4), m4);
            q5h_0 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_0, hmask), bit), 4);
            q5h_1 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_1, hmask), bit++), 4);
            q5_0  = _mm_add_epi8(q5l_0, q5h_0);
            q5_1  = _mm_add_epi8(q5l_1, q5h_1);
            hmask = _mm_slli_epi16(hmask, 1);

            q8_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            q8_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16_2 = _mm_maddubs_epi16(q5_0, q8_0);
            __m128i p16_3 = _mm_maddubs_epi16(q5_1, q8_1);
            p16_2 = _mm_madd_epi16(scale_1, p16_2);
            p16_3 = _mm_madd_epi16(scale_1, p16_3);

            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_0, p16_2));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_1, p16_3));

        }

        __m256 vd = _mm256_set1_ps(d);
        __m256i sumi = MM256_SET_M128I(sumi_1, sumi_0);
        acc = _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sumi)), acc);

    }

    *s = hsum_float_8(acc) + summs;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    UNUSED(kmask1);
    UNUSED(kmask2);
    UNUSED(kmask3);
    UNUSED(utmp);
    ggml_vec_dot_q5_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_q6_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q6_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined __AVX2__
    const bool nt_pf = ggml_cpu_nt_stream_active;

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);

    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
#if defined(__AVX2__) || defined(__AVX512F__)
        // RouteCrack Non-Temporal prefetch: protect L3 KV cache from Q6_K weight streaming
        if (nt_pf && i + 2 < nb) {
                _mm_prefetch((const char *)&x[i + 2] + 64, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 128, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 192, _MM_HINT_NTA);
        }
#endif

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i scales = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

        __m256i sumi = _mm256_setzero_si256();

        int is = 0;

        for (int j = 0; j < QK_K/128; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh); qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            __m256i p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            __m256i p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            __m256i p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            const __m128i scale_0 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 0));
            const __m128i scale_1 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 1));
            const __m128i scale_2 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 2));
            const __m128i scale_3 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 3));
            is += 4;

            p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));

        }

        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
    }

    *s = hsum_float_8(acc);

#elif defined __AVX__

    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(15);

    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
#if defined(__AVX2__) || defined(__AVX512F__)
        // RouteCrack Non-Temporal prefetch: protect L3 KV cache from Q6_K weight streaming
        if (ggml_cpu_nt_stream_active && i + 2 < nb) {
                _mm_prefetch((const char *)&x[i + 2] + 64, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 128, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 192, _MM_HINT_NTA);
        }
#endif

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        // handle the q6_k -32 offset separately using bsums
        const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*)y[i].bsums);
        const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*)y[i].bsums + 1);
        const __m128i scales = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m128i scales_16_0 = _mm_cvtepi8_epi16(scales);
        const __m128i scales_16_1 = _mm_cvtepi8_epi16(_mm_bsrli_si128(scales, 8));
        const __m128i q8sclsub_0 = _mm_slli_epi32(_mm_madd_epi16(q8sums_0, scales_16_0), 5);
        const __m128i q8sclsub_1 = _mm_slli_epi32(_mm_madd_epi16(q8sums_1, scales_16_1), 5);

        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();

        int is = 0;

        for (int j = 0; j < QK_K/128; ++j) {

            const __m128i q4bitsH_0 = _mm_loadu_si128((const __m128i*)qh); qh += 16;
            const __m128i q4bitsH_1 = _mm_loadu_si128((const __m128i*)qh); qh += 16;

            const __m128i q4h_0 = _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m3), 4);
            const __m128i q4h_1 = _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m3), 4);
            const __m128i q4h_2 = _mm_slli_epi16(_mm_and_si128(q4bitsH_0, _mm_set1_epi8(12)), 2);
            const __m128i q4h_3 = _mm_slli_epi16(_mm_and_si128(q4bitsH_1, _mm_set1_epi8(12)), 2);
            const __m128i q4h_4 = _mm_and_si128(q4bitsH_0, _mm_set1_epi8(48));
            const __m128i q4h_5 = _mm_and_si128(q4bitsH_1, _mm_set1_epi8(48));
            const __m128i q4h_6 = _mm_srli_epi16(_mm_and_si128(q4bitsH_0, _mm_set1_epi8(-64)), 2);
            const __m128i q4h_7 = _mm_srli_epi16(_mm_and_si128(q4bitsH_1, _mm_set1_epi8(-64)), 2);

            const __m128i q4bits1_0 = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4bits1_1 = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4bits2_0 = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4bits2_1 = _mm_loadu_si128((const __m128i*)q4); q4 += 16;

            const __m128i q4_0 = _mm_or_si128(_mm_and_si128(q4bits1_0, m15), q4h_0);
            const __m128i q4_1 = _mm_or_si128(_mm_and_si128(q4bits1_1, m15), q4h_1);
            const __m128i q4_2 = _mm_or_si128(_mm_and_si128(q4bits2_0, m15), q4h_2);
            const __m128i q4_3 = _mm_or_si128(_mm_and_si128(q4bits2_1, m15), q4h_3);
            const __m128i q4_4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_0, 4), m15), q4h_4);
            const __m128i q4_5 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_1, 4), m15), q4h_5);
            const __m128i q4_6 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_0, 4), m15), q4h_6);
            const __m128i q4_7 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_1, 4), m15), q4h_7);

            const __m128i q8_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_2 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_3 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_4 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_5 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_6 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_7 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;

            __m128i p16_0 = _mm_maddubs_epi16(q4_0, q8_0);
            __m128i p16_1 = _mm_maddubs_epi16(q4_1, q8_1);
            __m128i p16_2 = _mm_maddubs_epi16(q4_2, q8_2);
            __m128i p16_3 = _mm_maddubs_epi16(q4_3, q8_3);
            __m128i p16_4 = _mm_maddubs_epi16(q4_4, q8_4);
            __m128i p16_5 = _mm_maddubs_epi16(q4_5, q8_5);
            __m128i p16_6 = _mm_maddubs_epi16(q4_6, q8_6);
            __m128i p16_7 = _mm_maddubs_epi16(q4_7, q8_7);

            const __m128i scale_0 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 0));
            const __m128i scale_1 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 1));
            const __m128i scale_2 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 2));
            const __m128i scale_3 = _mm_shuffle_epi8(scales, get_scale_shuffle(is + 3));
            is += 4;

            p16_0 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(scale_0, 8)), p16_1);
            p16_2 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_1), p16_2);
            p16_3 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(scale_1, 8)), p16_3);
            p16_4 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_2), p16_4);
            p16_5 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(scale_2, 8)), p16_5);
            p16_6 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_3), p16_6);
            p16_7 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(scale_3, 8)), p16_7);

            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_0, p16_2));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_1, p16_3));
            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_4, p16_6));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_5, p16_7));

        }

        sumi_0 = _mm_sub_epi32(sumi_0, q8sclsub_0);
        sumi_1 = _mm_sub_epi32(sumi_1, q8sclsub_1);
        const __m256i sumi = MM256_SET_M128I(sumi_1, sumi_0);
        acc = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi)), acc);
    }

    *s = hsum_float_8(acc);

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_q6_K_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined (__AVX__) || defined (__AVX2__)
static const int8_t keven_signs_q2xs[1024] = {
     1,  1,  1,  1,  1,  1,  1,  1, -1,  1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1,  1,
     1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1,  1,  1, -1, -1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1, -1,
     1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1,  1,  1, -1,  1, -1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1, -1,
     1,  1, -1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1,  1,
     1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1, -1,
     1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1,  1,
     1,  1,  1, -1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1,  1,
     1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1,  1,  1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1, -1,
     1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1,  1, -1,  1,  1, -1, -1,  1,  1,  1, -1,  1, -1,
     1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1,  1,
     1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1,  1,
     1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1, -1,
     1,  1,  1,  1, -1, -1,  1,  1, -1,  1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1,  1,
     1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1, -1,
     1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1,  1,  1,  1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1, -1,
     1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1,  1,
     1,  1,  1,  1,  1,  1, -1, -1, -1,  1,  1,  1,  1,  1, -1,  1,  1, -1,  1,  1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1, -1, -1,
     1,  1, -1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1, -1,  1, -1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1,  1,
     1,  1,  1, -1,  1,  1, -1,  1, -1,  1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1,  1,
     1,  1, -1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1, -1,
     1,  1,  1,  1, -1,  1, -1,  1, -1,  1,  1,  1, -1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1,  1,
     1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1,  1,  1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1, -1,
     1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1,  1, -1,  1,  1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1, -1,
     1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  1,
     1,  1,  1,  1,  1, -1, -1,  1, -1,  1,  1,  1,  1, -1, -1, -1,  1, -1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1,  1,
     1,  1, -1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1,  1, -1, -1,  1, -1, -1, -1,  1,  1, -1, -1, -1,
     1,  1,  1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1, -1,
     1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1,  1,
     1,  1,  1,  1, -1, -1, -1, -1, -1,  1,  1,  1, -1, -1, -1,  1,  1, -1,  1,  1, -1, -1, -1,  1, -1, -1,  1,  1, -1, -1, -1, -1,
     1,  1, -1,  1, -1, -1, -1,  1, -1,  1, -1,  1, -1, -1, -1, -1,  1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1,  1,
     1,  1,  1, -1, -1, -1, -1,  1, -1,  1,  1, -1, -1, -1, -1, -1,  1, -1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1,  1,
     1,  1, -1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1,  1,  1, -1, -1, -1, -1, -1, -1,  1, -1, -1, -1, -1, -1, -1, -1, -1,
};
#endif

void ggml_vec_dot_iq2_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const bool nt_pf = ggml_cpu_nt_stream_active;
    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *)aux32;
    const __m512i zero512 = _mm512_setzero_si512();
    __m256 accumf = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        if (nt_pf && i + 2 < nb) {
            _mm_prefetch((const char *)&x[i + 2] + 64, _MM_HINT_NTA);
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        __m512i sumi512 = _mm512_setzero_si512();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            memcpy(aux32, q2, 4*sizeof(uint32_t)); q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]], iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]], iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
            const __m512i q2_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q2_1), q2_2, 1);

            const uint64_t s56 = ((uint64_t)(aux32[1] & 0x0fffffffu)) | (((uint64_t)(aux32[3] & 0x0fffffffu)) << 28);
            uint64_t m64 = _pdep_u64(s56, 0x7f7f7f7f7f7f7f7fULL);
            uint64_t p = m64 ^ (m64 >> 4);
            p ^= (p >> 2);
            p ^= (p >> 1);
            m64 |= (p & 0x0101010101010101ULL) << 7;

            const uint16_t ls1 = 2*(aux32[1] >> 28) + 1;
            const uint16_t ls2 = 2*(aux32[3] >> 28) + 1;
            const __m512i v_ls = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(ls1)), _mm256_set1_epi16(ls2), 1);

            const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(q8 + 32*ib32));
            const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, (__mmask64)m64, zero512, q8_all);
            sumi512 = _mm512_add_epi32(sumi512, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
        }
        const __m256i sumi256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1));
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi256), accumf);
    }
    *s = 0.125f * hsum_float_8(accumf);
#elif defined(__AVX2__)
    const bool nt_pf = ggml_cpu_nt_stream_active;

    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        if (nt_pf && i + 2 < nb) {
                _mm_prefetch((const char *)&x[i + 2] + 64, _MM_HINT_NTA);
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            memcpy(aux32, q2, 4*sizeof(uint32_t)); q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[ 3]], iq2xxs_grid[aux8[ 2]], iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]], iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
            const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                                   signs64[(aux32[1] >>  7) & 127], signs64[(aux32[1] >>  0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[3] >> 21) & 127], signs64[(aux32[3] >> 14) & 127],
                                                   signs64[(aux32[3] >>  7) & 127], signs64[(aux32[3] >>  0) & 127]);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = aux32[1] >> 28;
            const uint16_t ls2 = aux32[3] >> 28;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2*ls1+1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2*ls2+1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = 0.125f * hsum_float_8(accumf);

#elif defined(__AVX__)
    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        __m128i sumi1_0 = _mm_setzero_si128();
        __m128i sumi1_1 = _mm_setzero_si128();
        __m128i sumi2_0 = _mm_setzero_si128();
        __m128i sumi2_1 = _mm_setzero_si128();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m128i q8_1_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_1_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_2_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_2_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            memcpy(aux32, q2, 4*sizeof(uint32_t)); q2 += 8;
            const __m128i q2_1_0 = _mm_set_epi64x(iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
            const __m128i q2_1_1 = _mm_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]]);
            const __m128i q2_2_0 = _mm_set_epi64x(iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
            const __m128i q2_2_1 = _mm_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]]);
            const __m128i s2_1_0 = _mm_set_epi64x(signs64[(aux32[1] >>  7) & 127], signs64[(aux32[1] >>  0) & 127]);
            const __m128i s2_1_1 = _mm_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127]);
            const __m128i s2_2_0 = _mm_set_epi64x(signs64[(aux32[3] >>  7) & 127], signs64[(aux32[3] >>  0) & 127]);
            const __m128i s2_2_1 = _mm_set_epi64x(signs64[(aux32[3] >> 21) & 127], signs64[(aux32[3] >> 14) & 127]);
            const __m128i q8s_1_0 = _mm_sign_epi8(q8_1_0, s2_1_0);
            const __m128i q8s_1_1 = _mm_sign_epi8(q8_1_1, s2_1_1);
            const __m128i q8s_2_0 = _mm_sign_epi8(q8_2_0, s2_2_0);
            const __m128i q8s_2_1 = _mm_sign_epi8(q8_2_1, s2_2_1);
            const __m128i dot1_0  = _mm_maddubs_epi16(q2_1_0, q8s_1_0);
            const __m128i dot1_1  = _mm_maddubs_epi16(q2_1_1, q8s_1_1);
            const __m128i dot2_0  = _mm_maddubs_epi16(q2_2_0, q8s_2_0);
            const __m128i dot2_1  = _mm_maddubs_epi16(q2_2_1, q8s_2_1);
            const uint16_t ls1 = aux32[1] >> 28;
            const uint16_t ls2 = aux32[3] >> 28;
            const __m128i p1_0 = _mm_madd_epi16(dot1_0, _mm_set1_epi16(2*ls1+1));
            const __m128i p1_1 = _mm_madd_epi16(dot1_1, _mm_set1_epi16(2*ls1+1));
            const __m128i p2_0 = _mm_madd_epi16(dot2_0, _mm_set1_epi16(2*ls2+1));
            const __m128i p2_1 = _mm_madd_epi16(dot2_1, _mm_set1_epi16(2*ls2+1));
            sumi1_0 = _mm_add_epi32(sumi1_0, p1_0);
            sumi1_1 = _mm_add_epi32(sumi1_1, p1_1);
            sumi2_0 = _mm_add_epi32(sumi2_0, p2_0);
            sumi2_1 = _mm_add_epi32(sumi2_1, p2_1);
        }

        accumf = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(MM256_SET_M128I(_mm_add_epi32(sumi1_1, sumi2_1), _mm_add_epi32(sumi1_0, sumi2_0)))), accumf);

    }

    *s = 0.125f * hsum_float_8(accumf);

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq2_xxs_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq2_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__AVX2__)

    const __m256i mone = _mm256_set1_epi8(1);
    static const char block_sign_shuffle_mask_1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06,
    };
    static const char block_sign_shuffle_mask_2[32] = {
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e,
    };
    static const uint8_t bit_selector_mask_bytes[32] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m256i bit_selector_mask = _mm256_loadu_si256((const __m256i*)bit_selector_mask_bytes);
    const __m256i block_sign_shuffle_1 = _mm256_loadu_si256((const __m256i*)block_sign_shuffle_mask_1);
    const __m256i block_sign_shuffle_2 = _mm256_loadu_si256((const __m256i*)block_sign_shuffle_mask_2);

    static const uint8_t k_bit_helper[32] = {
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
    };
    const __m256i bit_helper = _mm256_loadu_si256((const __m256i*)k_bit_helper);
    const __m256i m511 = _mm256_set1_epi16(511);
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);

    uint64_t aux64;

    // somewhat hacky, but gives a significant boost in performance
    __m256i aux_gindex;
    const uint16_t * gindex = (const uint16_t *)&aux_gindex;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;

        memcpy(&aux64, x[i].scales, 8);
        __m128i stmp = _mm_set1_epi64x(aux64);
        stmp = _mm_unpacklo_epi8(_mm_and_si128(stmp, m4), _mm_and_si128(_mm_srli_epi16(stmp, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(stmp, 1), m1);

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 4) {

            const __m256i q2_data = _mm256_loadu_si256((const __m256i*)q2);  q2 += 16;
            aux_gindex = _mm256_and_si256(q2_data, m511);

            const __m256i partial_sign_bits = _mm256_srli_epi16(q2_data, 9);
            const __m256i partial_sign_bits_upper = _mm256_srli_epi16(q2_data, 13);
            const __m256i partial_sign_bits_for_counting = _mm256_xor_si256(partial_sign_bits, partial_sign_bits_upper);

            const __m256i odd_bits = _mm256_shuffle_epi8(bit_helper, partial_sign_bits_for_counting);
            const __m256i full_sign_bits = _mm256_or_si256(partial_sign_bits, odd_bits);

            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_4 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;

            const __m256i q2_1 = _mm256_set_epi64x(iq2xs_grid[gindex[ 3]], iq2xs_grid[gindex[ 2]],
                                                   iq2xs_grid[gindex[ 1]], iq2xs_grid[gindex[ 0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xs_grid[gindex[ 7]], iq2xs_grid[gindex[ 6]],
                                                   iq2xs_grid[gindex[ 5]], iq2xs_grid[gindex[ 4]]);
            const __m256i q2_3 = _mm256_set_epi64x(iq2xs_grid[gindex[11]], iq2xs_grid[gindex[10]],
                                                   iq2xs_grid[gindex[ 9]], iq2xs_grid[gindex[ 8]]);
            const __m256i q2_4 = _mm256_set_epi64x(iq2xs_grid[gindex[15]], iq2xs_grid[gindex[14]],
                                                   iq2xs_grid[gindex[13]], iq2xs_grid[gindex[12]]);

            const __m128i full_signs_l = _mm256_castsi256_si128(full_sign_bits);
            const __m128i full_signs_h = _mm256_extractf128_si256(full_sign_bits, 1);
            const __m256i full_signs_1 = MM256_SET_M128I(full_signs_l, full_signs_l);
            const __m256i full_signs_2 = MM256_SET_M128I(full_signs_h, full_signs_h);

            __m256i signs;
            signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_1);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, _mm256_or_si256(signs, mone));

            signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_2);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, _mm256_or_si256(signs, mone));

            signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_1);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_3 = _mm256_sign_epi8(q8_3, _mm256_or_si256(signs, mone));

            signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_2);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_4 = _mm256_sign_epi8(q8_4, _mm256_or_si256(signs, mone));

            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
            const __m256i dot3  = _mm256_maddubs_epi16(q2_3, q8s_3);
            const __m256i dot4  = _mm256_maddubs_epi16(q2_4, q8s_4);

            const __m256i sc1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(ib32+0)));
            const __m256i sc2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(ib32+1)));
            const __m256i sc3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(ib32+2)));
            const __m256i sc4 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(ib32+3)));

            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, sc1));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, sc2));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot3, sc3));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot4, sc4));
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = 0.125f * hsum_float_8(accumf);

#elif defined(__AVX__)
    const __m128i mone = _mm_set1_epi8(1);
    static const char block_sign_shuffle_mask_1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06,
    };
    static const char block_sign_shuffle_mask_2[32] = {
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e,
    };
    static const uint8_t bit_selector_mask_bytes[32] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m128i bit_selector_mask_0 = _mm_loadu_si128((const __m128i*)bit_selector_mask_bytes);
    const __m128i bit_selector_mask_1 = _mm_loadu_si128((const __m128i*)bit_selector_mask_bytes + 1);
    const __m128i block_sign_shuffle_1_0 = _mm_loadu_si128((const __m128i*)block_sign_shuffle_mask_1);
    const __m128i block_sign_shuffle_1_1 = _mm_loadu_si128((const __m128i*)block_sign_shuffle_mask_1 + 1);
    const __m128i block_sign_shuffle_2_0 = _mm_loadu_si128((const __m128i*)block_sign_shuffle_mask_2);
    const __m128i block_sign_shuffle_2_1 = _mm_loadu_si128((const __m128i*)block_sign_shuffle_mask_2 + 1);

    static const uint8_t k_bit_helper[32] = {
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
    };
    const __m128i bit_helper_0 = _mm_loadu_si128((const __m128i*)k_bit_helper);
    const __m128i bit_helper_1 = _mm_loadu_si128((const __m128i*)k_bit_helper + 1);
    const __m128i m511 = _mm_set1_epi16(511);
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);

    uint64_t aux64;

    // somewhat hacky, but gives a significant boost in performance
    __m256i aux_gindex;
    const uint16_t * gindex = (const uint16_t *)&aux_gindex;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;

        memcpy(&aux64, x[i].scales, 8);
        __m128i stmp = _mm_set1_epi64x(aux64);
        stmp = _mm_unpacklo_epi8(_mm_and_si128(stmp, m4), _mm_and_si128(_mm_srli_epi16(stmp, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(stmp, 1), m1);

        __m128i sumi1_0 = _mm_setzero_si128();
        __m128i sumi1_1 = _mm_setzero_si128();
        __m128i sumi2_0 = _mm_setzero_si128();
        __m128i sumi2_1 = _mm_setzero_si128();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 4) {

            const __m128i q2_data_0 = _mm_loadu_si128((const __m128i*)q2);
            const __m128i q2_data_1 = _mm_loadu_si128((const __m128i*)q2 + 1);  q2 += 16;
            aux_gindex = MM256_SET_M128I(_mm_and_si128(q2_data_1, m511), _mm_and_si128(q2_data_0, m511));

            const __m128i partial_sign_bits_0 = _mm_srli_epi16(q2_data_0, 9);
            const __m128i partial_sign_bits_1 = _mm_srli_epi16(q2_data_1, 9);
            const __m128i partial_sign_bits_upper_0 = _mm_srli_epi16(q2_data_0, 13);
            const __m128i partial_sign_bits_upper_1 = _mm_srli_epi16(q2_data_1, 13);
            const __m128i partial_sign_bits_for_counting_0 = _mm_xor_si128(partial_sign_bits_0, partial_sign_bits_upper_0);
            const __m128i partial_sign_bits_for_counting_1 = _mm_xor_si128(partial_sign_bits_1, partial_sign_bits_upper_1);

            const __m128i odd_bits_0 = _mm_shuffle_epi8(bit_helper_0, partial_sign_bits_for_counting_0);
            const __m128i odd_bits_1 = _mm_shuffle_epi8(bit_helper_1, partial_sign_bits_for_counting_1);
            const __m128i full_sign_bits_0 = _mm_or_si128(partial_sign_bits_0, odd_bits_0);
            const __m128i full_sign_bits_1 = _mm_or_si128(partial_sign_bits_1, odd_bits_1);

            const __m128i q8_1_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_1_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_2_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_2_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_3_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_3_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_4_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_4_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;

            const __m128i q2_1_0 = _mm_set_epi64x(iq2xs_grid[gindex[1]], iq2xs_grid[gindex[0]]);
            const __m128i q2_1_1 = _mm_set_epi64x(iq2xs_grid[gindex[3]], iq2xs_grid[gindex[2]]);
            const __m128i q2_2_0 = _mm_set_epi64x(iq2xs_grid[gindex[5]], iq2xs_grid[gindex[4]]);
            const __m128i q2_2_1 = _mm_set_epi64x(iq2xs_grid[gindex[7]], iq2xs_grid[gindex[6]]);
            const __m128i q2_3_0 = _mm_set_epi64x(iq2xs_grid[gindex[9]], iq2xs_grid[gindex[8]]);
            const __m128i q2_3_1 = _mm_set_epi64x(iq2xs_grid[gindex[11]], iq2xs_grid[gindex[10]]);
            const __m128i q2_4_0 = _mm_set_epi64x(iq2xs_grid[gindex[13]], iq2xs_grid[gindex[12]]);
            const __m128i q2_4_1 = _mm_set_epi64x(iq2xs_grid[gindex[15]], iq2xs_grid[gindex[14]]);

            // AVX2 full_signs_1 is full_sign_bits_0 here
            // AVX2 full_signs_2 is full_sign_bits_1 here
            __m128i signs_0, signs_1;
            signs_0 = _mm_shuffle_epi8(full_sign_bits_0, block_sign_shuffle_1_0);
            signs_1 = _mm_shuffle_epi8(full_sign_bits_0, block_sign_shuffle_1_1);
            signs_0 = _mm_cmpeq_epi8(_mm_and_si128(signs_0, bit_selector_mask_0), bit_selector_mask_0);
            signs_1 = _mm_cmpeq_epi8(_mm_and_si128(signs_1, bit_selector_mask_1), bit_selector_mask_1);
            const __m128i q8s_1_0 = _mm_sign_epi8(q8_1_0, _mm_or_si128(signs_0, mone));
            const __m128i q8s_1_1 = _mm_sign_epi8(q8_1_1, _mm_or_si128(signs_1, mone));

            signs_0 = _mm_shuffle_epi8(full_sign_bits_0, block_sign_shuffle_2_0);
            signs_1 = _mm_shuffle_epi8(full_sign_bits_0, block_sign_shuffle_2_1);
            signs_0 = _mm_cmpeq_epi8(_mm_and_si128(signs_0, bit_selector_mask_0), bit_selector_mask_0);
            signs_1 = _mm_cmpeq_epi8(_mm_and_si128(signs_1, bit_selector_mask_1), bit_selector_mask_1);
            const __m128i q8s_2_0 = _mm_sign_epi8(q8_2_0, _mm_or_si128(signs_0, mone));
            const __m128i q8s_2_1 = _mm_sign_epi8(q8_2_1, _mm_or_si128(signs_1, mone));

            signs_0 = _mm_shuffle_epi8(full_sign_bits_1, block_sign_shuffle_1_0);
            signs_1 = _mm_shuffle_epi8(full_sign_bits_1, block_sign_shuffle_1_1);
            signs_0 = _mm_cmpeq_epi8(_mm_and_si128(signs_0, bit_selector_mask_0), bit_selector_mask_0);
            signs_1 = _mm_cmpeq_epi8(_mm_and_si128(signs_1, bit_selector_mask_1), bit_selector_mask_1);
            const __m128i q8s_3_0 = _mm_sign_epi8(q8_3_0, _mm_or_si128(signs_0, mone));
            const __m128i q8s_3_1 = _mm_sign_epi8(q8_3_1, _mm_or_si128(signs_1, mone));

            signs_0 = _mm_shuffle_epi8(full_sign_bits_1, block_sign_shuffle_2_0);
            signs_1 = _mm_shuffle_epi8(full_sign_bits_1, block_sign_shuffle_2_1);
            signs_0 = _mm_cmpeq_epi8(_mm_and_si128(signs_0, bit_selector_mask_0), bit_selector_mask_0);
            signs_1 = _mm_cmpeq_epi8(_mm_and_si128(signs_1, bit_selector_mask_1), bit_selector_mask_1);
            const __m128i q8s_4_0 = _mm_sign_epi8(q8_4_0, _mm_or_si128(signs_0, mone));
            const __m128i q8s_4_1 = _mm_sign_epi8(q8_4_1, _mm_or_si128(signs_1, mone));

            const __m128i dot1_0  = _mm_maddubs_epi16(q2_1_0, q8s_1_0);
            const __m128i dot1_1  = _mm_maddubs_epi16(q2_1_1, q8s_1_1);
            const __m128i dot2_0  = _mm_maddubs_epi16(q2_2_0, q8s_2_0);
            const __m128i dot2_1  = _mm_maddubs_epi16(q2_2_1, q8s_2_1);
            const __m128i dot3_0  = _mm_maddubs_epi16(q2_3_0, q8s_3_0);
            const __m128i dot3_1  = _mm_maddubs_epi16(q2_3_1, q8s_3_1);
            const __m128i dot4_0  = _mm_maddubs_epi16(q2_4_0, q8s_4_0);
            const __m128i dot4_1  = _mm_maddubs_epi16(q2_4_1, q8s_4_1);

            __m128i sc_tmp = _mm_shuffle_epi8(scales, get_scale_shuffle(ib32+0));
            const __m128i sc1_0 = _mm_cvtepi8_epi16(sc_tmp);
            const __m128i sc1_1 = _mm_cvtepi8_epi16(_mm_srli_si128(sc_tmp, 8));
            sc_tmp = _mm_shuffle_epi8(scales, get_scale_shuffle(ib32+1));
            const __m128i sc2_0 = _mm_cvtepi8_epi16(sc_tmp);
            const __m128i sc2_1 = _mm_cvtepi8_epi16(_mm_srli_si128(sc_tmp, 8));
            sc_tmp = _mm_shuffle_epi8(scales, get_scale_shuffle(ib32+2));
            const __m128i sc3_0 = _mm_cvtepi8_epi16(sc_tmp);
            const __m128i sc3_1 = _mm_cvtepi8_epi16(_mm_srli_si128(sc_tmp, 8));
            sc_tmp = _mm_shuffle_epi8(scales, get_scale_shuffle(ib32+3));
            const __m128i sc4_0 = _mm_cvtepi8_epi16(sc_tmp);
            const __m128i sc4_1 = _mm_cvtepi8_epi16(_mm_srli_si128(sc_tmp, 8));

            sumi1_0 = _mm_add_epi32(sumi1_0, _mm_madd_epi16(dot1_0, sc1_0));
            sumi1_1 = _mm_add_epi32(sumi1_1, _mm_madd_epi16(dot1_1, sc1_1));
            sumi2_0 = _mm_add_epi32(sumi2_0, _mm_madd_epi16(dot2_0, sc2_0));
            sumi2_1 = _mm_add_epi32(sumi2_1, _mm_madd_epi16(dot2_1, sc2_1));
            sumi1_0 = _mm_add_epi32(sumi1_0, _mm_madd_epi16(dot3_0, sc3_0));
            sumi1_1 = _mm_add_epi32(sumi1_1, _mm_madd_epi16(dot3_1, sc3_1));
            sumi2_0 = _mm_add_epi32(sumi2_0, _mm_madd_epi16(dot4_0, sc4_0));
            sumi2_1 = _mm_add_epi32(sumi2_1, _mm_madd_epi16(dot4_1, sc4_1));
        }

        accumf = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(MM256_SET_M128I(_mm_add_epi32(sumi1_1, sumi2_1), _mm_add_epi32(sumi1_0, sumi2_0)))), accumf);

    }

    *s = 0.125f * hsum_float_8(accumf);

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq2_xs_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq2_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__AVX2__)

   static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                       0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
   };

    static const uint8_t k_mask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);

    const __m256i mask1 = _mm256_loadu_si256((const __m256i*)k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i*)k_mask2);

    uint64_t aux64;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint16_t * GGML_RESTRICT signs = (const uint16_t *)(x[i].qs + QK_K/8);
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        memcpy(&aux64, x[i].scales, 8);
        const __m128i scales8 = _mm_add_epi8(_mm_slli_epi16(_mm_and_si128(_mm_set_epi64x(aux64 >> 4, aux64), m4), 1), m1);
        const __m256i scales16 = _mm256_cvtepi8_epi16(scales8); // 0 2 4 6 8 10 12 14 1 3 5 7 9 11 13 15

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q2_1 = _mm256_set_epi64x(iq2s_grid[qs[3] | ((qh[ib32+0] << 2) & 0x300)],
                                                   iq2s_grid[qs[2] | ((qh[ib32+0] << 4) & 0x300)],
                                                   iq2s_grid[qs[1] | ((qh[ib32+0] << 6) & 0x300)],
                                                   iq2s_grid[qs[0] | ((qh[ib32+0] << 8) & 0x300)]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2s_grid[qs[7] | ((qh[ib32+1] << 2) & 0x300)],
                                                   iq2s_grid[qs[6] | ((qh[ib32+1] << 4) & 0x300)],
                                                   iq2s_grid[qs[5] | ((qh[ib32+1] << 6) & 0x300)],
                                                   iq2s_grid[qs[4] | ((qh[ib32+1] << 8) & 0x300)]);
            qs += 8;

            __m256i aux256 = _mm256_set1_epi32(signs[0] | ((uint32_t) signs[1] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256,mask1), mask2);
            const __m256i s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);

            aux256 = _mm256_set1_epi32(signs[2] | ((uint32_t) signs[3] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256,mask1), mask2);
            const __m256i s2_2 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);

            signs += 4;

            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1); // blocks 2*ib32+0, 2*ib32+1
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2); // blocks 2*ib32+2, 2*ib32+3

            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_shuffle_epi8(scales16, get_scale_shuffle_k4(ib32+0)));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_shuffle_epi8(scales16, get_scale_shuffle_k4(ib32+1)));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = 0.125f * hsum_float_8(accumf);

#elif defined(__AVX__)
   static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                       0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
   };

    static const uint8_t k_mask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);

    const __m128i mask1_0 = _mm_loadu_si128((const __m128i*)k_mask1);
    const __m128i mask1_1 = _mm_loadu_si128((const __m128i*)k_mask1 + 1);
    const __m128i mask2_0 = _mm_loadu_si128((const __m128i*)k_mask2);
    const __m128i mask2_1 = _mm_loadu_si128((const __m128i*)k_mask2 + 1);

    uint64_t aux64;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint16_t * GGML_RESTRICT signs = (const uint16_t *)(x[i].qs + QK_K/8);
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        memcpy(&aux64, x[i].scales, 8);
        const __m128i scales8 = _mm_add_epi8(_mm_slli_epi16(_mm_and_si128(_mm_set_epi64x(aux64 >> 4, aux64), m4), 1), m1);
        const __m128i scales16_0 = _mm_cvtepi8_epi16(scales8);
        const __m128i scales16_1 = _mm_cvtepi8_epi16(_mm_srli_si128(scales8, 8));

        __m128i sumi1_0 = _mm_setzero_si128();
        __m128i sumi1_1 = _mm_setzero_si128();
        __m128i sumi2_0 = _mm_setzero_si128();
        __m128i sumi2_1 = _mm_setzero_si128();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m128i q8_1_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_1_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_2_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_2_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q2_1_0 = _mm_set_epi64x(iq2s_grid[qs[1] | ((qh[ib32+0] << 6) & 0x300)],
                                                  iq2s_grid[qs[0] | ((qh[ib32+0] << 8) & 0x300)]);
            const __m128i q2_1_1 = _mm_set_epi64x(iq2s_grid[qs[3] | ((qh[ib32+0] << 2) & 0x300)],
                                                  iq2s_grid[qs[2] | ((qh[ib32+0] << 4) & 0x300)]);
            const __m128i q2_2_0 = _mm_set_epi64x(iq2s_grid[qs[5] | ((qh[ib32+1] << 6) & 0x300)],
                                                  iq2s_grid[qs[4] | ((qh[ib32+1] << 8) & 0x300)]);
            const __m128i q2_2_1 = _mm_set_epi64x(iq2s_grid[qs[7] | ((qh[ib32+1] << 2) & 0x300)],
                                                  iq2s_grid[qs[6] | ((qh[ib32+1] << 4) & 0x300)]);
            qs += 8;

            __m128i aux128_0 = _mm_set1_epi32(signs[0] | ((uint32_t) signs[1] << 16));
            __m128i aux128_1 = aux128_0;
            aux128_0 = _mm_and_si128(_mm_shuffle_epi8(aux128_0,mask1_0), mask2_0);
            aux128_1 = _mm_and_si128(_mm_shuffle_epi8(aux128_1,mask1_1), mask2_1);
            const __m128i s2_1_0 = _mm_cmpeq_epi8(aux128_0, mask2_0);
            const __m128i s2_1_1 = _mm_cmpeq_epi8(aux128_1, mask2_1);
            const __m128i q8s_1_0 = _mm_sub_epi8(_mm_xor_si128(s2_1_0, q8_1_0), s2_1_0);
            const __m128i q8s_1_1 = _mm_sub_epi8(_mm_xor_si128(s2_1_1, q8_1_1), s2_1_1);

            aux128_0 = _mm_set1_epi32(signs[2] | ((uint32_t) signs[3] << 16));
            aux128_1 = aux128_0;
            aux128_0 = _mm_and_si128(_mm_shuffle_epi8(aux128_0,mask1_0), mask2_0);
            aux128_1 = _mm_and_si128(_mm_shuffle_epi8(aux128_1,mask1_1), mask2_1);
            const __m128i s2_2_0 = _mm_cmpeq_epi8(aux128_0, mask2_0);
            const __m128i s2_2_1 = _mm_cmpeq_epi8(aux128_1, mask2_1);
            const __m128i q8s_2_0 = _mm_sub_epi8(_mm_xor_si128(s2_2_0, q8_2_0), s2_2_0);
            const __m128i q8s_2_1 = _mm_sub_epi8(_mm_xor_si128(s2_2_1, q8_2_1), s2_2_1);

            signs += 4;

            const __m128i dot1_0  = _mm_maddubs_epi16(q2_1_0, q8s_1_0);
            const __m128i dot1_1  = _mm_maddubs_epi16(q2_1_1, q8s_1_1);
            const __m128i dot2_0  = _mm_maddubs_epi16(q2_2_0, q8s_2_0);
            const __m128i dot2_1  = _mm_maddubs_epi16(q2_2_1, q8s_2_1);

            const __m128i p1_0 = _mm_madd_epi16(dot1_0, _mm_shuffle_epi8(scales16_0, _mm256_extractf128_si256(get_scale_shuffle_k4(ib32+0), 0)));
            const __m128i p1_1 = _mm_madd_epi16(dot1_1, _mm_shuffle_epi8(scales16_1, _mm256_extractf128_si256(get_scale_shuffle_k4(ib32+0), 1)));
            const __m128i p2_0 = _mm_madd_epi16(dot2_0, _mm_shuffle_epi8(scales16_0, _mm256_extractf128_si256(get_scale_shuffle_k4(ib32+1), 0)));
            const __m128i p2_1 = _mm_madd_epi16(dot2_1, _mm_shuffle_epi8(scales16_1, _mm256_extractf128_si256(get_scale_shuffle_k4(ib32+1), 1)));
            sumi1_0 = _mm_add_epi32(sumi1_0, p1_0);
            sumi1_1 = _mm_add_epi32(sumi1_1, p1_1);
            sumi2_0 = _mm_add_epi32(sumi2_0, p2_0);
            sumi2_1 = _mm_add_epi32(sumi2_1, p2_1);
        }

        accumf = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(MM256_SET_M128I(_mm_add_epi32(sumi1_1, sumi2_1), _mm_add_epi32(sumi1_0, sumi2_0)))), accumf);

    }

    *s = 0.125f * hsum_float_8(accumf);

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq2_s_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

#if defined(__AVX2__)
// modchip: the 8 iq3_s grid entries of an index vector, read with 64-bit lane extracts instead of a store of the
// vector and 8 scalar reloads (the union of the stock code); the vector is the same, so the results are
// bit-identical. Single thread, L2-resident rows: P-core 0.100 -> 0.080, E-core 0.241 -> 0.194 ns/weight.
// MODCHIP_IQ3_GRID: unset = on for AVX2 builds without AVX-512 (measured on Alder Lake only), 0 = stock
// store/reload (and vpgatherdd in the panels), 1 = on.
static int mc_iq3_grid_state = -1;
static inline int mc_iq3_grid_enabled(void) {
    int v = mc_iq3_grid_state;
    if (v < 0) {
        const char * e = getenv("MODCHIP_IQ3_GRID");
#if defined(__AVX512F__)
        v = (e && e[0] != '\0' && atoi(e) != 0) ? 1 : 0;
#else
        v = (e && e[0] != '\0' && atoi(e) == 0) ? 0 : 1;
#endif
        mc_iq3_grid_state = v;
    }
    return v;
}
// modchip: ggml_mc_tls_iq_gather is set per MUL_MAT_ID task (ggml-cpu.c) when the thread runs on a P-core of a
// hybrid CPU. There vpgatherdd beats the lane extracts, on the E-cores it is the other way round (single core,
// ns/weight: P 0.080 -> 0.058, E 0.194 -> 0.339; 2P+8E all busy: 50 -> 60 weights/ns aggregate). The grid
// vectors are the same in all modes, so the results are bit-identical.
#if defined(_MSC_VER)
extern __declspec(thread) int ggml_mc_tls_iq_gather;
#else
extern __thread int ggml_mc_tls_iq_gather;
#endif
static inline int mc_iq3_gmode(void) {
    return mc_iq3_grid_enabled() ? (ggml_mc_tls_iq_gather ? 2 : 1) : 0;
}
static inline __m256i mc_iq3_grid8_tab(const uint32_t * tab, __m256i iv) {
    const __m128i lo = _mm256_castsi256_si128(iv);
    const __m128i hi = _mm256_extracti128_si256(iv, 1);
    const uint64_t l01 = (uint64_t) _mm_cvtsi128_si64(lo), l23 = (uint64_t) _mm_extract_epi64(lo, 1);
    const uint64_t h01 = (uint64_t) _mm_cvtsi128_si64(hi), h23 = (uint64_t) _mm_extract_epi64(hi, 1);
    return _mm256_setr_epi32((int) tab[(uint32_t) l01], (int) tab[l01 >> 32], (int) tab[(uint32_t) l23], (int) tab[l23 >> 32],
                             (int) tab[(uint32_t) h01], (int) tab[h01 >> 32], (int) tab[(uint32_t) h23], (int) tab[h23 >> 32]);
}
static inline __m256i mc_iq3s_grid8(__m256i iv) {
    const __m128i lo = _mm256_castsi256_si128(iv);
    const __m128i hi = _mm256_extracti128_si256(iv, 1);
    const uint64_t l01 = (uint64_t) _mm_cvtsi128_si64(lo), l23 = (uint64_t) _mm_extract_epi64(lo, 1);
    const uint64_t h01 = (uint64_t) _mm_cvtsi128_si64(hi), h23 = (uint64_t) _mm_extract_epi64(hi, 1);
    return _mm256_setr_epi32((int) iq3s_grid[(uint32_t) l01], (int) iq3s_grid[l01 >> 32],
                             (int) iq3s_grid[(uint32_t) l23], (int) iq3s_grid[l23 >> 32],
                             (int) iq3s_grid[(uint32_t) h01], (int) iq3s_grid[h01 >> 32],
                             (int) iq3s_grid[(uint32_t) h23], (int) iq3s_grid[h23 >> 32]);
}
#endif

void ggml_vec_dot_iq3_xxs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__AVX2__)

    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;
    const int gmode = mc_iq3_gmode();

    uint32_t aux32[2];

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            __m256i q2_1, q2_2;
            if (gmode == 2) {
                q2_1 = _mm256_i32gather_epi32((const int *) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) q3)), 4);
                q2_2 = _mm256_i32gather_epi32((const int *) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (q3 + 8))), 4);
            } else {
                q2_1 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                        iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
                q2_2 = _mm256_set_epi32(iq3xxs_grid[q3[15]], iq3xxs_grid[q3[14]], iq3xxs_grid[q3[13]], iq3xxs_grid[q3[12]],
                                        iq3xxs_grid[q3[11]], iq3xxs_grid[q3[10]], iq3xxs_grid[q3[9]], iq3xxs_grid[q3[8]]);
            }
            q3 += 16;
            memcpy(aux32, gas, 8); gas += 8;
            const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[0] >> 21) & 127], signs64[(aux32[0] >> 14) & 127],
                                                   signs64[(aux32[0] >>  7) & 127], signs64[(aux32[0] >>  0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                                   signs64[(aux32[1] >>  7) & 127], signs64[(aux32[1] >>  0) & 127]);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = aux32[0] >> 28;
            const uint16_t ls2 = aux32[1] >> 28;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2*ls1+1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2*ls2+1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = 0.25f * hsum_float_8(accumf);

#elif defined(__AVX__)
    const uint64_t * signs64 = (const uint64_t *)keven_signs_q2xs;

    uint32_t aux32[2];

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        __m128i sumi1_0 = _mm_setzero_si128();
        __m128i sumi1_1 = _mm_setzero_si128();
        __m128i sumi2_0 = _mm_setzero_si128();
        __m128i sumi2_1 = _mm_setzero_si128();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m128i q8_1_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_1_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_2_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_2_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q2_1_0 = _mm_set_epi32(iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            const __m128i q2_1_1 = _mm_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]]);
            q3 += 8;
            const __m128i q2_2_0 = _mm_set_epi32(iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            const __m128i q2_2_1 = _mm_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]]);
            q3 += 8;
            memcpy(aux32, gas, 8); gas += 8;
            const __m128i s2_1_0 = _mm_set_epi64x(signs64[(aux32[0] >>  7) & 127], signs64[(aux32[0] >>  0) & 127]);
            const __m128i s2_1_1 = _mm_set_epi64x(signs64[(aux32[0] >> 21) & 127], signs64[(aux32[0] >> 14) & 127]);
            const __m128i s2_2_0 = _mm_set_epi64x(signs64[(aux32[1] >>  7) & 127], signs64[(aux32[1] >>  0) & 127]);
            const __m128i s2_2_1 = _mm_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127]);
            const __m128i q8s_1_0 = _mm_sign_epi8(q8_1_0, s2_1_0);
            const __m128i q8s_1_1 = _mm_sign_epi8(q8_1_1, s2_1_1);
            const __m128i q8s_2_0 = _mm_sign_epi8(q8_2_0, s2_2_0);
            const __m128i q8s_2_1 = _mm_sign_epi8(q8_2_1, s2_2_1);
            const __m128i dot1_0  = _mm_maddubs_epi16(q2_1_0, q8s_1_0);
            const __m128i dot1_1  = _mm_maddubs_epi16(q2_1_1, q8s_1_1);
            const __m128i dot2_0  = _mm_maddubs_epi16(q2_2_0, q8s_2_0);
            const __m128i dot2_1  = _mm_maddubs_epi16(q2_2_1, q8s_2_1);
            const uint16_t ls1 = aux32[0] >> 28;
            const uint16_t ls2 = aux32[1] >> 28;
            const __m128i p1_0 = _mm_madd_epi16(dot1_0, _mm_set1_epi16(2*ls1+1));
            const __m128i p1_1 = _mm_madd_epi16(dot1_1, _mm_set1_epi16(2*ls1+1));
            const __m128i p2_0 = _mm_madd_epi16(dot2_0, _mm_set1_epi16(2*ls2+1));
            const __m128i p2_1 = _mm_madd_epi16(dot2_1, _mm_set1_epi16(2*ls2+1));
            sumi1_0 = _mm_add_epi32(sumi1_0, p1_0);
            sumi1_1 = _mm_add_epi32(sumi1_1, p1_1);
            sumi2_0 = _mm_add_epi32(sumi2_0, p2_0);
            sumi2_1 = _mm_add_epi32(sumi2_1, p2_1);
        }

        accumf = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(MM256_SET_M128I(_mm_add_epi32(sumi1_1, sumi2_1), _mm_add_epi32(sumi1_0, sumi2_0)))), accumf);

    }

    *s = 0.25f * hsum_float_8(accumf);

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq3_xxs_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq3_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__AVX2__)

   static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                       0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
   };

    static const uint8_t k_mask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m256i mask1 = _mm256_loadu_si256((const __m256i*)k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i*)k_mask2);

    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i idx_mask  = _mm256_set1_epi32(256);
    const int gmode = mc_iq3_gmode();

    typedef union {
        __m256i  vec[2];
        uint32_t index[16];
    } index_t;

    index_t idx;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint16_t * GGML_RESTRICT signs = (const uint16_t *)x[i].signs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i idx_l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)qs)); qs += 16;
            idx.vec[0] = _mm256_set1_epi32(qh[ib32+0]);
            idx.vec[1] = _mm256_set1_epi32(qh[ib32+1]);
            idx.vec[0] = _mm256_and_si256(_mm256_sllv_epi32(idx.vec[0], idx_shift), idx_mask);
            idx.vec[1] = _mm256_and_si256(_mm256_sllv_epi32(idx.vec[1], idx_shift), idx_mask);
            idx.vec[0] = _mm256_or_si256(idx.vec[0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(idx_l)));
            idx.vec[1] = _mm256_or_si256(idx.vec[1], _mm256_cvtepi16_epi32(_mm256_extractf128_si256(idx_l, 1)));

            __m256i q2_1, q2_2;
            if (gmode == 2) {
                q2_1 = _mm256_i32gather_epi32((const int *) iq3s_grid, idx.vec[0], 4);
                q2_2 = _mm256_i32gather_epi32((const int *) iq3s_grid, idx.vec[1], 4);
            } else if (gmode) {
                q2_1 = mc_iq3s_grid8(idx.vec[0]);
                q2_2 = mc_iq3s_grid8(idx.vec[1]);
            } else {
                q2_1 = _mm256_set_epi32(
                        iq3s_grid[idx.index[7]], iq3s_grid[idx.index[6]], iq3s_grid[idx.index[5]], iq3s_grid[idx.index[4]],
                        iq3s_grid[idx.index[3]], iq3s_grid[idx.index[2]], iq3s_grid[idx.index[1]], iq3s_grid[idx.index[0]]);
                q2_2 = _mm256_set_epi32(
                        iq3s_grid[idx.index[15]], iq3s_grid[idx.index[14]], iq3s_grid[idx.index[13]], iq3s_grid[idx.index[12]],
                        iq3s_grid[idx.index[11]], iq3s_grid[idx.index[10]], iq3s_grid[idx.index[ 9]], iq3s_grid[idx.index[ 8]]);
            }

            __m256i aux256 = _mm256_set1_epi32(signs[0] | (signs[1] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256,mask1), mask2);
            const __m256i s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);

            aux256 = _mm256_set1_epi32(signs[2] | (signs[3] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256,mask1), mask2);
            const __m256i s2_2 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);

            signs += 4;

            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = x[i].scales[ib32/2] & 0xf;
            const uint16_t ls2 = x[i].scales[ib32/2] >>  4;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2*ls1+1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2*ls2+1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);

    }

    *s = hsum_float_8(accumf);

#elif defined(__AVX__)
   static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                       0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
   };

    static const uint8_t k_mask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m128i mask1_0 = _mm_loadu_si128((const __m128i*)k_mask1);
    const __m128i mask1_1 = _mm_loadu_si128((const __m128i*)k_mask1 + 1);
    const __m128i mask2_0 = _mm_loadu_si128((const __m128i*)k_mask2);
    const __m128i mask2_1 = _mm_loadu_si128((const __m128i*)k_mask2 + 1);

    const __m128i idx_mul_0 = _mm_set_epi32(32, 64, 128, 256);
    const __m128i idx_mul_1 = _mm_set_epi32(2, 4, 8, 16);
    const __m128i idx_mask  = _mm_set1_epi32(256);

    typedef union {
        __m128i  vec[4];
        uint32_t index[16];
    } index_t;

    index_t idx;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint16_t * GGML_RESTRICT signs = (const uint16_t *)x[i].signs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        __m128i sumi1_0 = _mm_setzero_si128();
        __m128i sumi1_1 = _mm_setzero_si128();
        __m128i sumi2_0 = _mm_setzero_si128();
        __m128i sumi2_1 = _mm_setzero_si128();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m128i q8_1_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_1_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_2_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8_2_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i qs_tmp = _mm_loadu_si128((const __m128i *)qs);
            const __m128i idx_l_0 = _mm_cvtepu8_epi16(qs_tmp);
            const __m128i idx_l_1 = _mm_cvtepu8_epi16(_mm_srli_si128(qs_tmp, 8)); qs += 16;
            idx.vec[0] = _mm_set1_epi32(qh[ib32+0]);
            idx.vec[1] = idx.vec[0];
            idx.vec[2] = _mm_set1_epi32(qh[ib32+1]);
            idx.vec[3] = idx.vec[2];

            idx.vec[0] = _mm_and_si128(_mm_mullo_epi32(idx.vec[0], idx_mul_0), idx_mask);
            idx.vec[1] = _mm_and_si128(_mm_mullo_epi32(idx.vec[1], idx_mul_1), idx_mask);
            idx.vec[2] = _mm_and_si128(_mm_mullo_epi32(idx.vec[2], idx_mul_0), idx_mask);
            idx.vec[3] = _mm_and_si128(_mm_mullo_epi32(idx.vec[3], idx_mul_1), idx_mask);

            idx.vec[0] = _mm_or_si128(idx.vec[0], _mm_cvtepi16_epi32(idx_l_0));
            idx.vec[1] = _mm_or_si128(idx.vec[1], _mm_cvtepi16_epi32(_mm_srli_si128(idx_l_0, 8)));
            idx.vec[2] = _mm_or_si128(idx.vec[2], _mm_cvtepi16_epi32(idx_l_1));
            idx.vec[3] = _mm_or_si128(idx.vec[3], _mm_cvtepi16_epi32(_mm_srli_si128(idx_l_1, 8)));

            const __m128i q2_1_0 = _mm_set_epi32(iq3s_grid[idx.index[3]], iq3s_grid[idx.index[2]], iq3s_grid[idx.index[1]], iq3s_grid[idx.index[0]]);
            const __m128i q2_1_1 = _mm_set_epi32(iq3s_grid[idx.index[7]], iq3s_grid[idx.index[6]], iq3s_grid[idx.index[5]], iq3s_grid[idx.index[4]]);
            const __m128i q2_2_0 = _mm_set_epi32(iq3s_grid[idx.index[11]], iq3s_grid[idx.index[10]], iq3s_grid[idx.index[9]], iq3s_grid[idx.index[8]]);
            const __m128i q2_2_1 = _mm_set_epi32(iq3s_grid[idx.index[15]], iq3s_grid[idx.index[14]], iq3s_grid[idx.index[13]], iq3s_grid[idx.index[12]]);

            __m128i aux128_0 = _mm_set1_epi32(signs[0] | (signs[1] << 16));
            __m128i aux128_1 = aux128_0;
            aux128_0 = _mm_and_si128(_mm_shuffle_epi8(aux128_0,mask1_0), mask2_0);
            aux128_1 = _mm_and_si128(_mm_shuffle_epi8(aux128_1,mask1_1), mask2_1);
            const __m128i s2_1_0 = _mm_cmpeq_epi8(aux128_0, mask2_0);
            const __m128i s2_1_1 = _mm_cmpeq_epi8(aux128_1, mask2_1);
            const __m128i q8s_1_0 = _mm_sub_epi8(_mm_xor_si128(s2_1_0, q8_1_0), s2_1_0);
            const __m128i q8s_1_1 = _mm_sub_epi8(_mm_xor_si128(s2_1_1, q8_1_1), s2_1_1);

            aux128_0 = _mm_set1_epi32(signs[2] | (signs[3] << 16));
            aux128_1 = aux128_0;
            aux128_0 = _mm_and_si128(_mm_shuffle_epi8(aux128_0,mask1_0), mask2_0);
            aux128_1 = _mm_and_si128(_mm_shuffle_epi8(aux128_1,mask1_1), mask2_1);
            const __m128i s2_2_0 = _mm_cmpeq_epi8(aux128_0, mask2_0);
            const __m128i s2_2_1 = _mm_cmpeq_epi8(aux128_1, mask2_1);
            const __m128i q8s_2_0 = _mm_sub_epi8(_mm_xor_si128(s2_2_0, q8_2_0), s2_2_0);
            const __m128i q8s_2_1 = _mm_sub_epi8(_mm_xor_si128(s2_2_1, q8_2_1), s2_2_1);

            signs += 4;

            const __m128i dot1_0  = _mm_maddubs_epi16(q2_1_0, q8s_1_0);
            const __m128i dot1_1  = _mm_maddubs_epi16(q2_1_1, q8s_1_1);
            const __m128i dot2_0  = _mm_maddubs_epi16(q2_2_0, q8s_2_0);
            const __m128i dot2_1  = _mm_maddubs_epi16(q2_2_1, q8s_2_1);
            const uint16_t ls1 = x[i].scales[ib32/2] & 0xf;
            const uint16_t ls2 = x[i].scales[ib32/2] >>  4;
            const __m128i p1_0 = _mm_madd_epi16(dot1_0, _mm_set1_epi16(2*ls1+1));
            const __m128i p1_1 = _mm_madd_epi16(dot1_1, _mm_set1_epi16(2*ls1+1));
            const __m128i p2_0 = _mm_madd_epi16(dot2_0, _mm_set1_epi16(2*ls2+1));
            const __m128i p2_1 = _mm_madd_epi16(dot2_1, _mm_set1_epi16(2*ls2+1));
            sumi1_0 = _mm_add_epi32(sumi1_0, p1_0);
            sumi1_1 = _mm_add_epi32(sumi1_1, p1_1);
            sumi2_0 = _mm_add_epi32(sumi2_0, p2_0);
            sumi2_1 = _mm_add_epi32(sumi2_1, p2_1);
        }

        accumf = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(MM256_SET_M128I(_mm_add_epi32(sumi1_1, sumi2_1), _mm_add_epi32(sumi1_0, sumi2_0)))), accumf);

    }

    *s = hsum_float_8(accumf);

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq3_s_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq1_s_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    __m256 accum = _mm256_setzero_ps();
    float accum1 = 0.0f;
    const __m512i zero512 = _mm512_setzero_si512();
    for (int i = 0; i < nb; ++i) {
        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        __m512i sumi512 = _mm512_setzero_si512();
        int sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib], 0x700070007000700ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib + 1], 0x700070007000700ULL);
            qs += 8;
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx1 >> 48)], iq1s_grid[(uint16_t)(packed_idx1 >> 32)], iq1s_grid[(uint16_t)(packed_idx1 >> 16)], iq1s_grid[(uint16_t)packed_idx1]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx2 >> 48)], iq1s_grid[(uint16_t)(packed_idx2 >> 32)], iq1s_grid[(uint16_t)(packed_idx2 >> 16)], iq1s_grid[(uint16_t)packed_idx2]);
            const __m512i q1b_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q1b_1), q1b_2, 1);
            const __m512i q1_abs  = _mm512_abs_epi8(q1b_512);
            const __mmask64 neg_m = _mm512_movepi8_mask(q1b_512);
            const int16_t ls1 = 2*((qh[ib+0] >> 12) & 7) + 1;
            const int16_t ls2 = 2*((qh[ib+1] >> 12) & 7) + 1;
            const __m512i v_ls = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(ls1)), _mm256_set1_epi16(ls2), 1);

            const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(q8 + 32*ib));
            const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
            sumi512 = _mm512_add_epi32(sumi512, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
            sumi1 += (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]) * (qh[ib+0] & 0x8000 ? -1 : 1) * ls1
                   + (y[i].bsums[2*ib+2] + y[i].bsums[2*ib+3]) * (qh[ib+1] & 0x8000 ? -1 : 1) * ls2;
        }
        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const __m256i sumi256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi512), _mm512_extracti64x4_epi64(sumi512, 1));
        accum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi256), accum);
        accum1 += d * sumi1;
    }
    *s = hsum_float_8(accum) + IQ1S_DELTA * accum1;
#elif defined __AVX2__

    __m256 accum = _mm256_setzero_ps();
    float accum1 = 0;
    const __m256i ones256 = _mm256_set1_epi8(1);
    for (int i = 0; i < nb; ++i) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        __m256i sumi = _mm256_setzero_si256();
        int sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
#ifdef __BMI2__
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib], 0x700070007000700ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib + 1], 0x700070007000700ULL);
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx1 >> 48)], iq1s_grid[(uint16_t)(packed_idx1 >> 32)], iq1s_grid[(uint16_t)(packed_idx1 >> 16)], iq1s_grid[(uint16_t)packed_idx1]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx2 >> 48)], iq1s_grid[(uint16_t)(packed_idx2 >> 32)], iq1s_grid[(uint16_t)(packed_idx2 >> 16)], iq1s_grid[(uint16_t)packed_idx2]);
#else
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[qs[3] | ((qh[ib+0] >> 1) & 0x700)], iq1s_grid[qs[2] | ((qh[ib+0] << 2) & 0x700)],
                                                    iq1s_grid[qs[1] | ((qh[ib+0] << 5) & 0x700)], iq1s_grid[qs[0] | ((qh[ib+0] << 8) & 0x700)]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[qs[7] | ((qh[ib+1] >> 1) & 0x700)], iq1s_grid[qs[6] | ((qh[ib+1] << 2) & 0x700)],
                                                    iq1s_grid[qs[5] | ((qh[ib+1] << 5) & 0x700)], iq1s_grid[qs[4] | ((qh[ib+1] << 8) & 0x700)]);
#endif
            qs += 8;
            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            const __m256i dot1 = _mm256_maddubs_epi16(ones256, _mm256_sign_epi8(q8b_1, q1b_1));
            const __m256i dot2 = _mm256_maddubs_epi16(ones256, _mm256_sign_epi8(q8b_2, q1b_2));
            const int16_t ls1 = 2*((qh[ib+0] >> 12) & 7) + 1;
            const int16_t ls2 = 2*((qh[ib+1] >> 12) & 7) + 1;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(ls1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(ls2));

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p1, p2));
            sumi1 += (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]) * (qh[ib+0] & 0x8000 ? -1 : 1) * ls1
                   + (y[i].bsums[2*ib+2] + y[i].bsums[2*ib+3]) * (qh[ib+1] & 0x8000 ? -1 : 1) * ls2;
        }
        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        accum = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accum);
        accum1 += d * sumi1;

    }

    *s = hsum_float_8(accum) + IQ1S_DELTA * accum1;

#elif defined __AVX__
    __m256 accum = _mm256_setzero_ps();
    float accum1 = 0;
    for (int i = 0; i < nb; ++i) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        __m128i sumi1_0 = _mm_setzero_si128();
        __m128i sumi1_1 = _mm_setzero_si128();
        int sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const __m128i q1b_1_0 = _mm_set_epi64x(iq1s_grid[qs[1] | ((qh[ib+0] << 5) & 0x700)], iq1s_grid[qs[0] | ((qh[ib+0] << 8) & 0x700)]);
            const __m128i q1b_1_1 = _mm_set_epi64x(iq1s_grid[qs[3] | ((qh[ib+0] >> 1) & 0x700)], iq1s_grid[qs[2] | ((qh[ib+0] << 2) & 0x700)]);
            const __m128i q1b_2_0 = _mm_set_epi64x(iq1s_grid[qs[5] | ((qh[ib+1] << 5) & 0x700)], iq1s_grid[qs[4] | ((qh[ib+1] << 8) & 0x700)]);
            const __m128i q1b_2_1 = _mm_set_epi64x(iq1s_grid[qs[7] | ((qh[ib+1] >> 1) & 0x700)], iq1s_grid[qs[6] | ((qh[ib+1] << 2) & 0x700)]);
            qs += 8;
            const __m128i q8b_1_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8b_1_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8b_2_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8b_2_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;

            const __m128i dot1_0 = mul_add_epi8_sse(q1b_1_0, q8b_1_0);
            const __m128i dot1_1 = mul_add_epi8_sse(q1b_1_1, q8b_1_1);
            const __m128i dot2_0 = mul_add_epi8_sse(q1b_2_0, q8b_2_0);
            const __m128i dot2_1 = mul_add_epi8_sse(q1b_2_1, q8b_2_1);
            const int16_t ls1 = 2*((qh[ib+0] >> 12) & 7) + 1;
            const int16_t ls2 = 2*((qh[ib+1] >> 12) & 7) + 1;
            const __m128i p1_0 = _mm_madd_epi16(dot1_0, _mm_set1_epi16(ls1));
            const __m128i p1_1 = _mm_madd_epi16(dot1_1, _mm_set1_epi16(ls1));
            const __m128i p2_0 = _mm_madd_epi16(dot2_0, _mm_set1_epi16(ls2));
            const __m128i p2_1 = _mm_madd_epi16(dot2_1, _mm_set1_epi16(ls2));

            sumi1_0 = _mm_add_epi32(sumi1_0, _mm_add_epi32(p1_0, p2_0));
            sumi1_1 = _mm_add_epi32(sumi1_1, _mm_add_epi32(p1_1, p2_1));
            sumi1 += (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]) * (qh[ib+0] & 0x8000 ? -1 : 1) * ls1
                   + (y[i].bsums[2*ib+2] + y[i].bsums[2*ib+3]) * (qh[ib+1] & 0x8000 ? -1 : 1) * ls2;
        }

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        accum = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(MM256_SET_M128I(sumi1_1, sumi1_0))), accum);
        accum1 += d * sumi1;

    }

    *s = hsum_float_8(accum) + IQ1S_DELTA * accum1;

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq1_s_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq1_m_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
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

#if defined __AVX2__

    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mtwo8 = _mm256_set1_epi8(2);
    // VPSHUFB cannot cross 128-bit lanes so odd shifts go to upper half.
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;

        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        // Extract 3-bit scales (16 values)
        __m256i scales = _mm256_set1_epi64x(*(const uint64_t*)sc);
        scales = _mm256_srlv_epi64(scales, scales_shift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);

        // Indices to repeat each scale 8 times.
        __m256i scales_idx1 = _mm256_set1_epi16(0x0100);
        __m256i scales_idx2 = _mm256_add_epi8(scales_idx1, _mm256_set1_epi8(8));

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K/32; ib += 2) {
#ifdef __BMI2__
            if (ib == 0 && i + 2 < nb) {
                    }
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL)
                                       | _pdep_u64(*(const uint16_t*)(qh) & 0x7777, 0xf000f000f000f00ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL)
                                       | _pdep_u64(*(const uint16_t*)(qh + 2) & 0x7777, 0xf000f000f000f00ULL);
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx1 >> 48)], iq1s_grid[(uint16_t)(packed_idx1 >> 32)], iq1s_grid[(uint16_t)(packed_idx1 >> 16)], iq1s_grid[(uint16_t)packed_idx1]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx2 >> 48)], iq1s_grid[(uint16_t)(packed_idx2 >> 32)], iq1s_grid[(uint16_t)(packed_idx2 >> 16)], iq1s_grid[(uint16_t)packed_idx2]);

            // Convert signs to bytes 0x81 (negative) or 0x01 (positive)
            const uint64_t delta_sign = _pdep_u64(*(const uint32_t*)(qh) & 0x88888888, 0xf0f0f0f0f0f0f0f0ULL);
            const __m256i delta1 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_set1_epi32(delta_sign)));
            const __m256i delta2 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_set1_epi32(delta_sign >> 32)));
#else
            const __m256i q1b_1 = _mm256_set_epi64x(
                    iq1s_grid[qs[3] | (((uint16_t)qh[1] << 4) & 0x700)], iq1s_grid[qs[2] | (((uint16_t)qh[1] << 8) & 0x700)],
                    iq1s_grid[qs[1] | (((uint16_t)qh[0] << 4) & 0x700)], iq1s_grid[qs[0] | (((uint16_t)qh[0] << 8) & 0x700)]
            );
            const __m256i q1b_2 = _mm256_set_epi64x(
                    iq1s_grid[qs[7] | (((uint16_t)qh[3] << 4) & 0x700)], iq1s_grid[qs[6] | (((uint16_t)qh[3] << 8) & 0x700)],
                    iq1s_grid[qs[5] | (((uint16_t)qh[2] << 4) & 0x700)], iq1s_grid[qs[4] | (((uint16_t)qh[2] << 8) & 0x700)]
            );

            const __m256i delta1 = _mm256_set_epi64x(qh[1] & 0x80 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[1] & 0x08 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[0] & 0x80 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[0] & 0x08 ? 0xffffffffffffffff : 0x0101010101010101);
            const __m256i delta2 = _mm256_set_epi64x(qh[3] & 0x80 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[3] & 0x08 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[2] & 0x80 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[2] & 0x08 ? 0xffffffffffffffff : 0x0101010101010101);
#endif
            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            const __m256i dot1 = mul_add_epi8(q1b_1, q8b_1);
            const __m256i dot2 = mul_add_epi8(q1b_2, q8b_2);
            const __m256i dot3 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_1, delta1));
            const __m256i dot4 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_2, delta2));

            __m256i scale1 = _mm256_shuffle_epi8(scales, scales_idx1);
            __m256i scale2 = _mm256_shuffle_epi8(scales, scales_idx2);

            scales_idx1 = _mm256_add_epi8(scales_idx1, mtwo8);
            scales_idx2 = _mm256_add_epi8(scales_idx2, mtwo8);

            const __m256i p1 = _mm256_madd_epi16(dot1, scale1);
            const __m256i p2 = _mm256_madd_epi16(dot2, scale2);
            const __m256i p3 = _mm256_madd_epi16(dot3, scale1);
            const __m256i p4 = _mm256_madd_epi16(dot4, scale2);

            sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1, p2));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(p3, p4));

            qs += 8; qh += 4;
        }

        const __m256 d = _mm256_set1_ps(y[i].d * GGML_CPU_FP16_TO_FP32(scale.f16));

        accum1 = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi1), accum1);
        accum2 = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi2), accum2);
    }

    *s = hsum_float_8(accum1) + IQ1M_DELTA * hsum_float_8(accum2);

#elif defined __AVX__
    const __m128i mask = _mm_set1_epi16(0x7);
    const __m128i mone = _mm_set1_epi16(1);

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;

        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

        __m128i sumi1_0 = _mm_setzero_si128();
        __m128i sumi1_1 = _mm_setzero_si128();
        __m128i sumi2_0 = _mm_setzero_si128();
        __m128i sumi2_1 = _mm_setzero_si128();
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const __m128i q1b_1_0 = _mm_set_epi64x(
                    iq1s_grid[qs[1] | (((uint16_t)qh[0] << 4) & 0x700)], iq1s_grid[qs[0] | (((uint16_t)qh[0] << 8) & 0x700)]);
            const __m128i q1b_1_1 = _mm_set_epi64x(
                    iq1s_grid[qs[3] | (((uint16_t)qh[1] << 4) & 0x700)], iq1s_grid[qs[2] | (((uint16_t)qh[1] << 8) & 0x700)]);
            const __m128i q1b_2_0 = _mm_set_epi64x(
                    iq1s_grid[qs[5] | (((uint16_t)qh[2] << 4) & 0x700)], iq1s_grid[qs[4] | (((uint16_t)qh[2] << 8) & 0x700)]);
            const __m128i q1b_2_1 = _mm_set_epi64x(
                    iq1s_grid[qs[7] | (((uint16_t)qh[3] << 4) & 0x700)], iq1s_grid[qs[6] | (((uint16_t)qh[3] << 8) & 0x700)]);
            const __m128i q8b_1_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8b_1_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8b_2_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8b_2_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;

            const __m128i dot1_0 = mul_add_epi8_sse(q1b_1_0, q8b_1_0);
            const __m128i dot1_1 = mul_add_epi8_sse(q1b_1_1, q8b_1_1);
            const __m128i dot2_0 = mul_add_epi8_sse(q1b_2_0, q8b_2_0);
            const __m128i dot2_1 = mul_add_epi8_sse(q1b_2_1, q8b_2_1);

            const __m128i delta1_0 = _mm_set_epi64x(qh[0] & 0x80 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[0] & 0x08 ? 0xffffffffffffffff : 0x0101010101010101);
            const __m128i delta1_1 = _mm_set_epi64x(qh[1] & 0x80 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[1] & 0x08 ? 0xffffffffffffffff : 0x0101010101010101);
            const __m128i delta2_0 = _mm_set_epi64x(qh[2] & 0x80 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[2] & 0x08 ? 0xffffffffffffffff : 0x0101010101010101);
            const __m128i delta2_1 = _mm_set_epi64x(qh[3] & 0x80 ? 0xffffffffffffffff : 0x0101010101010101,
                                                     qh[3] & 0x08 ? 0xffffffffffffffff : 0x0101010101010101);

            const __m128i dot3_0 = mul_add_epi8_sse(delta1_0, q8b_1_0);
            const __m128i dot3_1 = mul_add_epi8_sse(delta1_1, q8b_1_1);
            const __m128i dot4_0 = mul_add_epi8_sse(delta2_0, q8b_2_0);
            const __m128i dot4_1 = mul_add_epi8_sse(delta2_1, q8b_2_1);

            __m128i scale1_0 = _mm_set1_epi16(sc[ib/2] >> 0);
            __m128i scale1_1 = _mm_set1_epi16(sc[ib/2] >> 3);
            __m128i scale2_0 = _mm_set1_epi16(sc[ib/2] >> 6);
            __m128i scale2_1 = _mm_set1_epi16(sc[ib/2] >> 9);

            scale1_0 = _mm_add_epi16(_mm_slli_epi16(_mm_and_si128(scale1_0, mask), 1), mone);
            scale1_1 = _mm_add_epi16(_mm_slli_epi16(_mm_and_si128(scale1_1, mask), 1), mone);
            scale2_0 = _mm_add_epi16(_mm_slli_epi16(_mm_and_si128(scale2_0, mask), 1), mone);
            scale2_1 = _mm_add_epi16(_mm_slli_epi16(_mm_and_si128(scale2_1, mask), 1), mone);
            const __m128i p1_0 = _mm_madd_epi16(dot1_0, scale1_0);
            const __m128i p1_1 = _mm_madd_epi16(dot1_1, scale1_1);
            const __m128i p2_0 = _mm_madd_epi16(dot2_0, scale2_0);
            const __m128i p2_1 = _mm_madd_epi16(dot2_1, scale2_1);
            const __m128i p3_0 = _mm_madd_epi16(dot3_0, scale1_0);
            const __m128i p3_1 = _mm_madd_epi16(dot3_1, scale1_1);
            const __m128i p4_0 = _mm_madd_epi16(dot4_0, scale2_0);
            const __m128i p4_1 = _mm_madd_epi16(dot4_1, scale2_1);

            sumi1_0 = _mm_add_epi32(sumi1_0, _mm_add_epi32(p1_0, p2_0));
            sumi1_1 = _mm_add_epi32(sumi1_1, _mm_add_epi32(p1_1, p2_1));
            sumi2_0 = _mm_add_epi32(sumi2_0, _mm_add_epi32(p3_0, p4_0));
            sumi2_1 = _mm_add_epi32(sumi2_1, _mm_add_epi32(p3_1, p4_1));

            qs += 8; qh += 4;
        }

        const __m256 d = _mm256_set1_ps(y[i].d * GGML_CPU_FP16_TO_FP32(scale.f16));

        accum1 = _mm256_add_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(MM256_SET_M128I(sumi1_1, sumi1_0))), accum1);
        accum2 = _mm256_add_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(MM256_SET_M128I(sumi2_1, sumi2_0))), accum2);
    }

    *s = hsum_float_8(accum1) + IQ1M_DELTA * hsum_float_8(accum2);

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    UNUSED(scale);
    ggml_vec_dot_iq1_m_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

void ggml_vec_dot_iq4_nl_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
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

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const __m128i lut128      = _mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80));
    const __m512i lut512      = _mm512_broadcast_i32x4(lut128);
    const __m512i m4b512      = _mm512_set1_epi8(0x0f);
    const __m512i zero512     = _mm512_setzero_si512();
    const __m512i bias128_512 = _mm512_set1_epi8((char) 0x80);
    const bool nt_pf = ggml_cpu_nt_stream_active;

    __m512 acc = _mm512_setzero_ps();
    for (; ib + 1 < nb; ib += 2) {
        if (nt_pf && ib + 16 < nb) {
            _mm_prefetch((const char *) &x[ib + 16], _MM_HINT_NTA);
        }
        const __m128i q4_0  = _mm_loadu_si128((const __m128i *) x[ib + 0].qs);
        const __m128i q4_1  = _mm_loadu_si128((const __m128i *) x[ib + 1].qs);
        const __m256i nib0  = MM256_SET_M128I(_mm_srli_epi16(q4_0, 4), q4_0);
        const __m256i nib1  = MM256_SET_M128I(_mm_srli_epi16(q4_1, 4), q4_1);
        const __m512i nib01 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(nib0), nib1, 1), m4b512);
        const __m512i u01   = _mm512_shuffle_epi8(lut512, nib01);
        const __m512i qy01  = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y[ib + 0].qs)),
                _mm256_loadu_si256((const __m256i *) y[ib + 1].qs), 1);
        const __m512i p01   = _mm512_sub_epi32(
                _mm512_dpbusd_epi32(zero512, u01, qy01),
                _mm512_dpbusd_epi32(zero512, bias128_512, qy01));
        const __m512 sc01   = mc_insertf32x8_hi(
                _mm512_castps256_ps512(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib + 0].d) * GGML_CPU_FP16_TO_FP32(y[ib + 0].d))),
                _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ib + 1].d) * GGML_CPU_FP16_TO_FP32(y[ib + 1].d)));
        acc = _mm512_fmadd_ps(sc01, _mm512_cvtepi32_ps(p01), acc);
    }
    sumf = hsum_float_16(acc);

#elif defined(__AVXVNNI__) && defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
    const bool nt_pf = ggml_cpu_nt_stream_active;
    const __m128i lut128 = _mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80));
    const __m256i lut256 = _mm256_set_m128i(lut128, lut128);
    const __m256i bias128 = _mm256_set1_epi8((char) 0x80);
    const __m256i zero256 = _mm256_setzero_si256();
    const __m128i m4b128  = _mm_set1_epi8(0x0f);

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();
    for (; ib + 1 < nb; ib += 2) {
        if (nt_pf && ib + 16 < nb) {
            _mm_prefetch((const char *) &x[ib + 16], _MM_HINT_NTA);
        }
        const __m128i q0 = _mm_loadu_si128((const __m128i *) x[ib + 0].qs);
        const __m128i q1 = _mm_loadu_si128((const __m128i *) x[ib + 1].qs);
        const __m256i u0 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q0, 4), m4b128), _mm_and_si128(q0, m4b128)));
        const __m256i u1 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q1, 4), m4b128), _mm_and_si128(q1, m4b128)));
        const __m256i q8_0 = _mm256_loadu_si256((const __m256i *) y[ib + 0].qs);
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) y[ib + 1].qs);
        const __m256i p0 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, u0, q8_0), _mm256_dpbusd_avx_epi32(zero256, bias128, q8_0));
        const __m256i p1 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, u1, q8_1), _mm256_dpbusd_avx_epi32(zero256, bias128, q8_1));
        accum1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(y[ib + 0].d) * _cvtsh_ss(x[ib + 0].d)), _mm256_cvtepi32_ps(p0), accum1);
        accum2 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(y[ib + 1].d) * _cvtsh_ss(x[ib + 1].d)), _mm256_cvtepi32_ps(p1), accum2);
    }
    for (; ib < nb; ++ib) {
        const __m128i q0 = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m256i u0 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q0, 4), m4b128), _mm_and_si128(q0, m4b128)));
        const __m256i q8_0 = _mm256_loadu_si256((const __m256i *) y[ib].qs);
        const __m256i p0 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, u0, q8_0), _mm256_dpbusd_avx_epi32(zero256, bias128, q8_0));
        accum1 = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(y[ib].d) * _cvtsh_ss(x[ib].d)), _mm256_cvtepi32_ps(p0), accum1);
    }

    sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));

#elif defined __AVX2__

    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    const __m128i m4b  = _mm_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();
    for (; ib + 1 < nb; ib += 2) {
        const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*)x[ib + 0].qs);
        const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*)x[ib + 1].qs);
        const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *)y[ib + 0].qs);
        const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *)y[ib + 1].qs);
        const __m256i q4b_1 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                              _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
        const __m256i q4b_2 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                              _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
        const __m256i p16_1 = mul_add_epi8(q4b_1, q8b_1);
        const __m256i p16_2 = mul_add_epi8(q4b_2, q8b_2);
        const __m256i p_1 = _mm256_madd_epi16(p16_1, mone);
        const __m256i p_2 = _mm256_madd_epi16(p16_2, mone);
        accum1 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib + 0].d)*GGML_CPU_FP16_TO_FP32(x[ib + 0].d)),
                _mm256_cvtepi32_ps(p_1), accum1);
        accum2 = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[ib + 1].d)*GGML_CPU_FP16_TO_FP32(x[ib + 1].d)),
                _mm256_cvtepi32_ps(p_2), accum2);
    }

    sumf = hsum_float_8(_mm256_add_ps(accum1, accum2));

#elif defined __AVX__
    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    const __m128i m4b  = _mm_set1_epi8(0x0f);

    __m256 accum = _mm256_setzero_ps();
    for (; ib + 1 < nb; ib += 2) {
        const __m128i q4bits_1 = _mm_loadu_si128((const __m128i *)x[ib + 0].qs);
        const __m128i q4bits_2 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);
        const __m128i q8b_1_0 = _mm_loadu_si128((const __m128i *)y[ib + 0].qs);
        const __m128i q8b_1_1 = _mm_loadu_si128((const __m128i *)y[ib + 0].qs + 1);
        const __m128i q8b_2_0 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs);
        const __m128i q8b_2_1 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs + 1);

        const __m128i q4b_1_0 = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b));
        const __m128i q4b_1_1 = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b));
        const __m128i q4b_2_0 = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b));
        const __m128i q4b_2_1 = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b));

        const __m256 p = mul_sum_i8_quad_float(q4b_1_0, q4b_1_1, q4b_2_0, q4b_2_1, q8b_1_0, q8b_1_1, q8b_2_0, q8b_2_1);
        const __m256 deltas = quad_fp16_delta_float(x[ib].d, y[ib].d, x[ib + 1].d, y[ib + 1].d);
        accum = _mm256_add_ps(_mm256_mul_ps(deltas, p), accum);
    }

    sumf = hsum_float_8(accum);

#endif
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

void ggml_vec_dot_iq4_xs_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

#if defined __AVX2__

    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    const __m128i m4b  = _mm_set1_epi8(0x0f);

    __m256 accum = _mm256_setzero_ps();
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        uint16_t sh = x[ibl].scales_h;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*)qs);  qs += 16;
            const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*)qs);  qs += 16;
            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q4b_1 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                                  _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
            const __m256i q4b_2 = MM256_SET_M128I(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                                  _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
            const __m256i p16_1 = mul_add_epi8(q4b_1, q8b_1);
            const __m256i p16_2 = mul_add_epi8(q4b_2, q8b_2);
            const int16_t ls1 = ((x[ibl].scales_l[ib/2] & 0xf) | ((sh << 4) & 0x30)) - 32;
            const int16_t ls2 = ((x[ibl].scales_l[ib/2] >>  4) | ((sh << 2) & 0x30)) - 32;
            sh >>= 4;
            const __m256i p_1 = _mm256_madd_epi16(p16_1, _mm256_set1_epi16(ls1));
            const __m256i p_2 = _mm256_madd_epi16(p16_2, _mm256_set1_epi16(ls2));
            sumi1 = _mm256_add_epi32(p_1, sumi1);
            sumi2 = _mm256_add_epi32(p_2, sumi2);
        }
        accum = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ibl].d)*y[ibl].d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accum);
    }

    *s = hsum_float_8(accum);

#elif defined __AVX__
    const __m128i values128 = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    const __m128i m4b  = _mm_set1_epi8(0x0f);

    __m256 accum = _mm256_setzero_ps();
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        uint16_t sh = x[ibl].scales_h;
        __m128i sumi1_0 = _mm_setzero_si128();
        __m128i sumi1_1 = _mm_setzero_si128();
        __m128i sumi2_0 = _mm_setzero_si128();
        __m128i sumi2_1 = _mm_setzero_si128();
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const __m128i q4bits_1 = _mm_loadu_si128((const __m128i *)qs); qs += 16;
            const __m128i q4bits_2 = _mm_loadu_si128((const __m128i *)qs); qs += 16;
            const __m128i q8b_1_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8b_1_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8b_2_0 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q8b_2_1 = _mm_loadu_si128((const __m128i *)q8); q8 += 16;
            const __m128i q4b_1_0 = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b));
            const __m128i q4b_1_1 = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b));
            const __m128i q4b_2_0 = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b));
            const __m128i q4b_2_1 = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b));
            const __m128i p16_1_0 = mul_add_epi8_sse(q4b_1_0, q8b_1_0);
            const __m128i p16_1_1 = mul_add_epi8_sse(q4b_1_1, q8b_1_1);
            const __m128i p16_2_0 = mul_add_epi8_sse(q4b_2_0, q8b_2_0);
            const __m128i p16_2_1 = mul_add_epi8_sse(q4b_2_1, q8b_2_1);
            const int16_t ls1 = ((x[ibl].scales_l[ib/2] & 0xf) | ((sh << 4) & 0x30)) - 32;
            const int16_t ls2 = ((x[ibl].scales_l[ib/2] >>  4) | ((sh << 2) & 0x30)) - 32;
            sh >>= 4;
            const __m128i p_1_0 = _mm_madd_epi16(p16_1_0, _mm_set1_epi16(ls1));
            const __m128i p_1_1 = _mm_madd_epi16(p16_1_1, _mm_set1_epi16(ls1));
            const __m128i p_2_0 = _mm_madd_epi16(p16_2_0, _mm_set1_epi16(ls2));
            const __m128i p_2_1 = _mm_madd_epi16(p16_2_1, _mm_set1_epi16(ls2));
            sumi1_0 = _mm_add_epi32(p_1_0, sumi1_0);
            sumi1_1 = _mm_add_epi32(p_1_1, sumi1_1);
            sumi2_0 = _mm_add_epi32(p_2_0, sumi2_0);
            sumi2_1 = _mm_add_epi32(p_2_1, sumi2_1);
        }
        __m128i sumi12_0 = _mm_add_epi32(sumi1_0, sumi2_0);
        __m128i sumi12_1 = _mm_add_epi32(sumi1_1, sumi2_1);
        accum = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ibl].d)*y[ibl].d),
                _mm256_cvtepi32_ps(MM256_SET_M128I(sumi12_1, sumi12_0))), accum);
    }

    *s = hsum_float_8(accum);

#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_iq4_xs_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

// modchip: iq4_ks (ik_llama.cpp). vx is one whole row: its f32 scale, then the blocks. Same products as iq4_xs; the value
// table of a sub-block is kvalues_iq4nl or kvalues_iq4nl + 4 (bit 0 of its scale byte), its scale (byte & 254) - 127.
void ggml_vec_dot_iq4_ks_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

#if defined __AVX2__
    float d;
    memcpy(&d, vx, sizeof(float));
    const block_iq4_ks * GGML_RESTRICT x = (const block_iq4_ks *) ((const char *) vx + sizeof(float));
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    __m128i values128[2];
    values128[0] = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
    values128[1] = _mm_add_epi8(values128[0], _mm_set1_epi8(4));
    const __m128i m4b  = _mm_set1_epi8(0x0f);

    __m256 accum = _mm256_setzero_ps();
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint8_t s1 = x[ibl].scales[ib], s2 = x[ibl].scales[ib+1];
            const __m128i v1 = values128[s1 & 1], v2 = values128[s2 & 1];
            const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*)qs);  qs += 16;
            const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*)qs);  qs += 16;
            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q4b_1 = MM256_SET_M128I(_mm_shuffle_epi8(v1, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                                  _mm_shuffle_epi8(v1, _mm_and_si128(q4bits_1, m4b)));
            const __m256i q4b_2 = MM256_SET_M128I(_mm_shuffle_epi8(v2, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                                  _mm_shuffle_epi8(v2, _mm_and_si128(q4bits_2, m4b)));
            const __m256i p16_1 = mul_add_epi8(q4b_1, q8b_1);
            const __m256i p16_2 = mul_add_epi8(q4b_2, q8b_2);
            const __m256i p_1 = _mm256_madd_epi16(p16_1, _mm256_set1_epi16((int16_t) ((s1 & 254) - 127)));
            const __m256i p_2 = _mm256_madd_epi16(p16_2, _mm256_set1_epi16((int16_t) ((s2 & 254) - 127)));
            sumi1 = _mm256_add_epi32(p_1, sumi1);
            sumi2 = _mm256_add_epi32(p_2, sumi2);
        }
        accum = _mm256_fmadd_ps(_mm256_set1_ps(y[ibl].d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accum);
    }

    *s = d * hsum_float_8(accum);
#else
    ggml_vec_dot_iq4_ks_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}

// modchip: iq3_ks and iq3_k (ik_llama.cpp), see block_iq3_ks / block_iq3_k. A 3-bit code and the bit of its value table
// are one index into the 16 bytes of kvalues_iq3nl: one vpshufb gives the values of 32 weights.
// b: the 32 bytes with the 2-bit fields of the group, f: the field, h: the 32 qh bytes, g: the group (its bit of qh)
#if defined __AVX2__
static inline __m256i mc_iq3k_index(const __m256i b, const int f, const __m256i h, const int g) {
    const __m256i c  = _mm256_and_si256(_mm256_srli_epi16(b, 2 * f), _mm256_set1_epi8(3));
    const __m256i hb = _mm256_and_si256(g >= 2 ? _mm256_srli_epi16(h, g - 2) : _mm256_slli_epi16(h, 2 - g), _mm256_set1_epi8(4));
    return _mm256_or_si256(c, hb);
}
#endif

// modchip: the formats of ik_llama.cpp added after iq4_ks have one AVX2 kernel each, for one weight row and K <= 4
// activation columns: the values of a block are decoded once for all columns. The single dot product is the K = 1
// case and the 1x2/1x3/1x4/1x8 kernels are the same code, so their results are identical bit for bit (the integer sums
// are exact, the float steps of a column do not depend on K).
#if defined __AVX2__
#if defined(__AVXVNNI__)
#define MC_IK_DPWSSD(acc, a, b) _mm256_dpwssd_avx_epi32((acc), (a), (b))
#else
#define MC_IK_DPWSSD(acc, a, b) _mm256_add_epi32((acc), _mm256_madd_epi16((a), (b)))
#endif
// sumi[k] += scale * sum(v * q8 of column k) for the 32 weights at offset off of block ibl
#define MC_IK_COLS(v, vls, off)                                                                             \
    do {                                                                                                    \
        const __m256i av_ = _mm256_sign_epi8((v), (v));                                                     \
        for (int k = 0; k < K; ++k) {                                                                       \
            const int8_t * q8_ = ((const block_q8_K *) vy[k])[ibl].qs + (off);                              \
            const __m256i sy_ = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) q8_), (v));           \
            sumi[k] = MC_IK_DPWSSD(sumi[k], _mm256_maddubs_epi16(av_, sy_), (vls));                         \
        }                                                                                                   \
    } while (0)
// the K <= 4 cases of a kernel; more columns go 4 at a time
#define MC_IK_DEFINE_1XK(NAME, CORE)                                                                        \
static void NAME##_1xK(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,                       \
        const void * const * GGML_RESTRICT vy, int K) {                                                     \
    for (; K > 4; K -= 4, s += 4, vy += 4) {                                                                \
        CORE(n, s, vx, vy, 4);                                                                              \
    }                                                                                                       \
    if (K == 4) {                                                                                           \
        CORE(n, s, vx, vy, 4);                                                                              \
    } else if (K == 3) {                                                                                    \
        CORE(n, s, vx, vy, 3);                                                                              \
    } else if (K == 2) {                                                                                    \
        CORE(n, s, vx, vy, 2);                                                                              \
    } else if (K == 1) {                                                                                    \
        CORE(n, s, vx, vy, 1);                                                                              \
    }                                                                                                       \
}

// 5-bit codes through two 16-entry tables without vpblendvb (slow on the E-cores): vpshufb gives 0 for an index with
// bit 7 set, so the 5th bit goes to bit 7 of the index of the first table and its complement to the second, and the
// two results are or-ed (the lookups of ik_llama.cpp). n: the low 4 bits (bits 4..7 clear), h: bit 7 = the 5th bit.
static inline __attribute__((always_inline)) __m256i mc_ik_lut5(const __m256i T0, const __m256i T1, const __m256i n, const __m256i h) {
    const __m256i m80 = _mm256_set1_epi8((char) 0x80);
    const __m256i i0  = _mm256_or_si256(n, _mm256_and_si256(h, m80));
    return _mm256_or_si256(_mm256_shuffle_epi8(T0, i0), _mm256_shuffle_epi8(T1, _mm256_xor_si256(i0, m80)));
}

// 6-bit codes through four 16-entry tables the same way. h4, h5: bit 7 = bit 4 / bit 5 of the code
static inline __attribute__((always_inline)) __m256i mc_ik_lut6(const __m256i * T, const __m256i n, const __m256i h4, const __m256i h5) {
    const __m256i m80 = _mm256_set1_epi8((char) 0x80);
    const __m256i a  = _mm256_or_si256(n, _mm256_and_si256(h4, m80));   // bit 7 set: not for the tables 0 and 2
    const __m256i na = _mm256_xor_si256(a, m80);
    const __m256i b  = _mm256_and_si256(h5, m80);                       // bit 7 set: not for the tables 0 and 1
    const __m256i nb = _mm256_xor_si256(b, m80);
    return _mm256_or_si256(_mm256_or_si256(_mm256_shuffle_epi8(T[0], _mm256_or_si256(a,  b)),  _mm256_shuffle_epi8(T[1], _mm256_or_si256(na, b))),
                           _mm256_or_si256(_mm256_shuffle_epi8(T[2], _mm256_or_si256(a,  nb)), _mm256_shuffle_epi8(T[3], _mm256_or_si256(na, nb))));
}

// vx is one whole row: its f16 scale, then the blocks
static inline __attribute__((always_inline)) void mc_iq3_ks_q8_K_core(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    ggml_half dh;
    memcpy(&dh, vx, sizeof(dh));
    const float d = GGML_CPU_FP16_TO_FP32(dh);
    const block_iq3_ks * GGML_RESTRICT x = (const block_iq3_ks *) ((const char *) vx + sizeof(ggml_half));
    const int nb = n / QK_K;
    const __m256i T = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_iq3nl));

    __m256 accum[4];
    for (int k = 0; k < K; ++k) {
        accum[k] = _mm256_setzero_ps();
    }
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint32_t extra = x[ibl].extra;
        const __m256i h = _mm256_loadu_si256((const __m256i *) x[ibl].qh);
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = (int) (((x[ibl].scales[ib%4] >> 4*(ib/4)) & 0xf) | (((extra >> ib) & 1) << 4)) - 16;
            const __m256i b   = _mm256_loadu_si256((const __m256i *) (x[ibl].qs + 32*(ib/4)));
            const __m256i idx = _mm256_or_si256(mc_iq3k_index(b, ib%4, h, ib), _mm256_set1_epi8((char) (8*((extra >> (8 + ib)) & 1))));
            const __m256i v   = _mm256_shuffle_epi8(T, idx);
            const __m256i vls = _mm256_set1_epi16((int16_t) ls);
            MC_IK_COLS(v, vls, 32*ib);
        }
        for (int k = 0; k < K; ++k) {
            accum[k] = _mm256_fmadd_ps(_mm256_set1_ps(((const block_q8_K *) vy[k])[ibl].d), _mm256_cvtepi32_ps(sumi[k]), accum[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = d * hsum_float_8(accum[k]);
    }
}
MC_IK_DEFINE_1XK(ggml_vec_dot_iq3_ks_q8_K, mc_iq3_ks_q8_K_core)

static inline __attribute__((always_inline)) void mc_iq3_k_q8_K_core(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    const block_iq3_k * GGML_RESTRICT x = vx;
    const int nb = n / QK_K;
    const __m256i T = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_iq3nl));

    __m256 accum[4];
    for (int k = 0; k < K; ++k) {
        accum[k] = _mm256_setzero_ps();
    }
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint32_t extra = x[ibl].extra, sh = x[ibl].scales_h;
        const __m256i h = _mm256_loadu_si256((const __m256i *) x[ibl].qh);
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const int ls1 = (2*(x[ibl].scales_l[ib32] & 0xf) + 1) * (((sh >> (2*ib32    )) & 1) ? -1 : 1);
            const int ls2 = (2*(x[ibl].scales_l[ib32] >>  4) + 1) * (((sh >> (2*ib32 + 1)) & 1) ? -1 : 1);
            const __m256i b   = _mm256_loadu_si256((const __m256i *) (x[ibl].qs + 32*(ib32/4)));
            const __m256i tb  = MM256_SET_M128I(_mm_set1_epi8((char) (8*((extra >> (2*ib32 + 1)) & 1))), _mm_set1_epi8((char) (8*((extra >> (2*ib32)) & 1))));
            const __m256i v   = _mm256_shuffle_epi8(T, _mm256_or_si256(mc_iq3k_index(b, ib32%4, h, ib32), tb));
            const __m256i vls = MM256_SET_M128I(_mm_set1_epi16((int16_t) ls2), _mm_set1_epi16((int16_t) ls1));
            MC_IK_COLS(v, vls, 32*ib32);
        }
        const float dx = GGML_CPU_FP16_TO_FP32(x[ibl].d);
        for (int k = 0; k < K; ++k) {
            accum[k] = _mm256_fmadd_ps(_mm256_set1_ps(dx * ((const block_q8_K *) vy[k])[ibl].d), _mm256_cvtepi32_ps(sumi[k]), accum[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(accum[k]);
    }
}
MC_IK_DEFINE_1XK(ggml_vec_dot_iq3_k_q8_K, mc_iq3_k_q8_K_core)
#endif // __AVX2__

// the single dot products of these formats
#if defined __AVX2__
#define MC_IK_DEFINE_DOT(NAME, CORE)                                                                        \
void NAME(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx,              \
        const void * GGML_RESTRICT vy, size_t by, int nrc) {                                                \
    assert(nrc == 1);                                                                                       \
    UNUSED(nrc);                                                                                            \
    UNUSED(bx);                                                                                             \
    UNUSED(by);                                                                                             \
    UNUSED(bs);                                                                                             \
    assert(n % QK_K == 0);                                                                                  \
    const void * y1 = vy;                                                                                   \
    CORE(n, s, vx, &y1, 1);                                                                                 \
}
#else
#define MC_IK_DEFINE_DOT(NAME, CORE)                                                                        \
void NAME(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx,              \
        const void * GGML_RESTRICT vy, size_t by, int nrc) {                                                \
    NAME##_generic(n, s, bs, vx, bx, vy, by, nrc);                                                          \
}
#endif
MC_IK_DEFINE_DOT(ggml_vec_dot_iq3_ks_q8_K, mc_iq3_ks_q8_K_core)
MC_IK_DEFINE_DOT(ggml_vec_dot_iq3_k_q8_K, mc_iq3_k_q8_K_core)

// iq5_ks, see block_iq5_ks. vx is one whole row: its f32 scale, then the blocks
#if defined __AVX2__
static inline __attribute__((always_inline)) void mc_iq5_ks_q8_K_core(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    float d;
    memcpy(&d, vx, sizeof(float));
    const block_iq5_ks * GGML_RESTRICT x = (const block_iq5_ks *) ((const char *) vx + sizeof(float));
    const int nb = n / QK_K;
    const __m256i T0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_iq5nl));
    const __m256i T1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (kvalues_iq5nl + 16)));
    const __m256i m4b = _mm256_set1_epi8(0x0f);

    __m256 accum[4];
    for (int k = 0; k < K; ++k) {
        accum[k] = _mm256_setzero_ps();
    }
    for (int ibl = 0; ibl < nb; ++ibl) {
        const __m256i h = _mm256_loadu_si256((const __m256i *) x[ibl].qh);
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }
        for (int j = 0; j < QK_K/64; ++j) {
            const uint8_t s1 = x[ibl].scales[2*j], s2 = x[ibl].scales[2*j+1];
            const __m256i b = _mm256_loadu_si256((const __m256i *) (x[ibl].qs + 32*j));
            const __m256i l = _mm256_and_si256(b, m4b);
            const __m256i u = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4b);
            const __m256i vl = _mm256_add_epi8(mc_ik_lut5(T0, T1, l, _mm256_slli_epi16(h, 7 - 2*j)), _mm256_set1_epi8((char) (2 * (s1 & 1))));
            const __m256i vu = _mm256_add_epi8(mc_ik_lut5(T0, T1, u, _mm256_slli_epi16(h, 6 - 2*j)), _mm256_set1_epi8((char) (2 * (s2 & 1))));
            const __m256i vls1 = _mm256_set1_epi16((int16_t) ((s1 & 254) - 127));
            const __m256i vls2 = _mm256_set1_epi16((int16_t) ((s2 & 254) - 127));
            MC_IK_COLS(vl, vls1, 64*j);
            MC_IK_COLS(vu, vls2, 64*j + 32);
        }
        for (int k = 0; k < K; ++k) {
            accum[k] = _mm256_fmadd_ps(_mm256_set1_ps(((const block_q8_K *) vy[k])[ibl].d), _mm256_cvtepi32_ps(sumi[k]), accum[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = d * hsum_float_8(accum[k]);
    }
}
MC_IK_DEFINE_1XK(ggml_vec_dot_iq5_ks_q8_K, mc_iq5_ks_q8_K_core)

// iq4_k, see block_iq4_k: the two halves of a 32-group have their own value table (kvalues_iq4nl or kvalues_iq4nl + 4)
// and their own 6-bit scale
static inline __attribute__((always_inline)) void mc_iq4_k_q8_K_core(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    const block_iq4_k * GGML_RESTRICT x = vx;
    const int nb = n / QK_K;
    __m128i values128[2];
    values128[0] = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
    values128[1] = _mm_add_epi8(values128[0], _mm_set1_epi8(4));
    const __m128i m4b = _mm_set1_epi8(0x0f);

    __m256 accum[4];
    for (int k = 0; k < K; ++k) {
        accum[k] = _mm256_setzero_ps();
    }
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint32_t extra = x[ibl].extra;
        uint32_t sch;
        memcpy(&sch, x[ibl].scales_h, sizeof(sch));
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const uint8_t l = x[ibl].scales_l[ib];
            const int ls1 = (int) ((l & 0xf) | (((sch >> (4*ib    )) & 3) << 4)) - 32;
            const int ls2 = (int) ((l >>  4) | (((sch >> (4*ib + 2)) & 3) << 4)) - 32;
            const __m128i b = _mm_loadu_si128((const __m128i *) (x[ibl].qs + 16*ib));
            const __m256i v = MM256_SET_M128I(_mm_shuffle_epi8(values128[(extra >> (2*ib + 1)) & 1], _mm_and_si128(_mm_srli_epi16(b, 4), m4b)),
                                              _mm_shuffle_epi8(values128[(extra >> (2*ib    )) & 1], _mm_and_si128(b, m4b)));
            const __m256i vls = MM256_SET_M128I(_mm_set1_epi16((int16_t) ls2), _mm_set1_epi16((int16_t) ls1));
            MC_IK_COLS(v, vls, 32*ib);
        }
        const float dx = GGML_CPU_FP16_TO_FP32(x[ibl].d);
        for (int k = 0; k < K; ++k) {
            accum[k] = _mm256_fmadd_ps(_mm256_set1_ps(dx * ((const block_q8_K *) vy[k])[ibl].d), _mm256_cvtepi32_ps(sumi[k]), accum[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(accum[k]);
    }
}
MC_IK_DEFINE_1XK(ggml_vec_dot_iq4_k_q8_K, mc_iq4_k_q8_K_core)
#endif // __AVX2__
MC_IK_DEFINE_DOT(ggml_vec_dot_iq5_ks_q8_K, mc_iq5_ks_q8_K_core)
MC_IK_DEFINE_DOT(ggml_vec_dot_iq4_k_q8_K, mc_iq4_k_q8_K_core)

// iq5_k, see block_iq5_k
#if defined __AVX2__
static inline __attribute__((always_inline)) void mc_iq5_k_q8_K_core(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    const block_iq5_k * GGML_RESTRICT x = vx;
    const int nb = n / QK_K;
    const __m256i T0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_iq5nl));
    const __m256i T1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (kvalues_iq5nl + 16)));
    const __m256i m4b = _mm256_set1_epi8(0x0f);

    __m256 accum[4];
    for (int k = 0; k < K; ++k) {
        accum[k] = _mm256_setzero_ps();
    }
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint32_t extra = x[ibl].extra;
        uint32_t sch;
        memcpy(&sch, x[ibl].scales_h, sizeof(sch));
        const __m256i h = _mm256_loadu_si256((const __m256i *) x[ibl].qh);
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }
        for (int j = 0; j < QK_K/64; ++j) {
            // sub-blocks 4j, 4j + 1 (low nibbles) and 4j + 2, 4j + 3 (high nibbles)
            int ls[4];
            for (int q = 0; q < 4; ++q) {
                const int t = 4*j + q;
                ls[q] = (int) (((x[ibl].scales_l[t/2] >> 4*(t%2)) & 0xf) | (((sch >> 2*t) & 3) << 4)) - 32;
            }
            const uint32_t e = extra >> 4*j;
            const __m256i b = _mm256_loadu_si256((const __m256i *) (x[ibl].qs + 32*j));
            const __m256i l = _mm256_and_si256(b, m4b);
            const __m256i u = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4b);
            const __m256i vl = _mm256_add_epi8(mc_ik_lut5(T0, T1, l, _mm256_slli_epi16(h, 7 - 2*j)),
                                               MM256_SET_M128I(_mm_set1_epi8((char) (2 * ((e >> 1) & 1))), _mm_set1_epi8((char) (2 * (e & 1)))));
            const __m256i vu = _mm256_add_epi8(mc_ik_lut5(T0, T1, u, _mm256_slli_epi16(h, 6 - 2*j)),
                                               MM256_SET_M128I(_mm_set1_epi8((char) (2 * ((e >> 3) & 1))), _mm_set1_epi8((char) (2 * ((e >> 2) & 1)))));
            const __m256i vls1 = MM256_SET_M128I(_mm_set1_epi16((int16_t) ls[1]), _mm_set1_epi16((int16_t) ls[0]));
            const __m256i vls2 = MM256_SET_M128I(_mm_set1_epi16((int16_t) ls[3]), _mm_set1_epi16((int16_t) ls[2]));
            MC_IK_COLS(vl, vls1, 64*j);
            MC_IK_COLS(vu, vls2, 64*j + 32);
        }
        const float dx = GGML_CPU_FP16_TO_FP32(x[ibl].d);
        for (int k = 0; k < K; ++k) {
            accum[k] = _mm256_fmadd_ps(_mm256_set1_ps(dx * ((const block_q8_K *) vy[k])[ibl].d), _mm256_cvtepi32_ps(sumi[k]), accum[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(accum[k]);
    }
}
MC_IK_DEFINE_1XK(ggml_vec_dot_iq5_k_q8_K, mc_iq5_k_q8_K_core)
#endif // __AVX2__
MC_IK_DEFINE_DOT(ggml_vec_dot_iq5_k_q8_K, mc_iq5_k_q8_K_core)

// iq6_k, see block_iq6_k
#if defined __AVX2__
static inline __attribute__((always_inline)) void mc_iq6_k_q8_K_core(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    const block_iq6_k * GGML_RESTRICT x = vx;
    const int nb = n / QK_K;
    __m256i T[4];
    for (int k = 0; k < 4; ++k) {
        T[k] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (kvalues_iq6nl + 16*k)));
    }
    const __m256i m4b = _mm256_set1_epi8(0x0f);

    __m256 accum[4];
    for (int k = 0; k < K; ++k) {
        accum[k] = _mm256_setzero_ps();
    }
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint32_t extra = x[ibl].extra;
        const int8_t * sc = x[ibl].scales;
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }
        for (int j = 0; j < QK_K/64; ++j) {
            // sub-blocks 4j, 4j + 1 (low nibbles) and 4j + 2, 4j + 3 (high nibbles)
            const uint32_t e = extra >> 4*j;
            const int sf = 4*(j%2);
            const __m256i h = _mm256_loadu_si256((const __m256i *) (x[ibl].qh + 32*(j/2)));
            const __m256i b = _mm256_loadu_si256((const __m256i *) (x[ibl].qs + 32*j));
            const __m256i l = _mm256_and_si256(b, m4b);
            const __m256i u = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4b);
            const __m256i vl = _mm256_add_epi8(mc_ik_lut6(T, l, _mm256_slli_epi16(h, 7 - sf), _mm256_slli_epi16(h, 6 - sf)),
                                               MM256_SET_M128I(_mm_set1_epi8((char) ((e >> 1) & 1)), _mm_set1_epi8((char) (e & 1))));
            const __m256i vu = _mm256_add_epi8(mc_ik_lut6(T, u, _mm256_slli_epi16(h, 5 - sf), _mm256_slli_epi16(h, 4 - sf)),
                                               MM256_SET_M128I(_mm_set1_epi8((char) ((e >> 3) & 1)), _mm_set1_epi8((char) ((e >> 2) & 1))));
            const __m256i vls1 = MM256_SET_M128I(_mm_set1_epi16(sc[4*j + 1]), _mm_set1_epi16(sc[4*j + 0]));
            const __m256i vls2 = MM256_SET_M128I(_mm_set1_epi16(sc[4*j + 3]), _mm_set1_epi16(sc[4*j + 2]));
            MC_IK_COLS(vl, vls1, 64*j);
            MC_IK_COLS(vu, vls2, 64*j + 32);
        }
        const float dx = GGML_CPU_FP16_TO_FP32(x[ibl].d);
        for (int k = 0; k < K; ++k) {
            accum[k] = _mm256_fmadd_ps(_mm256_set1_ps(dx * ((const block_q8_K *) vy[k])[ibl].d), _mm256_cvtepi32_ps(sumi[k]), accum[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(accum[k]);
    }
}
MC_IK_DEFINE_1XK(ggml_vec_dot_iq6_k_q8_K, mc_iq6_k_q8_K_core)
#endif // __AVX2__
MC_IK_DEFINE_DOT(ggml_vec_dot_iq6_k_q8_K, mc_iq6_k_q8_K_core)

// iq2_ks, see block_iq2_ks. vx is one whole row: its f16 scale, then the blocks. A 2-bit code and the bit of its value
// table are one index into the 8 bytes of kvalues_iq2nl: one vpshufb gives the values of 32 weights.
#if defined __AVX2__
static inline __attribute__((always_inline)) void mc_iq2_ks_q8_K_core(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    ggml_half dh;
    memcpy(&dh, vx, sizeof(dh));
    const float d = GGML_CPU_FP16_TO_FP32(dh);
    const block_iq2_ks * GGML_RESTRICT x = (const block_iq2_ks *) ((const char *) vx + sizeof(ggml_half));
    const int nb = n / QK_K;
    const __m256i T  = _mm256_broadcastsi128_si256(_mm_loadl_epi64((const __m128i *) kvalues_iq2nl));
    const __m256i m3 = _mm256_set1_epi8(3);

    __m256 accum[4];
    for (int k = 0; k < K; ++k) {
        accum[k] = _mm256_setzero_ps();
    }
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint32_t extra = x[ibl].extra;
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = (int) (((x[ibl].scales[ib/2] >> 4*(ib%2)) & 0xf) | (((extra >> (8 + ib)) & 1) << 4)) - 16;
            const __m256i b   = _mm256_loadu_si256((const __m256i *) (x[ibl].qs + 32*(ib/4)));
            const __m256i idx = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 2*(ib%4)), m3), _mm256_set1_epi8((char) (4*((extra >> ib) & 1))));
            const __m256i v   = _mm256_shuffle_epi8(T, idx);
            const __m256i vls = _mm256_set1_epi16((int16_t) ls);
            MC_IK_COLS(v, vls, 32*ib);
        }
        for (int k = 0; k < K; ++k) {
            accum[k] = _mm256_fmadd_ps(_mm256_set1_ps(((const block_q8_K *) vy[k])[ibl].d), _mm256_cvtepi32_ps(sumi[k]), accum[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = d * hsum_float_8(accum[k]);
    }
}
MC_IK_DEFINE_1XK(ggml_vec_dot_iq2_ks_q8_K, mc_iq2_ks_q8_K_core)
#endif // __AVX2__
MC_IK_DEFINE_DOT(ggml_vec_dot_iq2_ks_q8_K, mc_iq2_ks_q8_K_core)

// iq2_k, see block_iq2_k: the two halves of a 32-group have their own value table and their own scale
#if defined __AVX2__
static inline __attribute__((always_inline)) void mc_iq2_k_q8_K_core(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    const block_iq2_k * GGML_RESTRICT x = vx;
    const int nb = n / QK_K;
    const __m256i T  = _mm256_broadcastsi128_si256(_mm_loadl_epi64((const __m128i *) kvalues_iq2nl));
    const __m256i m3 = _mm256_set1_epi8(3);

    __m256 accum[4];
    for (int k = 0; k < K; ++k) {
        accum[k] = _mm256_setzero_ps();
    }
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint32_t extra = x[ibl].extra;
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const int ls1 = (int) (x[ibl].scales[ib32] & 0xf) - 8;
            const int ls2 = (int) (x[ibl].scales[ib32] >>  4) - 8;
            const __m256i b   = _mm256_loadu_si256((const __m256i *) (x[ibl].qs + 32*(ib32/4)));
            const __m256i tb  = MM256_SET_M128I(_mm_set1_epi8((char) (4*((extra >> (2*ib32 + 1)) & 1))), _mm_set1_epi8((char) (4*((extra >> (2*ib32)) & 1))));
            const __m256i v   = _mm256_shuffle_epi8(T, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 2*(ib32%4)), m3), tb));
            const __m256i vls = MM256_SET_M128I(_mm_set1_epi16((int16_t) ls2), _mm_set1_epi16((int16_t) ls1));
            MC_IK_COLS(v, vls, 32*ib32);
        }
        const float dx = GGML_CPU_FP16_TO_FP32(x[ibl].d);
        for (int k = 0; k < K; ++k) {
            accum[k] = _mm256_fmadd_ps(_mm256_set1_ps(dx * ((const block_q8_K *) vy[k])[ibl].d), _mm256_cvtepi32_ps(sumi[k]), accum[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(accum[k]);
    }
}
MC_IK_DEFINE_1XK(ggml_vec_dot_iq2_k_q8_K, mc_iq2_k_q8_K_core)
#endif // __AVX2__
MC_IK_DEFINE_DOT(ggml_vec_dot_iq2_k_q8_K, mc_iq2_k_q8_K_core)

// iq2_kl, see block_iq2_kl. vx is one whole row: its f16 scale, then the blocks. The 16 bytes of qs of two sub-blocks
// go to the two halves of a register (low and high nibbles); the first and the second value of the 32 pairs come from
// two 5-bit lookups (mc_ik_lut5) and are interleaved: 4 vpshufb for 64 weights.
#if defined __AVX2__
static inline __attribute__((always_inline)) void mc_iq2_kl_q8_K_core(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    ggml_half dh;
    memcpy(&dh, vx, sizeof(dh));
    const float d = GGML_CPU_FP16_TO_FP32(dh);
    const block_iq2_kl * GGML_RESTRICT x = (const block_iq2_kl *) ((const char *) vx + sizeof(ggml_half));
    const int nb = n / QK_K;
    const __m256i F0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_iq2kl));
    const __m256i F1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (kvalues_iq2kl + 16)));
    const __m256i S0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (kvalues_iq2kl + 32)));
    const __m256i S1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) (kvalues_iq2kl + 48)));
    const __m256i m4b = _mm256_set1_epi8(0x0f);

    __m256 accum[4];
    for (int k = 0; k < K; ++k) {
        accum[k] = _mm256_setzero_ps();
    }
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint32_t sh = x[ibl].scales_h;
        const __m128i q  = _mm_loadu_si128((const __m128i *) x[ibl].qh);
        const __m256i hq = MM256_SET_M128I(_mm_srli_epi16(q, 1), q);       // bit 2m of a byte: sub-block 2m / 2m + 1
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }
        for (int m = 0; m < QK_K/64; ++m) {
            const int s1 = 2*m, s2 = 2*m + 1;
            const int ls1 = (int) (((x[ibl].scales_l[s1%4] >> 4*(s1/4)) & 0xf) | (((sh >> 2*s1) & 3) << 4)) - 32;
            const int ls2 = (int) (((x[ibl].scales_l[s2%4] >> 4*(s2/4)) & 0xf) | (((sh >> 2*s2) & 3) << 4)) - 32;
            const __m128i c  = _mm_loadu_si128((const __m128i *) (x[ibl].qs + 16*m));
            const __m256i nb5 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(c, 4), c), m4b);
            const __m256i hb = _mm256_slli_epi16(hq, 7 - 2*m);
            const __m256i vF = mc_ik_lut5(F0, F1, nb5, hb);
            const __m256i vS = mc_ik_lut5(S0, S1, nb5, hb);
            const __m256i lo = _mm256_unpacklo_epi8(vF, vS);                // the first 16 weights of the two sub-blocks
            const __m256i hi = _mm256_unpackhi_epi8(vF, vS);
            const __m256i v1 = _mm256_permute2x128_si256(lo, hi, 0x20);
            const __m256i v2 = _mm256_permute2x128_si256(lo, hi, 0x31);
            const __m256i vls1 = _mm256_set1_epi16((int16_t) ls1);
            const __m256i vls2 = _mm256_set1_epi16((int16_t) ls2);
            MC_IK_COLS(v1, vls1, 64*m);
            MC_IK_COLS(v2, vls2, 64*m + 32);
        }
        for (int k = 0; k < K; ++k) {
            accum[k] = _mm256_fmadd_ps(_mm256_set1_ps(((const block_q8_K *) vy[k])[ibl].d), _mm256_cvtepi32_ps(sumi[k]), accum[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = d * hsum_float_8(accum[k]);
    }
}
MC_IK_DEFINE_1XK(ggml_vec_dot_iq2_kl_q8_K, mc_iq2_kl_q8_K_core)
#endif // __AVX2__
MC_IK_DEFINE_DOT(ggml_vec_dot_iq2_kl_q8_K, mc_iq2_kl_q8_K_core)
// MC_IK_NEW_FORMATS

// =================================================================================================
// Register-Stationary Multi-Column SIMD Kernels
// Unpacks each quantized weight block ONCE in AVX-512BW ZMM registers and multiplies against K columns
// =================================================================================================

void ggml_vec_dot_iq1_s_q8_K_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(_WIN32)
    ggml_vec_dot_iq1_s_q8_K_1x4(n, s,     vx, vy);
    ggml_vec_dot_iq1_s_q8_K_1x4(n, s + 4, vx, vy + 4);
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const int nb = n / QK_K;
    const block_iq1_s * GGML_RESTRICT x = (const block_iq1_s *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    const block_q8_K * GGML_RESTRICT y3 = (const block_q8_K *)vy[3];
    const block_q8_K * GGML_RESTRICT y4 = (const block_q8_K *)vy[4];
    const block_q8_K * GGML_RESTRICT y5 = (const block_q8_K *)vy[5];
    const block_q8_K * GGML_RESTRICT y6 = (const block_q8_K *)vy[6];
    const block_q8_K * GGML_RESTRICT y7 = (const block_q8_K *)vy[7];
    __m256 acc0 = _mm256_setzero_ps(); float acc1_0 = 0.0f;
    __m256 acc1 = _mm256_setzero_ps(); float acc1_1 = 0.0f;
    __m256 acc2 = _mm256_setzero_ps(); float acc1_2 = 0.0f;
    __m256 acc3 = _mm256_setzero_ps(); float acc1_3 = 0.0f;
    __m256 acc4 = _mm256_setzero_ps(); float acc1_4 = 0.0f;
    __m256 acc5 = _mm256_setzero_ps(); float acc1_5 = 0.0f;
    __m256 acc6 = _mm256_setzero_ps(); float acc1_6 = 0.0f;
    __m256 acc7 = _mm256_setzero_ps(); float acc1_7 = 0.0f;
    const __m512i zero512 = _mm512_setzero_si512();

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;
        __m512i sumi0 = _mm512_setzero_si512(); int sumi1_0 = 0;
        __m512i sumi1 = _mm512_setzero_si512(); int sumi1_1 = 0;
        __m512i sumi2 = _mm512_setzero_si512(); int sumi1_2 = 0;
        __m512i sumi3 = _mm512_setzero_si512(); int sumi1_3 = 0;
        __m512i sumi4 = _mm512_setzero_si512(); int sumi1_4 = 0;
        __m512i sumi5 = _mm512_setzero_si512(); int sumi1_5 = 0;
        __m512i sumi6 = _mm512_setzero_si512(); int sumi1_6 = 0;
        __m512i sumi7 = _mm512_setzero_si512(); int sumi1_7 = 0;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib], 0x700070007000700ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib + 1], 0x700070007000700ULL);
            qs += 8;
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx1 >> 48)], iq1s_grid[(uint16_t)(packed_idx1 >> 32)], iq1s_grid[(uint16_t)(packed_idx1 >> 16)], iq1s_grid[(uint16_t)packed_idx1]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx2 >> 48)], iq1s_grid[(uint16_t)(packed_idx2 >> 32)], iq1s_grid[(uint16_t)(packed_idx2 >> 16)], iq1s_grid[(uint16_t)packed_idx2]);
            const __m512i q1b_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q1b_1), q1b_2, 1);
            const __m512i q1_abs  = _mm512_abs_epi8(q1b_512);
            const __mmask64 neg_m = _mm512_movepi8_mask(q1b_512);
            const int16_t ls1 = 2*((qh[ib+0] >> 12) & 7) + 1;
            const int16_t ls2 = 2*((qh[ib+1] >> 12) & 7) + 1;
            const __m512i v_ls = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(ls1)), _mm256_set1_epi16(ls2), 1);
            const int dsign1 = (qh[ib+0] & 0x8000 ? -1 : 1) * ls1;
            const int dsign2 = (qh[ib+1] & 0x8000 ? -1 : 1) * ls2;
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_0 += (y0[i].bsums[2*ib+0] + y0[i].bsums[2*ib+1]) * dsign1 + (y0[i].bsums[2*ib+2] + y0[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_1 += (y1[i].bsums[2*ib+0] + y1[i].bsums[2*ib+1]) * dsign1 + (y1[i].bsums[2*ib+2] + y1[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_2 += (y2[i].bsums[2*ib+0] + y2[i].bsums[2*ib+1]) * dsign1 + (y2[i].bsums[2*ib+2] + y2[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y3[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi3 = _mm512_add_epi32(sumi3, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_3 += (y3[i].bsums[2*ib+0] + y3[i].bsums[2*ib+1]) * dsign1 + (y3[i].bsums[2*ib+2] + y3[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y4[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi4 = _mm512_add_epi32(sumi4, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_4 += (y4[i].bsums[2*ib+0] + y4[i].bsums[2*ib+1]) * dsign1 + (y4[i].bsums[2*ib+2] + y4[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y5[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi5 = _mm512_add_epi32(sumi5, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_5 += (y5[i].bsums[2*ib+0] + y5[i].bsums[2*ib+1]) * dsign1 + (y5[i].bsums[2*ib+2] + y5[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y6[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi6 = _mm512_add_epi32(sumi6, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_6 += (y6[i].bsums[2*ib+0] + y6[i].bsums[2*ib+1]) * dsign1 + (y6[i].bsums[2*ib+2] + y6[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y7[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi7 = _mm512_add_epi32(sumi7, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_7 += (y7[i].bsums[2*ib+0] + y7[i].bsums[2*ib+1]) * dsign1 + (y7[i].bsums[2*ib+2] + y7[i].bsums[2*ib+3]) * dsign2;
            }
        }
        {
            const float d0 = y0[i].d * dx;
            const __m256i s256_0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s256_0), acc0);
            acc1_0 += d0 * sumi1_0;
        }
        {
            const float d1 = y1[i].d * dx;
            const __m256i s256_1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(s256_1), acc1);
            acc1_1 += d1 * sumi1_1;
        }
        {
            const float d2 = y2[i].d * dx;
            const __m256i s256_2 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2), _mm512_extracti64x4_epi64(sumi2, 1));
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(s256_2), acc2);
            acc1_2 += d2 * sumi1_2;
        }
        {
            const float d3 = y3[i].d * dx;
            const __m256i s256_3 = _mm256_add_epi32(_mm512_castsi512_si256(sumi3), _mm512_extracti64x4_epi64(sumi3, 1));
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), _mm256_cvtepi32_ps(s256_3), acc3);
            acc1_3 += d3 * sumi1_3;
        }
        {
            const float d4 = y4[i].d * dx;
            const __m256i s256_4 = _mm256_add_epi32(_mm512_castsi512_si256(sumi4), _mm512_extracti64x4_epi64(sumi4, 1));
            acc4 = _mm256_fmadd_ps(_mm256_set1_ps(d4), _mm256_cvtepi32_ps(s256_4), acc4);
            acc1_4 += d4 * sumi1_4;
        }
        {
            const float d5 = y5[i].d * dx;
            const __m256i s256_5 = _mm256_add_epi32(_mm512_castsi512_si256(sumi5), _mm512_extracti64x4_epi64(sumi5, 1));
            acc5 = _mm256_fmadd_ps(_mm256_set1_ps(d5), _mm256_cvtepi32_ps(s256_5), acc5);
            acc1_5 += d5 * sumi1_5;
        }
        {
            const float d6 = y6[i].d * dx;
            const __m256i s256_6 = _mm256_add_epi32(_mm512_castsi512_si256(sumi6), _mm512_extracti64x4_epi64(sumi6, 1));
            acc6 = _mm256_fmadd_ps(_mm256_set1_ps(d6), _mm256_cvtepi32_ps(s256_6), acc6);
            acc1_6 += d6 * sumi1_6;
        }
        {
            const float d7 = y7[i].d * dx;
            const __m256i s256_7 = _mm256_add_epi32(_mm512_castsi512_si256(sumi7), _mm512_extracti64x4_epi64(sumi7, 1));
            acc7 = _mm256_fmadd_ps(_mm256_set1_ps(d7), _mm256_cvtepi32_ps(s256_7), acc7);
            acc1_7 += d7 * sumi1_7;
        }
    }
    s[0] = hsum_float_8(acc0) + IQ1S_DELTA * acc1_0;
    s[1] = hsum_float_8(acc1) + IQ1S_DELTA * acc1_1;
    s[2] = hsum_float_8(acc2) + IQ1S_DELTA * acc1_2;
    s[3] = hsum_float_8(acc3) + IQ1S_DELTA * acc1_3;
    s[4] = hsum_float_8(acc4) + IQ1S_DELTA * acc1_4;
    s[5] = hsum_float_8(acc5) + IQ1S_DELTA * acc1_5;
    s[6] = hsum_float_8(acc6) + IQ1S_DELTA * acc1_6;
    s[7] = hsum_float_8(acc7) + IQ1S_DELTA * acc1_7;
#else
    for (int k = 0; k < 8; ++k) ggml_vec_dot_iq1_s_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_iq2_xxs_q8_K_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(_WIN32)
    ggml_vec_dot_iq2_xxs_q8_K_1x4(n, s,     vx, vy);
    ggml_vec_dot_iq2_xxs_q8_K_1x4(n, s + 4, vx, vy + 4);
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const int nb = n / QK_K;
    const block_iq2_xxs * GGML_RESTRICT x = (const block_iq2_xxs *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    const block_q8_K * GGML_RESTRICT y3 = (const block_q8_K *)vy[3];
    const block_q8_K * GGML_RESTRICT y4 = (const block_q8_K *)vy[4];
    const block_q8_K * GGML_RESTRICT y5 = (const block_q8_K *)vy[5];
    const block_q8_K * GGML_RESTRICT y6 = (const block_q8_K *)vy[6];
    const block_q8_K * GGML_RESTRICT y7 = (const block_q8_K *)vy[7];
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    __m256 acc4 = _mm256_setzero_ps();
    __m256 acc5 = _mm256_setzero_ps();
    __m256 acc6 = _mm256_setzero_ps();
    __m256 acc7 = _mm256_setzero_ps();
    const __m512i zero512 = _mm512_setzero_si512();
    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        __m512i sumi0 = _mm512_setzero_si512();
        __m512i sumi1 = _mm512_setzero_si512();
        __m512i sumi2 = _mm512_setzero_si512();
        __m512i sumi3 = _mm512_setzero_si512();
        __m512i sumi4 = _mm512_setzero_si512();
        __m512i sumi5 = _mm512_setzero_si512();
        __m512i sumi6 = _mm512_setzero_si512();
        __m512i sumi7 = _mm512_setzero_si512();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            memcpy(aux32, q2, 4*sizeof(uint32_t)); q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]], iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]], iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
            const __m512i q2_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q2_1), q2_2, 1);

            const uint64_t s56 = ((uint64_t)(aux32[1] & 0x0fffffffu)) | (((uint64_t)(aux32[3] & 0x0fffffffu)) << 28);
            uint64_t m64 = _pdep_u64(s56, 0x7f7f7f7f7f7f7f7fULL);
            uint64_t p = m64 ^ (m64 >> 4);
            p ^= (p >> 2);
            p ^= (p >> 1);
            m64 |= (p & 0x0101010101010101ULL) << 7;
            const __mmask64 neg_m = (__mmask64)m64;

            const uint16_t ls1 = 2*(aux32[1] >> 28) + 1;
            const uint16_t ls2 = 2*(aux32[3] >> 28) + 1;
            const __m512i v_ls = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(ls1)), _mm256_set1_epi16(ls2), 1);
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y3[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi3 = _mm512_add_epi32(sumi3, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y4[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi4 = _mm512_add_epi32(sumi4, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y5[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi5 = _mm512_add_epi32(sumi5, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y6[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi6 = _mm512_add_epi32(sumi6, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y7[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi7 = _mm512_add_epi32(sumi7, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
        }
        {
            const __m256i s256_0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y0[i].d), _mm256_cvtepi32_ps(s256_0), acc0);
        }
        {
            const __m256i s256_1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y1[i].d), _mm256_cvtepi32_ps(s256_1), acc1);
        }
        {
            const __m256i s256_2 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2), _mm512_extracti64x4_epi64(sumi2, 1));
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y2[i].d), _mm256_cvtepi32_ps(s256_2), acc2);
        }
        {
            const __m256i s256_3 = _mm256_add_epi32(_mm512_castsi512_si256(sumi3), _mm512_extracti64x4_epi64(sumi3, 1));
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y3[i].d), _mm256_cvtepi32_ps(s256_3), acc3);
        }
        {
            const __m256i s256_4 = _mm256_add_epi32(_mm512_castsi512_si256(sumi4), _mm512_extracti64x4_epi64(sumi4, 1));
            acc4 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y4[i].d), _mm256_cvtepi32_ps(s256_4), acc4);
        }
        {
            const __m256i s256_5 = _mm256_add_epi32(_mm512_castsi512_si256(sumi5), _mm512_extracti64x4_epi64(sumi5, 1));
            acc5 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y5[i].d), _mm256_cvtepi32_ps(s256_5), acc5);
        }
        {
            const __m256i s256_6 = _mm256_add_epi32(_mm512_castsi512_si256(sumi6), _mm512_extracti64x4_epi64(sumi6, 1));
            acc6 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y6[i].d), _mm256_cvtepi32_ps(s256_6), acc6);
        }
        {
            const __m256i s256_7 = _mm256_add_epi32(_mm512_castsi512_si256(sumi7), _mm512_extracti64x4_epi64(sumi7, 1));
            acc7 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y7[i].d), _mm256_cvtepi32_ps(s256_7), acc7);
        }
    }
    s[0] = 0.125f * hsum_float_8(acc0);
    s[1] = 0.125f * hsum_float_8(acc1);
    s[2] = 0.125f * hsum_float_8(acc2);
    s[3] = 0.125f * hsum_float_8(acc3);
    s[4] = 0.125f * hsum_float_8(acc4);
    s[5] = 0.125f * hsum_float_8(acc5);
    s[6] = 0.125f * hsum_float_8(acc6);
    s[7] = 0.125f * hsum_float_8(acc7);
#else
    for (int k = 0; k < 8; ++k) ggml_vec_dot_iq2_xxs_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_iq1_m_q8_K_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(_WIN32)
    ggml_vec_dot_iq1_m_q8_K_1x4(n, s,     vx, vy);
    ggml_vec_dot_iq1_m_q8_K_1x4(n, s + 4, vx, vy + 4);
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const int nb = n / QK_K;
    const block_iq1_m * GGML_RESTRICT x = (const block_iq1_m *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    const block_q8_K * GGML_RESTRICT y3 = (const block_q8_K *)vy[3];
    const block_q8_K * GGML_RESTRICT y4 = (const block_q8_K *)vy[4];
    const block_q8_K * GGML_RESTRICT y5 = (const block_q8_K *)vy[5];
    const block_q8_K * GGML_RESTRICT y6 = (const block_q8_K *)vy[6];
    const block_q8_K * GGML_RESTRICT y7 = (const block_q8_K *)vy[7];
    __m256 acc1_0 = _mm256_setzero_ps(), acc2_0 = _mm256_setzero_ps();
    __m256 acc1_1 = _mm256_setzero_ps(), acc2_1 = _mm256_setzero_ps();
    __m256 acc1_2 = _mm256_setzero_ps(), acc2_2 = _mm256_setzero_ps();
    __m256 acc1_3 = _mm256_setzero_ps(), acc2_3 = _mm256_setzero_ps();
    __m256 acc1_4 = _mm256_setzero_ps(), acc2_4 = _mm256_setzero_ps();
    __m256 acc1_5 = _mm256_setzero_ps(), acc2_5 = _mm256_setzero_ps();
    __m256 acc1_6 = _mm256_setzero_ps(), acc2_6 = _mm256_setzero_ps();
    __m256 acc1_7 = _mm256_setzero_ps(), acc2_7 = _mm256_setzero_ps();
    iq1m_scale_t scale;
    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mtwo8 = _mm256_set1_epi8(2);
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);

    for (int i = 0; i < nb; ++i) {
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const float dx = GGML_CPU_FP16_TO_FP32(scale.f16);

        __m256i scales = _mm256_set1_epi64x(*(const uint64_t*)sc);
        scales = _mm256_srlv_epi64(scales, scales_shift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);

        __m256i scales_idx1 = _mm256_set1_epi16(0x0100);
        __m256i scales_idx2 = _mm256_add_epi8(scales_idx1, _mm256_set1_epi8(8));
        __m512i sumi1_0 = _mm512_setzero_si512(), sumi2_0 = _mm512_setzero_si512();
        __m512i sumi1_1 = _mm512_setzero_si512(), sumi2_1 = _mm512_setzero_si512();
        __m512i sumi1_2 = _mm512_setzero_si512(), sumi2_2 = _mm512_setzero_si512();
        __m512i sumi1_3 = _mm512_setzero_si512(), sumi2_3 = _mm512_setzero_si512();
        __m512i sumi1_4 = _mm512_setzero_si512(), sumi2_4 = _mm512_setzero_si512();
        __m512i sumi1_5 = _mm512_setzero_si512(), sumi2_5 = _mm512_setzero_si512();
        __m512i sumi1_6 = _mm512_setzero_si512(), sumi2_6 = _mm512_setzero_si512();
        __m512i sumi1_7 = _mm512_setzero_si512(), sumi2_7 = _mm512_setzero_si512();
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL)
                                       | _pdep_u64(*(const uint16_t*)(qh) & 0x7777, 0xf000f000f000f00ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL)
                                       | _pdep_u64(*(const uint16_t*)(qh + 2) & 0x7777, 0xf000f000f000f00ULL);
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx1 >> 48)], iq1s_grid[(uint16_t)(packed_idx1 >> 32)], iq1s_grid[(uint16_t)(packed_idx1 >> 16)], iq1s_grid[(uint16_t)packed_idx1]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx2 >> 48)], iq1s_grid[(uint16_t)(packed_idx2 >> 32)], iq1s_grid[(uint16_t)(packed_idx2 >> 16)], iq1s_grid[(uint16_t)packed_idx2]);
            const __m512i q1b_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q1b_1), q1b_2, 1);
            const __m512i q1_abs  = _mm512_abs_epi8(q1b_512);
            const __mmask64 q1_neg = _mm512_movepi8_mask(q1b_512);

            const uint64_t delta_sign = _pdep_u64(*(const uint32_t*)(qh) & 0x88888888, 0xf0f0f0f0f0f0f0f0ULL);
            const __m256i delta1 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_set1_epi32(delta_sign)));
            const __m256i delta2 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_set1_epi32(delta_sign >> 32)));
            const __m512i delta_512 = _mm512_inserti64x4(_mm512_castsi256_si512(delta1), delta2, 1);
            const __mmask64 delta_neg = _mm512_movepi8_mask(delta_512);

            const __m256i scale1 = _mm256_shuffle_epi8(scales, scales_idx1);
            const __m256i scale2 = _mm256_shuffle_epi8(scales, scales_idx2);
            scales_idx1 = _mm256_add_epi8(scales_idx1, mtwo8);
            scales_idx2 = _mm256_add_epi8(scales_idx2, mtwo8);
            const __m512i scale_512 = _mm512_inserti64x4(_mm512_castsi256_si512(scale1), scale2, 1);
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_0 = _mm512_add_epi32(sumi1_0, _mm512_madd_epi16(dot12, scale_512));
                sumi2_0 = _mm512_add_epi32(sumi2_0, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_1 = _mm512_add_epi32(sumi1_1, _mm512_madd_epi16(dot12, scale_512));
                sumi2_1 = _mm512_add_epi32(sumi2_1, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_2 = _mm512_add_epi32(sumi1_2, _mm512_madd_epi16(dot12, scale_512));
                sumi2_2 = _mm512_add_epi32(sumi2_2, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y3[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_3 = _mm512_add_epi32(sumi1_3, _mm512_madd_epi16(dot12, scale_512));
                sumi2_3 = _mm512_add_epi32(sumi2_3, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y4[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_4 = _mm512_add_epi32(sumi1_4, _mm512_madd_epi16(dot12, scale_512));
                sumi2_4 = _mm512_add_epi32(sumi2_4, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y5[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_5 = _mm512_add_epi32(sumi1_5, _mm512_madd_epi16(dot12, scale_512));
                sumi2_5 = _mm512_add_epi32(sumi2_5, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y6[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_6 = _mm512_add_epi32(sumi1_6, _mm512_madd_epi16(dot12, scale_512));
                sumi2_6 = _mm512_add_epi32(sumi2_6, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y7[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_7 = _mm512_add_epi32(sumi1_7, _mm512_madd_epi16(dot12, scale_512));
                sumi2_7 = _mm512_add_epi32(sumi2_7, _mm512_madd_epi16(dot34, scale_512));
            }
            qs += 8; qh += 4;
        }
        {
            const __m256 d0 = _mm256_set1_ps(y0[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_0), _mm512_extracti64x4_epi64(sumi1_0, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_0), _mm512_extracti64x4_epi64(sumi2_0, 1));
            acc1_0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s1_256), acc1_0);
            acc2_0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s2_256), acc2_0);
        }
        {
            const __m256 d1 = _mm256_set1_ps(y1[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_1), _mm512_extracti64x4_epi64(sumi1_1, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_1), _mm512_extracti64x4_epi64(sumi2_1, 1));
            acc1_1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(s1_256), acc1_1);
            acc2_1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(s2_256), acc2_1);
        }
        {
            const __m256 d2 = _mm256_set1_ps(y2[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_2), _mm512_extracti64x4_epi64(sumi1_2, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_2), _mm512_extracti64x4_epi64(sumi2_2, 1));
            acc1_2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(s1_256), acc1_2);
            acc2_2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(s2_256), acc2_2);
        }
        {
            const __m256 d3 = _mm256_set1_ps(y3[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_3), _mm512_extracti64x4_epi64(sumi1_3, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_3), _mm512_extracti64x4_epi64(sumi2_3, 1));
            acc1_3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(s1_256), acc1_3);
            acc2_3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(s2_256), acc2_3);
        }
        {
            const __m256 d4 = _mm256_set1_ps(y4[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_4), _mm512_extracti64x4_epi64(sumi1_4, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_4), _mm512_extracti64x4_epi64(sumi2_4, 1));
            acc1_4 = _mm256_fmadd_ps(d4, _mm256_cvtepi32_ps(s1_256), acc1_4);
            acc2_4 = _mm256_fmadd_ps(d4, _mm256_cvtepi32_ps(s2_256), acc2_4);
        }
        {
            const __m256 d5 = _mm256_set1_ps(y5[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_5), _mm512_extracti64x4_epi64(sumi1_5, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_5), _mm512_extracti64x4_epi64(sumi2_5, 1));
            acc1_5 = _mm256_fmadd_ps(d5, _mm256_cvtepi32_ps(s1_256), acc1_5);
            acc2_5 = _mm256_fmadd_ps(d5, _mm256_cvtepi32_ps(s2_256), acc2_5);
        }
        {
            const __m256 d6 = _mm256_set1_ps(y6[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_6), _mm512_extracti64x4_epi64(sumi1_6, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_6), _mm512_extracti64x4_epi64(sumi2_6, 1));
            acc1_6 = _mm256_fmadd_ps(d6, _mm256_cvtepi32_ps(s1_256), acc1_6);
            acc2_6 = _mm256_fmadd_ps(d6, _mm256_cvtepi32_ps(s2_256), acc2_6);
        }
        {
            const __m256 d7 = _mm256_set1_ps(y7[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_7), _mm512_extracti64x4_epi64(sumi1_7, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_7), _mm512_extracti64x4_epi64(sumi2_7, 1));
            acc1_7 = _mm256_fmadd_ps(d7, _mm256_cvtepi32_ps(s1_256), acc1_7);
            acc2_7 = _mm256_fmadd_ps(d7, _mm256_cvtepi32_ps(s2_256), acc2_7);
        }
    }
    const __m256 v_delta = _mm256_set1_ps(IQ1M_DELTA);
    s[0] = hsum_float_8(_mm256_fmadd_ps(acc2_0, v_delta, acc1_0));
    s[1] = hsum_float_8(_mm256_fmadd_ps(acc2_1, v_delta, acc1_1));
    s[2] = hsum_float_8(_mm256_fmadd_ps(acc2_2, v_delta, acc1_2));
    s[3] = hsum_float_8(_mm256_fmadd_ps(acc2_3, v_delta, acc1_3));
    s[4] = hsum_float_8(_mm256_fmadd_ps(acc2_4, v_delta, acc1_4));
    s[5] = hsum_float_8(_mm256_fmadd_ps(acc2_5, v_delta, acc1_5));
    s[6] = hsum_float_8(_mm256_fmadd_ps(acc2_6, v_delta, acc1_6));
    s[7] = hsum_float_8(_mm256_fmadd_ps(acc2_7, v_delta, acc1_7));
#else
    for (int k = 0; k < 8; ++k) ggml_vec_dot_iq1_m_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

#if defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
// modchip: AVX2 1xK kernels (K <= 4 columns) for Q4_K/Q5_K/Q6_K prefill. A weight block is unpacked once
// for all K columns. Each column repeats the steps of the single AVX2 vec_dot in the same order, so the
// results are identical; with AVX-VNNI, vpdpwssd fuses the scale madd and the int32 accumulate (exact).
#if defined(__AVXVNNI__)
#define MC_KQ_DPWSSD(acc, a, b) _mm256_dpwssd_avx_epi32((acc), (a), (b))
#else
#define MC_KQ_DPWSSD(acc, a, b) _mm256_add_epi32((acc), _mm256_madd_epi16((a), (b)))
#endif

static inline __attribute__((always_inline)) void mc_vec_dot_q4_K_q8_K_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    assert(n % QK_K == 0);
    assert(K >= 1 && K <= 4);
    const int nb = n / QK_K;
    const block_q4_K * GGML_RESTRICT x = (const block_q4_K *) vx;
    const block_q8_K * y[4];

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0xF);

    __m256 acc[4];
    __m128 acc_m[4];
    for (int k = 0; k < K; ++k) {
        y[k]     = (const block_q8_K *) vy[k];
        acc[k]   = _mm256_setzero_ps();
        acc_m[k] = _mm_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        const float dx  = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmx = GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
        for (int k = 0; k < K; ++k) {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *) y[k][i].bsums);
            const __m128i q8s  = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const float dmin = -y[k][i].d * dmx;
            acc_m[k] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[k]);
        }

        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = MM256_SET_M128I(sc128, sc128);

        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }

        for (int j = 0; j < QK_K/64; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+0));
            const __m256i scale_h = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));

            const __m256i q4bits = _mm256_loadu_si256((const __m256i *) q4); q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            for (int k = 0; k < K; ++k) {
                const int8_t * GGML_RESTRICT q8 = y[k][i].qs + 64*j;
                sumi[k] = MC_KQ_DPWSSD(sumi[k], scale_l, _mm256_maddubs_epi16(q4l, _mm256_loadu_si256((const __m256i *) (q8 +  0))));
                sumi[k] = MC_KQ_DPWSSD(sumi[k], scale_h, _mm256_maddubs_epi16(q4h, _mm256_loadu_si256((const __m256i *) (q8 + 32))));
            }
        }

        for (int k = 0; k < K; ++k) {
            const float d = y[k][i].d * dx;
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        __m128 am = acc_m[k];
        am = _mm_add_ps(am, _mm_movehl_ps(am, am));
        am = _mm_add_ss(am, _mm_movehdup_ps(am));
        s[k] = hsum_float_8(acc[k]) + _mm_cvtss_f32(am);
    }
}

static inline __attribute__((always_inline)) void mc_vec_dot_q5_K_q8_K_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    assert(n % QK_K == 0);
    assert(K >= 1 && K <= 4);
    const int nb = n / QK_K;
    const block_q5_K * GGML_RESTRICT x = (const block_q5_K *) vx;
    const block_q8_K * y[4];

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

    const __m256i m4    = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone  = _mm256_set1_epi8(1);

    __m256 acc[4];
    float  summs[4];
    for (int k = 0; k < K; ++k) {
        y[k]     = (const block_q8_K *) vy[k];
        acc[k]   = _mm256_setzero_ps();
        summs[k] = 0.0f;
    }

    for (int i = 0; i < nb; ++i) {
        const float dx  = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmx = GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
        for (int k = 0; k < K; ++k) {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *) y[k][i].bsums);
            const __m128i q8s  = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            const float dmin = -y[k][i].d * dmx;
            summs[k] += dmin * _mm_extract_epi32(hsum, 0);
        }

        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = MM256_SET_M128I(sc128, sc128);
        const __m256i hbits  = _mm256_loadu_si256((const __m256i *) x[i].qh);
        __m256i hmask = mone;

        const uint8_t * GGML_RESTRICT q5 = x[i].qs;
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }

        int bit = 0;
        for (int j = 0; j < QK_K/64; ++j) {
            const __m256i scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));

            const __m256i q5bits = _mm256_loadu_si256((const __m256i *) q5); q5 += 32;

            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            for (int k = 0; k < K; ++k) {
                const int8_t * GGML_RESTRICT q8 = y[k][i].qs + 64*j;
                sumi[k] = MC_KQ_DPWSSD(sumi[k], scale_0, _mm256_maddubs_epi16(q5_0, _mm256_loadu_si256((const __m256i *) (q8 +  0))));
                sumi[k] = MC_KQ_DPWSSD(sumi[k], scale_1, _mm256_maddubs_epi16(q5_1, _mm256_loadu_si256((const __m256i *) (q8 + 32))));
            }
        }

        for (int k = 0; k < K; ++k) {
            const float d = y[k][i].d * dx;
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(acc[k]) + summs[k];
    }
}

static inline __attribute__((always_inline)) void mc_vec_dot_q6_K_q8_K_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    assert(n % QK_K == 0);
    assert(K >= 1 && K <= 4);
    const int nb = n / QK_K;
    const block_q6_K * GGML_RESTRICT x = (const block_q6_K *) vx;
    const block_q8_K * y[4];

    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);

    __m256 acc[4];
    for (int k = 0; k < K; ++k) {
        y[k]   = (const block_q8_K *) vy[k];
        acc[k] = _mm256_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);

        const __m128i scales    = _mm_loadu_si128((const __m128i *) x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);

        // the single kernel subtracts 32*sum(q8*scale) at the end: starting from the negation gives the same int32
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *) y[k][i].bsums);
            sumi[k] = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5));
        }

        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;

        int is = 0;
        for (int j = 0; j < QK_K/128; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i *) q4); q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i *) q4); q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i *) qh); qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            const __m256i sc_0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 0)));
            const __m256i sc_1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 1)));
            const __m256i sc_2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 2)));
            const __m256i sc_3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 3)));
            is += 4;

            for (int k = 0; k < K; ++k) {
                const int8_t * GGML_RESTRICT q8 = y[k][i].qs + 128*j;
                sumi[k] = MC_KQ_DPWSSD(sumi[k], sc_0, _mm256_maddubs_epi16(q4_0, _mm256_loadu_si256((const __m256i *) (q8 +  0))));
                sumi[k] = MC_KQ_DPWSSD(sumi[k], sc_1, _mm256_maddubs_epi16(q4_1, _mm256_loadu_si256((const __m256i *) (q8 + 32))));
                sumi[k] = MC_KQ_DPWSSD(sumi[k], sc_2, _mm256_maddubs_epi16(q4_2, _mm256_loadu_si256((const __m256i *) (q8 + 64))));
                sumi[k] = MC_KQ_DPWSSD(sumi[k], sc_3, _mm256_maddubs_epi16(q4_3, _mm256_loadu_si256((const __m256i *) (q8 + 96))));
            }
        }

        for (int k = 0; k < K; ++k) {
            const float d = y[k][i].d * dx;
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(acc[k]);
    }
}

// q3_K: q = q3l - 4 * (1 - hbit) in -4..3. maddubs(|q|, sign(q8, q)) gives the same int16 sums as
// maddubs(q3l, q8) - maddubs(q3h, q8) of the single kernel (no saturation, q8_K is in -127..127), so the int32 lanes
// and the results are identical, with one maddubs per 32 values and column instead of two.
static inline __attribute__((always_inline)) void mc_vec_dot_q3_K_q8_K_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    assert(n % QK_K == 0);
    assert(K >= 1 && K <= 4);
    const int nb = n / QK_K;
    const block_q3_K * GGML_RESTRICT x = (const block_q3_K *) vx;
    const block_q8_K * y[4];
    const bool nt_pf = K == 1 && ggml_cpu_nt_stream_active;
    // vpdpwssd chains: 4 accumulators for one column, 2 per column otherwise (integer sums, any order is exact)
    const int NA = K == 1 ? 4 : 2;

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    uint32_t aux[3];

    const __m256i m3   = _mm256_set1_epi8(3);
    const __m256i mone = _mm256_set1_epi8(1);
    const __m128i m32  = _mm_set1_epi8(32);

    __m256 acc[4];
    for (int k = 0; k < K; ++k) {
        y[k]   = (const block_q8_K *) vy[k];
        acc[k] = _mm256_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        if (nt_pf && i + 2 < nb) {
            _mm_prefetch((const char *)&x[i + 2] + 64,  _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 128, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 192, _MM_HINT_NTA);
        }
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);

        memcpy(aux, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
                ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4),
                ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4),
                (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4),
                (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = {MM256_SET_M128I(l_scales, l_scales), MM256_SET_M128I(h_scales, h_scales)};

        const __m256i hbits = _mm256_loadu_si256((const __m256i *) x[i].hmask);
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;

        __m256i sumi[4][4];
        for (int k = 0; k < K; ++k) {
            for (int a = 0; a < NA; ++a) {
                sumi[k][a] = _mm256_setzero_si256();
            }
        }

        int bit = 0;
        for (int j = 0; j < QK_K/128; ++j) {
            const __m256i q3bits = _mm256_loadu_si256((const __m256i *) q3); q3 += 32;
            for (int l = 0; l < 4; ++l) {
                const __m256i q3l = _mm256_and_si256(_mm256_srli_epi16(q3bits, 2*l), m3);
                const __m256i q3h = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
                ++bit;
                const __m256i qv = _mm256_sub_epi8(q3l, q3h);
                const __m256i qa = _mm256_abs_epi8(qv);
                const __m256i sc = _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(l));
                for (int k = 0; k < K; ++k) {
                    const __m256i q8l = _mm256_loadu_si256((const __m256i *) (y[k][i].qs + 128*j + 32*l));
                    __m256i * sa = &sumi[k][l & (NA - 1)];
                    *sa = MC_KQ_DPWSSD(*sa, sc, _mm256_maddubs_epi16(qa, _mm256_sign_epi8(q8l, qv)));
                }
            }
        }

        for (int k = 0; k < K; ++k) {
            __m256i t = sumi[k][0];
            for (int a = 1; a < NA; ++a) {
                t = _mm256_add_epi32(t, sumi[k][a]);
            }
            const float d = y[k][i].d * dx;
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(t), acc[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(acc[k]);
    }
}

static inline __attribute__((always_inline)) void mc_vec_dot_q2_K_q8_K_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, const int K) {
    assert(n % QK_K == 0);
    assert(K >= 1 && K <= 4);
    const int nb = n / QK_K;
    const block_q2_K * GGML_RESTRICT x = (const block_q2_K *) vx;
    const block_q8_K * y[4];
    const bool nt_pf = K == 1 && ggml_cpu_nt_stream_active;
    const int NA = K == 1 ? 4 : 2;

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);

    __m256 acc[4];
    for (int k = 0; k < K; ++k) {
        y[k]   = (const block_q8_K *) vy[k];
        acc[k] = _mm256_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        if (nt_pf && i + 2 < nb) {
            _mm_prefetch((const char *)&x[i + 2] + 64,  _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 128, _MM_HINT_NTA);
            _mm_prefetch((const char *)&x[i + 2] + 192, _MM_HINT_NTA);
        }
        const float dx  = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmx = GGML_CPU_FP16_TO_FP32(x[i].dmin);

        const __m128i mins_and_scales = _mm_loadu_si128((const __m128i *) x[i].scales);
        const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
        const __m128i mins8   = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
        const __m256i mins    = _mm256_cvtepi8_epi16(mins8);
        for (int k = 0; k < K; ++k) {
            const float dmin = -y[k][i].d * dmx;
            const __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i *) y[k][i].bsums));
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), acc[k]);
        }

        const __m256i all_scales = _mm256_cvtepi8_epi16(scales8);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = {MM256_SET_M128I(l_scales, l_scales), MM256_SET_M128I(h_scales, h_scales)};

        const uint8_t * GGML_RESTRICT q2 = x[i].qs;
        __m256i sumi[4][4];
        for (int k = 0; k < K; ++k) {
            for (int a = 0; a < NA; ++a) {
                sumi[k][a] = _mm256_setzero_si256();
            }
        }

        for (int j = 0; j < QK_K/128; ++j) {
            const __m256i q2bits = _mm256_loadu_si256((const __m256i *) q2); q2 += 32;
            for (int l = 0; l < 4; ++l) {
                const __m256i qv = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2*l), m3);
                const __m256i sc = _mm256_shuffle_epi8(scales[j], get_scale_shuffle_q3k(l));
                for (int k = 0; k < K; ++k) {
                    const __m256i q8l = _mm256_loadu_si256((const __m256i *) (y[k][i].qs + 128*j + 32*l));
                    __m256i * sa = &sumi[k][l & (NA - 1)];
                    *sa = MC_KQ_DPWSSD(*sa, sc, _mm256_maddubs_epi16(qv, q8l));
                }
            }
        }

        for (int k = 0; k < K; ++k) {
            __m256i t = sumi[k][0];
            for (int a = 1; a < NA; ++a) {
                t = _mm256_add_epi32(t, sumi[k][a]);
            }
            const float d = y[k][i].d * dx;
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(t), acc[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(acc[k]);
    }
}

void ggml_vec_dot_q3_K_q8_K_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
    mc_vec_dot_q3_K_q8_K_1xK_avx2(n, s,     vx, vy,     4);
    mc_vec_dot_q3_K_q8_K_1xK_avx2(n, s + 4, vx, vy + 4, 4);
}
void ggml_vec_dot_q3_K_q8_K_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
    mc_vec_dot_q3_K_q8_K_1xK_avx2(n, s, vx, vy, 4);
}
void ggml_vec_dot_q3_K_q8_K_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
    mc_vec_dot_q3_K_q8_K_1xK_avx2(n, s, vx, vy, 3);
}
void ggml_vec_dot_q3_K_q8_K_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
    mc_vec_dot_q3_K_q8_K_1xK_avx2(n, s, vx, vy, 2);
}
void ggml_vec_dot_q2_K_q8_K_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
    mc_vec_dot_q2_K_q8_K_1xK_avx2(n, s,     vx, vy,     4);
    mc_vec_dot_q2_K_q8_K_1xK_avx2(n, s + 4, vx, vy + 4, 4);
}
void ggml_vec_dot_q2_K_q8_K_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
    mc_vec_dot_q2_K_q8_K_1xK_avx2(n, s, vx, vy, 4);
}
void ggml_vec_dot_q2_K_q8_K_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
    mc_vec_dot_q2_K_q8_K_1xK_avx2(n, s, vx, vy, 3);
}
void ggml_vec_dot_q2_K_q8_K_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
    mc_vec_dot_q2_K_q8_K_1xK_avx2(n, s, vx, vy, 2);
}

void ggml_vec_dot_q4_K_q8_K_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
    mc_vec_dot_q4_K_q8_K_1xK_avx2(n, s,     vx, vy,     4);
    mc_vec_dot_q4_K_q8_K_1xK_avx2(n, s + 4, vx, vy + 4, 4);
}
void ggml_vec_dot_q4_K_q8_K_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
    mc_vec_dot_q4_K_q8_K_1xK_avx2(n, s, vx, vy, 4);
}
void ggml_vec_dot_q4_K_q8_K_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
    mc_vec_dot_q4_K_q8_K_1xK_avx2(n, s, vx, vy, 3);
}
void ggml_vec_dot_q4_K_q8_K_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
    mc_vec_dot_q4_K_q8_K_1xK_avx2(n, s, vx, vy, 2);
}
#endif // __AVX2__ && __FMA__ && !__AVX512F__

void ggml_vec_dot_q5_K_q8_K_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(_WIN32)
    ggml_vec_dot_q5_K_q8_K_1x4(n, s,     vx, vy);
    ggml_vec_dot_q5_K_q8_K_1x4(n, s + 4, vx, vy + 4);
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int nb = n / QK_K;
    const block_q5_K * GGML_RESTRICT x = (const block_q5_K *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    const block_q8_K * GGML_RESTRICT y3 = (const block_q8_K *)vy[3];
    const block_q8_K * GGML_RESTRICT y4 = (const block_q8_K *)vy[4];
    const block_q8_K * GGML_RESTRICT y5 = (const block_q8_K *)vy[5];
    const block_q8_K * GGML_RESTRICT y6 = (const block_q8_K *)vy[6];
    const block_q8_K * GGML_RESTRICT y7 = (const block_q8_K *)vy[7];
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone  = _mm256_set1_epi8(1);
    __m256 acc0 = _mm256_setzero_ps(); float summs0 = 0.0f;
    __m256 acc1 = _mm256_setzero_ps(); float summs1 = 0.0f;
    __m256 acc2 = _mm256_setzero_ps(); float summs2 = 0.0f;
    __m256 acc3 = _mm256_setzero_ps(); float summs3 = 0.0f;
    __m256 acc4 = _mm256_setzero_ps(); float summs4 = 0.0f;
    __m256 acc5 = _mm256_setzero_ps(); float summs5 = 0.0f;
    __m256 acc6 = _mm256_setzero_ps(); float summs6 = 0.0f;
    __m256 acc7 = _mm256_setzero_ps(); float summs7 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q5 = x[i].qs;
        const float dx   = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y0[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs0 += y0[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y1[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs1 += y1[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y2[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs2 += y2[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y3[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs3 += y3[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y4[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs4 += y4[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y5[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs5 += y5[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y6[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs6 += y6[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y7[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs7 += y7[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = MM256_SET_M128I(sc128, sc128);
        const __m256i hbits  = _mm256_loadu_si256((const __m256i*)x[i].qh);
        __m256i hmask = mone;
        __m512i sumi0 = _mm512_setzero_si512();
        __m512i sumi1 = _mm512_setzero_si512();
        __m512i sumi2 = _mm512_setzero_si512();
        __m512i sumi3 = _mm512_setzero_si512();
        __m512i sumi4 = _mm512_setzero_si512();
        __m512i sumi5 = _mm512_setzero_si512();
        __m512i sumi6 = _mm512_setzero_si512();
        __m512i sumi7 = _mm512_setzero_si512();
        int bit = 0;

        for (int j = 0; j < QK_K/64; ++j) {
            const __m256i scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));
            const __m256i q5bits  = _mm256_loadu_si256((const __m256i*)q5); q5 += 32;

            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m512i q5_01 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_0), q5_1, 1);
            const __m512i sc_01 = _mm512_inserti64x4(_mm512_castsi256_si512(scale_0), scale_1, 1);
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 64*j));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 64*j));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 64*j));
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y3[i].qs + 64*j));
                sumi3 = _mm512_add_epi32(sumi3, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y4[i].qs + 64*j));
                sumi4 = _mm512_add_epi32(sumi4, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y5[i].qs + 64*j));
                sumi5 = _mm512_add_epi32(sumi5, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y6[i].qs + 64*j));
                sumi6 = _mm512_add_epi32(sumi6, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y7[i].qs + 64*j));
                sumi7 = _mm512_add_epi32(sumi7, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
        }
        {
            const __m256i s256_0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(y0[i].d * dx), _mm256_cvtepi32_ps(s256_0), acc0);
        }
        {
            const __m256i s256_1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(y1[i].d * dx), _mm256_cvtepi32_ps(s256_1), acc1);
        }
        {
            const __m256i s256_2 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2), _mm512_extracti64x4_epi64(sumi2, 1));
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(y2[i].d * dx), _mm256_cvtepi32_ps(s256_2), acc2);
        }
        {
            const __m256i s256_3 = _mm256_add_epi32(_mm512_castsi512_si256(sumi3), _mm512_extracti64x4_epi64(sumi3, 1));
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(y3[i].d * dx), _mm256_cvtepi32_ps(s256_3), acc3);
        }
        {
            const __m256i s256_4 = _mm256_add_epi32(_mm512_castsi512_si256(sumi4), _mm512_extracti64x4_epi64(sumi4, 1));
            acc4 = _mm256_fmadd_ps(_mm256_set1_ps(y4[i].d * dx), _mm256_cvtepi32_ps(s256_4), acc4);
        }
        {
            const __m256i s256_5 = _mm256_add_epi32(_mm512_castsi512_si256(sumi5), _mm512_extracti64x4_epi64(sumi5, 1));
            acc5 = _mm256_fmadd_ps(_mm256_set1_ps(y5[i].d * dx), _mm256_cvtepi32_ps(s256_5), acc5);
        }
        {
            const __m256i s256_6 = _mm256_add_epi32(_mm512_castsi512_si256(sumi6), _mm512_extracti64x4_epi64(sumi6, 1));
            acc6 = _mm256_fmadd_ps(_mm256_set1_ps(y6[i].d * dx), _mm256_cvtepi32_ps(s256_6), acc6);
        }
        {
            const __m256i s256_7 = _mm256_add_epi32(_mm512_castsi512_si256(sumi7), _mm512_extracti64x4_epi64(sumi7, 1));
            acc7 = _mm256_fmadd_ps(_mm256_set1_ps(y7[i].d * dx), _mm256_cvtepi32_ps(s256_7), acc7);
        }
    }
    s[0] = hsum_float_8(acc0) + summs0;
    s[1] = hsum_float_8(acc1) + summs1;
    s[2] = hsum_float_8(acc2) + summs2;
    s[3] = hsum_float_8(acc3) + summs3;
    s[4] = hsum_float_8(acc4) + summs4;
    s[5] = hsum_float_8(acc5) + summs5;
    s[6] = hsum_float_8(acc6) + summs6;
    s[7] = hsum_float_8(acc7) + summs7;
#elif defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
    mc_vec_dot_q5_K_q8_K_1xK_avx2(n, s,     vx, vy,     4);
    mc_vec_dot_q5_K_q8_K_1xK_avx2(n, s + 4, vx, vy + 4, 4);
#else
    for (int k = 0; k < 8; ++k) ggml_vec_dot_q5_K_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_q6_K_q8_K_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(_WIN32)
    ggml_vec_dot_q6_K_q8_K_1x4(n, s,     vx, vy);
    ggml_vec_dot_q6_K_q8_K_1x4(n, s + 4, vx, vy + 4);
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int nb = n / QK_K;
    const block_q6_K * GGML_RESTRICT x = (const block_q6_K *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    const block_q8_K * GGML_RESTRICT y3 = (const block_q8_K *)vy[3];
    const block_q8_K * GGML_RESTRICT y4 = (const block_q8_K *)vy[4];
    const block_q8_K * GGML_RESTRICT y5 = (const block_q8_K *)vy[5];
    const block_q8_K * GGML_RESTRICT y6 = (const block_q8_K *)vy[6];
    const block_q8_K * GGML_RESTRICT y7 = (const block_q8_K *)vy[7];
    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    __m256 acc4 = _mm256_setzero_ps();
    __m256 acc5 = _mm256_setzero_ps();
    __m256 acc6 = _mm256_setzero_ps();
    __m256 acc7 = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const __m128i scales    = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        const __m256i q8sclsub0 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y0[i].bsums), scales_16), 5);
        const __m256i q8sclsub1 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y1[i].bsums), scales_16), 5);
        const __m256i q8sclsub2 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y2[i].bsums), scales_16), 5);
        const __m256i q8sclsub3 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y3[i].bsums), scales_16), 5);
        const __m256i q8sclsub4 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y4[i].bsums), scales_16), 5);
        const __m256i q8sclsub5 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y5[i].bsums), scales_16), 5);
        const __m256i q8sclsub6 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y6[i].bsums), scales_16), 5);
        const __m256i q8sclsub7 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y7[i].bsums), scales_16), 5);
        __m512i sumi0 = _mm512_setzero_si512();
        __m512i sumi1 = _mm512_setzero_si512();
        __m512i sumi2 = _mm512_setzero_si512();
        __m512i sumi3 = _mm512_setzero_si512();
        __m512i sumi4 = _mm512_setzero_si512();
        __m512i sumi5 = _mm512_setzero_si512();
        __m512i sumi6 = _mm512_setzero_si512();
        __m512i sumi7 = _mm512_setzero_si512();
        int is = 0;
        for (int j = 0; j < QK_K/128; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh); qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            const __m256i sc16_0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 0)));
            const __m256i sc16_1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 1)));
            const __m256i sc16_2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 2)));
            const __m256i sc16_3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 3)));
            is += 4;

            const __m512i q6_01 = _mm512_inserti64x4(_mm512_castsi256_si512(q4_0), q4_1, 1);
            const __m512i q6_23 = _mm512_inserti64x4(_mm512_castsi256_si512(q4_2), q4_3, 1);
            const __m512i sc_01 = _mm512_inserti64x4(_mm512_castsi256_si512(sc16_0), sc16_1, 1);
            const __m512i sc_23 = _mm512_inserti64x4(_mm512_castsi256_si512(sc16_2), sc16_3, 1);
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 128*j + 64));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 128*j + 64));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 128*j + 64));
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y3[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y3[i].qs + 128*j + 64));
                sumi3 = _mm512_add_epi32(sumi3, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi3 = _mm512_add_epi32(sumi3, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y4[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y4[i].qs + 128*j + 64));
                sumi4 = _mm512_add_epi32(sumi4, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi4 = _mm512_add_epi32(sumi4, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y5[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y5[i].qs + 128*j + 64));
                sumi5 = _mm512_add_epi32(sumi5, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi5 = _mm512_add_epi32(sumi5, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y6[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y6[i].qs + 128*j + 64));
                sumi6 = _mm512_add_epi32(sumi6, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi6 = _mm512_add_epi32(sumi6, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y7[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y7[i].qs + 128*j + 64));
                sumi7 = _mm512_add_epi32(sumi7, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi7 = _mm512_add_epi32(sumi7, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
        }
        {
            const __m256i s256_0 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1)), q8sclsub0);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(y0[i].d * dx), _mm256_cvtepi32_ps(s256_0), acc0);
        }
        {
            const __m256i s256_1 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1)), q8sclsub1);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(y1[i].d * dx), _mm256_cvtepi32_ps(s256_1), acc1);
        }
        {
            const __m256i s256_2 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi2), _mm512_extracti64x4_epi64(sumi2, 1)), q8sclsub2);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(y2[i].d * dx), _mm256_cvtepi32_ps(s256_2), acc2);
        }
        {
            const __m256i s256_3 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi3), _mm512_extracti64x4_epi64(sumi3, 1)), q8sclsub3);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(y3[i].d * dx), _mm256_cvtepi32_ps(s256_3), acc3);
        }
        {
            const __m256i s256_4 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi4), _mm512_extracti64x4_epi64(sumi4, 1)), q8sclsub4);
            acc4 = _mm256_fmadd_ps(_mm256_set1_ps(y4[i].d * dx), _mm256_cvtepi32_ps(s256_4), acc4);
        }
        {
            const __m256i s256_5 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi5), _mm512_extracti64x4_epi64(sumi5, 1)), q8sclsub5);
            acc5 = _mm256_fmadd_ps(_mm256_set1_ps(y5[i].d * dx), _mm256_cvtepi32_ps(s256_5), acc5);
        }
        {
            const __m256i s256_6 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi6), _mm512_extracti64x4_epi64(sumi6, 1)), q8sclsub6);
            acc6 = _mm256_fmadd_ps(_mm256_set1_ps(y6[i].d * dx), _mm256_cvtepi32_ps(s256_6), acc6);
        }
        {
            const __m256i s256_7 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi7), _mm512_extracti64x4_epi64(sumi7, 1)), q8sclsub7);
            acc7 = _mm256_fmadd_ps(_mm256_set1_ps(y7[i].d * dx), _mm256_cvtepi32_ps(s256_7), acc7);
        }
    }
    s[0] = hsum_float_8(acc0);
    s[1] = hsum_float_8(acc1);
    s[2] = hsum_float_8(acc2);
    s[3] = hsum_float_8(acc3);
    s[4] = hsum_float_8(acc4);
    s[5] = hsum_float_8(acc5);
    s[6] = hsum_float_8(acc6);
    s[7] = hsum_float_8(acc7);
#elif defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
    mc_vec_dot_q6_K_q8_K_1xK_avx2(n, s,     vx, vy,     4);
    mc_vec_dot_q6_K_q8_K_1xK_avx2(n, s + 4, vx, vy + 4, 4);
#else
    for (int k = 0; k < 8; ++k) ggml_vec_dot_q6_K_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_iq1_s_q8_K_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const int nb = n / QK_K;
    const block_iq1_s * GGML_RESTRICT x = (const block_iq1_s *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    const block_q8_K * GGML_RESTRICT y3 = (const block_q8_K *)vy[3];
    __m256 acc0 = _mm256_setzero_ps(); float acc1_0 = 0.0f;
    __m256 acc1 = _mm256_setzero_ps(); float acc1_1 = 0.0f;
    __m256 acc2 = _mm256_setzero_ps(); float acc1_2 = 0.0f;
    __m256 acc3 = _mm256_setzero_ps(); float acc1_3 = 0.0f;
    const __m512i zero512 = _mm512_setzero_si512();

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;
        __m512i sumi0 = _mm512_setzero_si512(); int sumi1_0 = 0;
        __m512i sumi1 = _mm512_setzero_si512(); int sumi1_1 = 0;
        __m512i sumi2 = _mm512_setzero_si512(); int sumi1_2 = 0;
        __m512i sumi3 = _mm512_setzero_si512(); int sumi1_3 = 0;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib], 0x700070007000700ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib + 1], 0x700070007000700ULL);
            qs += 8;
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx1 >> 48)], iq1s_grid[(uint16_t)(packed_idx1 >> 32)], iq1s_grid[(uint16_t)(packed_idx1 >> 16)], iq1s_grid[(uint16_t)packed_idx1]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx2 >> 48)], iq1s_grid[(uint16_t)(packed_idx2 >> 32)], iq1s_grid[(uint16_t)(packed_idx2 >> 16)], iq1s_grid[(uint16_t)packed_idx2]);
            const __m512i q1b_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q1b_1), q1b_2, 1);
            const __m512i q1_abs  = _mm512_abs_epi8(q1b_512);
            const __mmask64 neg_m = _mm512_movepi8_mask(q1b_512);
            const int16_t ls1 = 2*((qh[ib+0] >> 12) & 7) + 1;
            const int16_t ls2 = 2*((qh[ib+1] >> 12) & 7) + 1;
            const __m512i v_ls = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(ls1)), _mm256_set1_epi16(ls2), 1);
            const int dsign1 = (qh[ib+0] & 0x8000 ? -1 : 1) * ls1;
            const int dsign2 = (qh[ib+1] & 0x8000 ? -1 : 1) * ls2;
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_0 += (y0[i].bsums[2*ib+0] + y0[i].bsums[2*ib+1]) * dsign1 + (y0[i].bsums[2*ib+2] + y0[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_1 += (y1[i].bsums[2*ib+0] + y1[i].bsums[2*ib+1]) * dsign1 + (y1[i].bsums[2*ib+2] + y1[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_2 += (y2[i].bsums[2*ib+0] + y2[i].bsums[2*ib+1]) * dsign1 + (y2[i].bsums[2*ib+2] + y2[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y3[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi3 = _mm512_add_epi32(sumi3, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_3 += (y3[i].bsums[2*ib+0] + y3[i].bsums[2*ib+1]) * dsign1 + (y3[i].bsums[2*ib+2] + y3[i].bsums[2*ib+3]) * dsign2;
            }
        }
        {
            const float d0 = y0[i].d * dx;
            const __m256i s256_0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s256_0), acc0);
            acc1_0 += d0 * sumi1_0;
        }
        {
            const float d1 = y1[i].d * dx;
            const __m256i s256_1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(s256_1), acc1);
            acc1_1 += d1 * sumi1_1;
        }
        {
            const float d2 = y2[i].d * dx;
            const __m256i s256_2 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2), _mm512_extracti64x4_epi64(sumi2, 1));
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(s256_2), acc2);
            acc1_2 += d2 * sumi1_2;
        }
        {
            const float d3 = y3[i].d * dx;
            const __m256i s256_3 = _mm256_add_epi32(_mm512_castsi512_si256(sumi3), _mm512_extracti64x4_epi64(sumi3, 1));
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(d3), _mm256_cvtepi32_ps(s256_3), acc3);
            acc1_3 += d3 * sumi1_3;
        }
    }
    s[0] = hsum_float_8(acc0) + IQ1S_DELTA * acc1_0;
    s[1] = hsum_float_8(acc1) + IQ1S_DELTA * acc1_1;
    s[2] = hsum_float_8(acc2) + IQ1S_DELTA * acc1_2;
    s[3] = hsum_float_8(acc3) + IQ1S_DELTA * acc1_3;
#else
    for (int k = 0; k < 4; ++k) ggml_vec_dot_iq1_s_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_iq2_xxs_q8_K_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const int nb = n / QK_K;
    const block_iq2_xxs * GGML_RESTRICT x = (const block_iq2_xxs *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    const block_q8_K * GGML_RESTRICT y3 = (const block_q8_K *)vy[3];
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    const __m512i zero512 = _mm512_setzero_si512();
    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        __m512i sumi0 = _mm512_setzero_si512();
        __m512i sumi1 = _mm512_setzero_si512();
        __m512i sumi2 = _mm512_setzero_si512();
        __m512i sumi3 = _mm512_setzero_si512();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            memcpy(aux32, q2, 4*sizeof(uint32_t)); q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]], iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]], iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
            const __m512i q2_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q2_1), q2_2, 1);

            const uint64_t s56 = ((uint64_t)(aux32[1] & 0x0fffffffu)) | (((uint64_t)(aux32[3] & 0x0fffffffu)) << 28);
            uint64_t m64 = _pdep_u64(s56, 0x7f7f7f7f7f7f7f7fULL);
            uint64_t p = m64 ^ (m64 >> 4);
            p ^= (p >> 2);
            p ^= (p >> 1);
            m64 |= (p & 0x0101010101010101ULL) << 7;
            const __mmask64 neg_m = (__mmask64)m64;

            const uint16_t ls1 = 2*(aux32[1] >> 28) + 1;
            const uint16_t ls2 = 2*(aux32[3] >> 28) + 1;
            const __m512i v_ls = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(ls1)), _mm256_set1_epi16(ls2), 1);
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y3[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi3 = _mm512_add_epi32(sumi3, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
        }
        {
            const __m256i s256_0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y0[i].d), _mm256_cvtepi32_ps(s256_0), acc0);
        }
        {
            const __m256i s256_1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y1[i].d), _mm256_cvtepi32_ps(s256_1), acc1);
        }
        {
            const __m256i s256_2 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2), _mm512_extracti64x4_epi64(sumi2, 1));
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y2[i].d), _mm256_cvtepi32_ps(s256_2), acc2);
        }
        {
            const __m256i s256_3 = _mm256_add_epi32(_mm512_castsi512_si256(sumi3), _mm512_extracti64x4_epi64(sumi3, 1));
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y3[i].d), _mm256_cvtepi32_ps(s256_3), acc3);
        }
    }
    s[0] = 0.125f * hsum_float_8(acc0);
    s[1] = 0.125f * hsum_float_8(acc1);
    s[2] = 0.125f * hsum_float_8(acc2);
    s[3] = 0.125f * hsum_float_8(acc3);
#else
    for (int k = 0; k < 4; ++k) ggml_vec_dot_iq2_xxs_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_iq1_m_q8_K_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const int nb = n / QK_K;
    const block_iq1_m * GGML_RESTRICT x = (const block_iq1_m *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    const block_q8_K * GGML_RESTRICT y3 = (const block_q8_K *)vy[3];
    __m256 acc1_0 = _mm256_setzero_ps(), acc2_0 = _mm256_setzero_ps();
    __m256 acc1_1 = _mm256_setzero_ps(), acc2_1 = _mm256_setzero_ps();
    __m256 acc1_2 = _mm256_setzero_ps(), acc2_2 = _mm256_setzero_ps();
    __m256 acc1_3 = _mm256_setzero_ps(), acc2_3 = _mm256_setzero_ps();
    iq1m_scale_t scale;
    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mtwo8 = _mm256_set1_epi8(2);
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);

    for (int i = 0; i < nb; ++i) {
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const float dx = GGML_CPU_FP16_TO_FP32(scale.f16);

        __m256i scales = _mm256_set1_epi64x(*(const uint64_t*)sc);
        scales = _mm256_srlv_epi64(scales, scales_shift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);

        __m256i scales_idx1 = _mm256_set1_epi16(0x0100);
        __m256i scales_idx2 = _mm256_add_epi8(scales_idx1, _mm256_set1_epi8(8));
        __m512i sumi1_0 = _mm512_setzero_si512(), sumi2_0 = _mm512_setzero_si512();
        __m512i sumi1_1 = _mm512_setzero_si512(), sumi2_1 = _mm512_setzero_si512();
        __m512i sumi1_2 = _mm512_setzero_si512(), sumi2_2 = _mm512_setzero_si512();
        __m512i sumi1_3 = _mm512_setzero_si512(), sumi2_3 = _mm512_setzero_si512();
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL)
                                       | _pdep_u64(*(const uint16_t*)(qh) & 0x7777, 0xf000f000f000f00ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL)
                                       | _pdep_u64(*(const uint16_t*)(qh + 2) & 0x7777, 0xf000f000f000f00ULL);
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx1 >> 48)], iq1s_grid[(uint16_t)(packed_idx1 >> 32)], iq1s_grid[(uint16_t)(packed_idx1 >> 16)], iq1s_grid[(uint16_t)packed_idx1]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx2 >> 48)], iq1s_grid[(uint16_t)(packed_idx2 >> 32)], iq1s_grid[(uint16_t)(packed_idx2 >> 16)], iq1s_grid[(uint16_t)packed_idx2]);
            const __m512i q1b_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q1b_1), q1b_2, 1);
            const __m512i q1_abs  = _mm512_abs_epi8(q1b_512);
            const __mmask64 q1_neg = _mm512_movepi8_mask(q1b_512);

            const uint64_t delta_sign = _pdep_u64(*(const uint32_t*)(qh) & 0x88888888, 0xf0f0f0f0f0f0f0f0ULL);
            const __m256i delta1 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_set1_epi32(delta_sign)));
            const __m256i delta2 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_set1_epi32(delta_sign >> 32)));
            const __m512i delta_512 = _mm512_inserti64x4(_mm512_castsi256_si512(delta1), delta2, 1);
            const __mmask64 delta_neg = _mm512_movepi8_mask(delta_512);

            const __m256i scale1 = _mm256_shuffle_epi8(scales, scales_idx1);
            const __m256i scale2 = _mm256_shuffle_epi8(scales, scales_idx2);
            scales_idx1 = _mm256_add_epi8(scales_idx1, mtwo8);
            scales_idx2 = _mm256_add_epi8(scales_idx2, mtwo8);
            const __m512i scale_512 = _mm512_inserti64x4(_mm512_castsi256_si512(scale1), scale2, 1);
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_0 = _mm512_add_epi32(sumi1_0, _mm512_madd_epi16(dot12, scale_512));
                sumi2_0 = _mm512_add_epi32(sumi2_0, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_1 = _mm512_add_epi32(sumi1_1, _mm512_madd_epi16(dot12, scale_512));
                sumi2_1 = _mm512_add_epi32(sumi2_1, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_2 = _mm512_add_epi32(sumi1_2, _mm512_madd_epi16(dot12, scale_512));
                sumi2_2 = _mm512_add_epi32(sumi2_2, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y3[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_3 = _mm512_add_epi32(sumi1_3, _mm512_madd_epi16(dot12, scale_512));
                sumi2_3 = _mm512_add_epi32(sumi2_3, _mm512_madd_epi16(dot34, scale_512));
            }
            qs += 8; qh += 4;
        }
        {
            const __m256 d0 = _mm256_set1_ps(y0[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_0), _mm512_extracti64x4_epi64(sumi1_0, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_0), _mm512_extracti64x4_epi64(sumi2_0, 1));
            acc1_0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s1_256), acc1_0);
            acc2_0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s2_256), acc2_0);
        }
        {
            const __m256 d1 = _mm256_set1_ps(y1[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_1), _mm512_extracti64x4_epi64(sumi1_1, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_1), _mm512_extracti64x4_epi64(sumi2_1, 1));
            acc1_1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(s1_256), acc1_1);
            acc2_1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(s2_256), acc2_1);
        }
        {
            const __m256 d2 = _mm256_set1_ps(y2[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_2), _mm512_extracti64x4_epi64(sumi1_2, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_2), _mm512_extracti64x4_epi64(sumi2_2, 1));
            acc1_2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(s1_256), acc1_2);
            acc2_2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(s2_256), acc2_2);
        }
        {
            const __m256 d3 = _mm256_set1_ps(y3[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_3), _mm512_extracti64x4_epi64(sumi1_3, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_3), _mm512_extracti64x4_epi64(sumi2_3, 1));
            acc1_3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(s1_256), acc1_3);
            acc2_3 = _mm256_fmadd_ps(d3, _mm256_cvtepi32_ps(s2_256), acc2_3);
        }
    }
    const __m256 v_delta = _mm256_set1_ps(IQ1M_DELTA);
    s[0] = hsum_float_8(_mm256_fmadd_ps(acc2_0, v_delta, acc1_0));
    s[1] = hsum_float_8(_mm256_fmadd_ps(acc2_1, v_delta, acc1_1));
    s[2] = hsum_float_8(_mm256_fmadd_ps(acc2_2, v_delta, acc1_2));
    s[3] = hsum_float_8(_mm256_fmadd_ps(acc2_3, v_delta, acc1_3));
#else
    for (int k = 0; k < 4; ++k) ggml_vec_dot_iq1_m_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_q5_K_q8_K_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int nb = n / QK_K;
    const block_q5_K * GGML_RESTRICT x = (const block_q5_K *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    const block_q8_K * GGML_RESTRICT y3 = (const block_q8_K *)vy[3];
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone  = _mm256_set1_epi8(1);
    __m256 acc0 = _mm256_setzero_ps(); float summs0 = 0.0f;
    __m256 acc1 = _mm256_setzero_ps(); float summs1 = 0.0f;
    __m256 acc2 = _mm256_setzero_ps(); float summs2 = 0.0f;
    __m256 acc3 = _mm256_setzero_ps(); float summs3 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q5 = x[i].qs;
        const float dx   = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y0[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs0 += y0[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y1[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs1 += y1[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y2[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs2 += y2[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y3[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs3 += y3[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = MM256_SET_M128I(sc128, sc128);
        const __m256i hbits  = _mm256_loadu_si256((const __m256i*)x[i].qh);
        __m256i hmask = mone;
        __m512i sumi0 = _mm512_setzero_si512();
        __m512i sumi1 = _mm512_setzero_si512();
        __m512i sumi2 = _mm512_setzero_si512();
        __m512i sumi3 = _mm512_setzero_si512();
        int bit = 0;

        for (int j = 0; j < QK_K/64; ++j) {
            const __m256i scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));
            const __m256i q5bits  = _mm256_loadu_si256((const __m256i*)q5); q5 += 32;

            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m512i q5_01 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_0), q5_1, 1);
            const __m512i sc_01 = _mm512_inserti64x4(_mm512_castsi256_si512(scale_0), scale_1, 1);
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 64*j));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 64*j));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 64*j));
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y3[i].qs + 64*j));
                sumi3 = _mm512_add_epi32(sumi3, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
        }
        {
            const __m256i s256_0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(y0[i].d * dx), _mm256_cvtepi32_ps(s256_0), acc0);
        }
        {
            const __m256i s256_1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(y1[i].d * dx), _mm256_cvtepi32_ps(s256_1), acc1);
        }
        {
            const __m256i s256_2 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2), _mm512_extracti64x4_epi64(sumi2, 1));
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(y2[i].d * dx), _mm256_cvtepi32_ps(s256_2), acc2);
        }
        {
            const __m256i s256_3 = _mm256_add_epi32(_mm512_castsi512_si256(sumi3), _mm512_extracti64x4_epi64(sumi3, 1));
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(y3[i].d * dx), _mm256_cvtepi32_ps(s256_3), acc3);
        }
    }
    s[0] = hsum_float_8(acc0) + summs0;
    s[1] = hsum_float_8(acc1) + summs1;
    s[2] = hsum_float_8(acc2) + summs2;
    s[3] = hsum_float_8(acc3) + summs3;
#elif defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
    mc_vec_dot_q5_K_q8_K_1xK_avx2(n, s, vx, vy, 4);
#else
    for (int k = 0; k < 4; ++k) ggml_vec_dot_q5_K_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_q6_K_q8_K_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int nb = n / QK_K;
    const block_q6_K * GGML_RESTRICT x = (const block_q6_K *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    const block_q8_K * GGML_RESTRICT y3 = (const block_q8_K *)vy[3];
    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const __m128i scales    = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        const __m256i q8sclsub0 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y0[i].bsums), scales_16), 5);
        const __m256i q8sclsub1 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y1[i].bsums), scales_16), 5);
        const __m256i q8sclsub2 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y2[i].bsums), scales_16), 5);
        const __m256i q8sclsub3 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y3[i].bsums), scales_16), 5);
        __m512i sumi0 = _mm512_setzero_si512();
        __m512i sumi1 = _mm512_setzero_si512();
        __m512i sumi2 = _mm512_setzero_si512();
        __m512i sumi3 = _mm512_setzero_si512();
        int is = 0;
        for (int j = 0; j < QK_K/128; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh); qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            const __m256i sc16_0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 0)));
            const __m256i sc16_1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 1)));
            const __m256i sc16_2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 2)));
            const __m256i sc16_3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 3)));
            is += 4;

            const __m512i q6_01 = _mm512_inserti64x4(_mm512_castsi256_si512(q4_0), q4_1, 1);
            const __m512i q6_23 = _mm512_inserti64x4(_mm512_castsi256_si512(q4_2), q4_3, 1);
            const __m512i sc_01 = _mm512_inserti64x4(_mm512_castsi256_si512(sc16_0), sc16_1, 1);
            const __m512i sc_23 = _mm512_inserti64x4(_mm512_castsi256_si512(sc16_2), sc16_3, 1);
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 128*j + 64));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 128*j + 64));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 128*j + 64));
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y3[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y3[i].qs + 128*j + 64));
                sumi3 = _mm512_add_epi32(sumi3, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi3 = _mm512_add_epi32(sumi3, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
        }
        {
            const __m256i s256_0 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1)), q8sclsub0);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(y0[i].d * dx), _mm256_cvtepi32_ps(s256_0), acc0);
        }
        {
            const __m256i s256_1 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1)), q8sclsub1);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(y1[i].d * dx), _mm256_cvtepi32_ps(s256_1), acc1);
        }
        {
            const __m256i s256_2 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi2), _mm512_extracti64x4_epi64(sumi2, 1)), q8sclsub2);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(y2[i].d * dx), _mm256_cvtepi32_ps(s256_2), acc2);
        }
        {
            const __m256i s256_3 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi3), _mm512_extracti64x4_epi64(sumi3, 1)), q8sclsub3);
            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(y3[i].d * dx), _mm256_cvtepi32_ps(s256_3), acc3);
        }
    }
    s[0] = hsum_float_8(acc0);
    s[1] = hsum_float_8(acc1);
    s[2] = hsum_float_8(acc2);
    s[3] = hsum_float_8(acc3);
#elif defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
    mc_vec_dot_q6_K_q8_K_1xK_avx2(n, s, vx, vy, 4);
#else
    for (int k = 0; k < 4; ++k) ggml_vec_dot_q6_K_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_iq1_s_q8_K_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const int nb = n / QK_K;
    const block_iq1_s * GGML_RESTRICT x = (const block_iq1_s *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    __m256 acc0 = _mm256_setzero_ps(); float acc1_0 = 0.0f;
    __m256 acc1 = _mm256_setzero_ps(); float acc1_1 = 0.0f;
    __m256 acc2 = _mm256_setzero_ps(); float acc1_2 = 0.0f;
    const __m512i zero512 = _mm512_setzero_si512();

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;
        __m512i sumi0 = _mm512_setzero_si512(); int sumi1_0 = 0;
        __m512i sumi1 = _mm512_setzero_si512(); int sumi1_1 = 0;
        __m512i sumi2 = _mm512_setzero_si512(); int sumi1_2 = 0;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib], 0x700070007000700ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib + 1], 0x700070007000700ULL);
            qs += 8;
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx1 >> 48)], iq1s_grid[(uint16_t)(packed_idx1 >> 32)], iq1s_grid[(uint16_t)(packed_idx1 >> 16)], iq1s_grid[(uint16_t)packed_idx1]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx2 >> 48)], iq1s_grid[(uint16_t)(packed_idx2 >> 32)], iq1s_grid[(uint16_t)(packed_idx2 >> 16)], iq1s_grid[(uint16_t)packed_idx2]);
            const __m512i q1b_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q1b_1), q1b_2, 1);
            const __m512i q1_abs  = _mm512_abs_epi8(q1b_512);
            const __mmask64 neg_m = _mm512_movepi8_mask(q1b_512);
            const int16_t ls1 = 2*((qh[ib+0] >> 12) & 7) + 1;
            const int16_t ls2 = 2*((qh[ib+1] >> 12) & 7) + 1;
            const __m512i v_ls = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(ls1)), _mm256_set1_epi16(ls2), 1);
            const int dsign1 = (qh[ib+0] & 0x8000 ? -1 : 1) * ls1;
            const int dsign2 = (qh[ib+1] & 0x8000 ? -1 : 1) * ls2;
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_0 += (y0[i].bsums[2*ib+0] + y0[i].bsums[2*ib+1]) * dsign1 + (y0[i].bsums[2*ib+2] + y0[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_1 += (y1[i].bsums[2*ib+0] + y1[i].bsums[2*ib+1]) * dsign1 + (y1[i].bsums[2*ib+2] + y1[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_2 += (y2[i].bsums[2*ib+0] + y2[i].bsums[2*ib+1]) * dsign1 + (y2[i].bsums[2*ib+2] + y2[i].bsums[2*ib+3]) * dsign2;
            }
        }
        {
            const float d0 = y0[i].d * dx;
            const __m256i s256_0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s256_0), acc0);
            acc1_0 += d0 * sumi1_0;
        }
        {
            const float d1 = y1[i].d * dx;
            const __m256i s256_1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(s256_1), acc1);
            acc1_1 += d1 * sumi1_1;
        }
        {
            const float d2 = y2[i].d * dx;
            const __m256i s256_2 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2), _mm512_extracti64x4_epi64(sumi2, 1));
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(s256_2), acc2);
            acc1_2 += d2 * sumi1_2;
        }
    }
    s[0] = hsum_float_8(acc0) + IQ1S_DELTA * acc1_0;
    s[1] = hsum_float_8(acc1) + IQ1S_DELTA * acc1_1;
    s[2] = hsum_float_8(acc2) + IQ1S_DELTA * acc1_2;
#else
    for (int k = 0; k < 3; ++k) ggml_vec_dot_iq1_s_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_iq2_xxs_q8_K_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const int nb = n / QK_K;
    const block_iq2_xxs * GGML_RESTRICT x = (const block_iq2_xxs *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    const __m512i zero512 = _mm512_setzero_si512();
    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        __m512i sumi0 = _mm512_setzero_si512();
        __m512i sumi1 = _mm512_setzero_si512();
        __m512i sumi2 = _mm512_setzero_si512();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            memcpy(aux32, q2, 4*sizeof(uint32_t)); q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]], iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]], iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
            const __m512i q2_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q2_1), q2_2, 1);

            const uint64_t s56 = ((uint64_t)(aux32[1] & 0x0fffffffu)) | (((uint64_t)(aux32[3] & 0x0fffffffu)) << 28);
            uint64_t m64 = _pdep_u64(s56, 0x7f7f7f7f7f7f7f7fULL);
            uint64_t p = m64 ^ (m64 >> 4);
            p ^= (p >> 2);
            p ^= (p >> 1);
            m64 |= (p & 0x0101010101010101ULL) << 7;
            const __mmask64 neg_m = (__mmask64)m64;

            const uint16_t ls1 = 2*(aux32[1] >> 28) + 1;
            const uint16_t ls2 = 2*(aux32[3] >> 28) + 1;
            const __m512i v_ls = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(ls1)), _mm256_set1_epi16(ls2), 1);
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
        }
        {
            const __m256i s256_0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y0[i].d), _mm256_cvtepi32_ps(s256_0), acc0);
        }
        {
            const __m256i s256_1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y1[i].d), _mm256_cvtepi32_ps(s256_1), acc1);
        }
        {
            const __m256i s256_2 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2), _mm512_extracti64x4_epi64(sumi2, 1));
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y2[i].d), _mm256_cvtepi32_ps(s256_2), acc2);
        }
    }
    s[0] = 0.125f * hsum_float_8(acc0);
    s[1] = 0.125f * hsum_float_8(acc1);
    s[2] = 0.125f * hsum_float_8(acc2);
#else
    for (int k = 0; k < 3; ++k) ggml_vec_dot_iq2_xxs_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_iq1_m_q8_K_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const int nb = n / QK_K;
    const block_iq1_m * GGML_RESTRICT x = (const block_iq1_m *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    __m256 acc1_0 = _mm256_setzero_ps(), acc2_0 = _mm256_setzero_ps();
    __m256 acc1_1 = _mm256_setzero_ps(), acc2_1 = _mm256_setzero_ps();
    __m256 acc1_2 = _mm256_setzero_ps(), acc2_2 = _mm256_setzero_ps();
    iq1m_scale_t scale;
    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mtwo8 = _mm256_set1_epi8(2);
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);

    for (int i = 0; i < nb; ++i) {
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const float dx = GGML_CPU_FP16_TO_FP32(scale.f16);

        __m256i scales = _mm256_set1_epi64x(*(const uint64_t*)sc);
        scales = _mm256_srlv_epi64(scales, scales_shift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);

        __m256i scales_idx1 = _mm256_set1_epi16(0x0100);
        __m256i scales_idx2 = _mm256_add_epi8(scales_idx1, _mm256_set1_epi8(8));
        __m512i sumi1_0 = _mm512_setzero_si512(), sumi2_0 = _mm512_setzero_si512();
        __m512i sumi1_1 = _mm512_setzero_si512(), sumi2_1 = _mm512_setzero_si512();
        __m512i sumi1_2 = _mm512_setzero_si512(), sumi2_2 = _mm512_setzero_si512();
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL)
                                       | _pdep_u64(*(const uint16_t*)(qh) & 0x7777, 0xf000f000f000f00ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL)
                                       | _pdep_u64(*(const uint16_t*)(qh + 2) & 0x7777, 0xf000f000f000f00ULL);
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx1 >> 48)], iq1s_grid[(uint16_t)(packed_idx1 >> 32)], iq1s_grid[(uint16_t)(packed_idx1 >> 16)], iq1s_grid[(uint16_t)packed_idx1]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx2 >> 48)], iq1s_grid[(uint16_t)(packed_idx2 >> 32)], iq1s_grid[(uint16_t)(packed_idx2 >> 16)], iq1s_grid[(uint16_t)packed_idx2]);
            const __m512i q1b_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q1b_1), q1b_2, 1);
            const __m512i q1_abs  = _mm512_abs_epi8(q1b_512);
            const __mmask64 q1_neg = _mm512_movepi8_mask(q1b_512);

            const uint64_t delta_sign = _pdep_u64(*(const uint32_t*)(qh) & 0x88888888, 0xf0f0f0f0f0f0f0f0ULL);
            const __m256i delta1 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_set1_epi32(delta_sign)));
            const __m256i delta2 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_set1_epi32(delta_sign >> 32)));
            const __m512i delta_512 = _mm512_inserti64x4(_mm512_castsi256_si512(delta1), delta2, 1);
            const __mmask64 delta_neg = _mm512_movepi8_mask(delta_512);

            const __m256i scale1 = _mm256_shuffle_epi8(scales, scales_idx1);
            const __m256i scale2 = _mm256_shuffle_epi8(scales, scales_idx2);
            scales_idx1 = _mm256_add_epi8(scales_idx1, mtwo8);
            scales_idx2 = _mm256_add_epi8(scales_idx2, mtwo8);
            const __m512i scale_512 = _mm512_inserti64x4(_mm512_castsi256_si512(scale1), scale2, 1);
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_0 = _mm512_add_epi32(sumi1_0, _mm512_madd_epi16(dot12, scale_512));
                sumi2_0 = _mm512_add_epi32(sumi2_0, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_1 = _mm512_add_epi32(sumi1_1, _mm512_madd_epi16(dot12, scale_512));
                sumi2_1 = _mm512_add_epi32(sumi2_1, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_2 = _mm512_add_epi32(sumi1_2, _mm512_madd_epi16(dot12, scale_512));
                sumi2_2 = _mm512_add_epi32(sumi2_2, _mm512_madd_epi16(dot34, scale_512));
            }
            qs += 8; qh += 4;
        }
        {
            const __m256 d0 = _mm256_set1_ps(y0[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_0), _mm512_extracti64x4_epi64(sumi1_0, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_0), _mm512_extracti64x4_epi64(sumi2_0, 1));
            acc1_0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s1_256), acc1_0);
            acc2_0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s2_256), acc2_0);
        }
        {
            const __m256 d1 = _mm256_set1_ps(y1[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_1), _mm512_extracti64x4_epi64(sumi1_1, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_1), _mm512_extracti64x4_epi64(sumi2_1, 1));
            acc1_1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(s1_256), acc1_1);
            acc2_1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(s2_256), acc2_1);
        }
        {
            const __m256 d2 = _mm256_set1_ps(y2[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_2), _mm512_extracti64x4_epi64(sumi1_2, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_2), _mm512_extracti64x4_epi64(sumi2_2, 1));
            acc1_2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(s1_256), acc1_2);
            acc2_2 = _mm256_fmadd_ps(d2, _mm256_cvtepi32_ps(s2_256), acc2_2);
        }
    }
    const __m256 v_delta = _mm256_set1_ps(IQ1M_DELTA);
    s[0] = hsum_float_8(_mm256_fmadd_ps(acc2_0, v_delta, acc1_0));
    s[1] = hsum_float_8(_mm256_fmadd_ps(acc2_1, v_delta, acc1_1));
    s[2] = hsum_float_8(_mm256_fmadd_ps(acc2_2, v_delta, acc1_2));
#else
    for (int k = 0; k < 3; ++k) ggml_vec_dot_iq1_m_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_q5_K_q8_K_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int nb = n / QK_K;
    const block_q5_K * GGML_RESTRICT x = (const block_q5_K *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone  = _mm256_set1_epi8(1);
    __m256 acc0 = _mm256_setzero_ps(); float summs0 = 0.0f;
    __m256 acc1 = _mm256_setzero_ps(); float summs1 = 0.0f;
    __m256 acc2 = _mm256_setzero_ps(); float summs2 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q5 = x[i].qs;
        const float dx   = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y0[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs0 += y0[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y1[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs1 += y1[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y2[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs2 += y2[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = MM256_SET_M128I(sc128, sc128);
        const __m256i hbits  = _mm256_loadu_si256((const __m256i*)x[i].qh);
        __m256i hmask = mone;
        __m512i sumi0 = _mm512_setzero_si512();
        __m512i sumi1 = _mm512_setzero_si512();
        __m512i sumi2 = _mm512_setzero_si512();
        int bit = 0;

        for (int j = 0; j < QK_K/64; ++j) {
            const __m256i scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));
            const __m256i q5bits  = _mm256_loadu_si256((const __m256i*)q5); q5 += 32;

            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m512i q5_01 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_0), q5_1, 1);
            const __m512i sc_01 = _mm512_inserti64x4(_mm512_castsi256_si512(scale_0), scale_1, 1);
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 64*j));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 64*j));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 64*j));
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
        }
        {
            const __m256i s256_0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(y0[i].d * dx), _mm256_cvtepi32_ps(s256_0), acc0);
        }
        {
            const __m256i s256_1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(y1[i].d * dx), _mm256_cvtepi32_ps(s256_1), acc1);
        }
        {
            const __m256i s256_2 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2), _mm512_extracti64x4_epi64(sumi2, 1));
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(y2[i].d * dx), _mm256_cvtepi32_ps(s256_2), acc2);
        }
    }
    s[0] = hsum_float_8(acc0) + summs0;
    s[1] = hsum_float_8(acc1) + summs1;
    s[2] = hsum_float_8(acc2) + summs2;
#elif defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
    mc_vec_dot_q5_K_q8_K_1xK_avx2(n, s, vx, vy, 3);
#else
    for (int k = 0; k < 3; ++k) ggml_vec_dot_q5_K_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_q6_K_q8_K_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int nb = n / QK_K;
    const block_q6_K * GGML_RESTRICT x = (const block_q6_K *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const block_q8_K * GGML_RESTRICT y2 = (const block_q8_K *)vy[2];
    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const __m128i scales    = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        const __m256i q8sclsub0 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y0[i].bsums), scales_16), 5);
        const __m256i q8sclsub1 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y1[i].bsums), scales_16), 5);
        const __m256i q8sclsub2 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y2[i].bsums), scales_16), 5);
        __m512i sumi0 = _mm512_setzero_si512();
        __m512i sumi1 = _mm512_setzero_si512();
        __m512i sumi2 = _mm512_setzero_si512();
        int is = 0;
        for (int j = 0; j < QK_K/128; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh); qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            const __m256i sc16_0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 0)));
            const __m256i sc16_1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 1)));
            const __m256i sc16_2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 2)));
            const __m256i sc16_3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 3)));
            is += 4;

            const __m512i q6_01 = _mm512_inserti64x4(_mm512_castsi256_si512(q4_0), q4_1, 1);
            const __m512i q6_23 = _mm512_inserti64x4(_mm512_castsi256_si512(q4_2), q4_3, 1);
            const __m512i sc_01 = _mm512_inserti64x4(_mm512_castsi256_si512(sc16_0), sc16_1, 1);
            const __m512i sc_23 = _mm512_inserti64x4(_mm512_castsi256_si512(sc16_2), sc16_3, 1);
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 128*j + 64));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 128*j + 64));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y2[i].qs + 128*j + 64));
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi2 = _mm512_add_epi32(sumi2, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
        }
        {
            const __m256i s256_0 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1)), q8sclsub0);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(y0[i].d * dx), _mm256_cvtepi32_ps(s256_0), acc0);
        }
        {
            const __m256i s256_1 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1)), q8sclsub1);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(y1[i].d * dx), _mm256_cvtepi32_ps(s256_1), acc1);
        }
        {
            const __m256i s256_2 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi2), _mm512_extracti64x4_epi64(sumi2, 1)), q8sclsub2);
            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(y2[i].d * dx), _mm256_cvtepi32_ps(s256_2), acc2);
        }
    }
    s[0] = hsum_float_8(acc0);
    s[1] = hsum_float_8(acc1);
    s[2] = hsum_float_8(acc2);
#elif defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
    mc_vec_dot_q6_K_q8_K_1xK_avx2(n, s, vx, vy, 3);
#else
    for (int k = 0; k < 3; ++k) ggml_vec_dot_q6_K_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_iq1_s_q8_K_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const int nb = n / QK_K;
    const block_iq1_s * GGML_RESTRICT x = (const block_iq1_s *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    __m256 acc0 = _mm256_setzero_ps(); float acc1_0 = 0.0f;
    __m256 acc1 = _mm256_setzero_ps(); float acc1_1 = 0.0f;
    const __m512i zero512 = _mm512_setzero_si512();

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;
        __m512i sumi0 = _mm512_setzero_si512(); int sumi1_0 = 0;
        __m512i sumi1 = _mm512_setzero_si512(); int sumi1_1 = 0;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib], 0x700070007000700ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL) | _pdep_u64(qh[ib + 1], 0x700070007000700ULL);
            qs += 8;
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx1 >> 48)], iq1s_grid[(uint16_t)(packed_idx1 >> 32)], iq1s_grid[(uint16_t)(packed_idx1 >> 16)], iq1s_grid[(uint16_t)packed_idx1]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx2 >> 48)], iq1s_grid[(uint16_t)(packed_idx2 >> 32)], iq1s_grid[(uint16_t)(packed_idx2 >> 16)], iq1s_grid[(uint16_t)packed_idx2]);
            const __m512i q1b_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q1b_1), q1b_2, 1);
            const __m512i q1_abs  = _mm512_abs_epi8(q1b_512);
            const __mmask64 neg_m = _mm512_movepi8_mask(q1b_512);
            const int16_t ls1 = 2*((qh[ib+0] >> 12) & 7) + 1;
            const int16_t ls2 = 2*((qh[ib+1] >> 12) & 7) + 1;
            const __m512i v_ls = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(ls1)), _mm256_set1_epi16(ls2), 1);
            const int dsign1 = (qh[ib+0] & 0x8000 ? -1 : 1) * ls1;
            const int dsign2 = (qh[ib+1] & 0x8000 ? -1 : 1) * ls2;
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_0 += (y0[i].bsums[2*ib+0] + y0[i].bsums[2*ib+1]) * dsign1 + (y0[i].bsums[2*ib+2] + y0[i].bsums[2*ib+3]) * dsign2;
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 32*ib));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(_mm512_maddubs_epi16(q1_abs, q8_s), v_ls));
                sumi1_1 += (y1[i].bsums[2*ib+0] + y1[i].bsums[2*ib+1]) * dsign1 + (y1[i].bsums[2*ib+2] + y1[i].bsums[2*ib+3]) * dsign2;
            }
        }
        {
            const float d0 = y0[i].d * dx;
            const __m256i s256_0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s256_0), acc0);
            acc1_0 += d0 * sumi1_0;
        }
        {
            const float d1 = y1[i].d * dx;
            const __m256i s256_1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(s256_1), acc1);
            acc1_1 += d1 * sumi1_1;
        }
    }
    s[0] = hsum_float_8(acc0) + IQ1S_DELTA * acc1_0;
    s[1] = hsum_float_8(acc1) + IQ1S_DELTA * acc1_1;
#else
    for (int k = 0; k < 2; ++k) ggml_vec_dot_iq1_s_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_iq2_xxs_q8_K_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const int nb = n / QK_K;
    const block_iq2_xxs * GGML_RESTRICT x = (const block_iq2_xxs *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m512i zero512 = _mm512_setzero_si512();
    uint32_t aux32[4];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        __m512i sumi0 = _mm512_setzero_si512();
        __m512i sumi1 = _mm512_setzero_si512();
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            memcpy(aux32, q2, 4*sizeof(uint32_t)); q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]], iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]], iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
            const __m512i q2_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q2_1), q2_2, 1);

            const uint64_t s56 = ((uint64_t)(aux32[1] & 0x0fffffffu)) | (((uint64_t)(aux32[3] & 0x0fffffffu)) << 28);
            uint64_t m64 = _pdep_u64(s56, 0x7f7f7f7f7f7f7f7fULL);
            uint64_t p = m64 ^ (m64 >> 4);
            p ^= (p >> 2);
            p ^= (p >> 1);
            m64 |= (p & 0x0101010101010101ULL) << 7;
            const __mmask64 neg_m = (__mmask64)m64;

            const uint16_t ls1 = 2*(aux32[1] >> 28) + 1;
            const uint16_t ls2 = 2*(aux32[3] >> 28) + 1;
            const __m512i v_ls = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi16(ls1)), _mm256_set1_epi16(ls2), 1);
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 32*ib32));
                const __m512i q8_s   = _mm512_mask_sub_epi8(q8_all, neg_m, zero512, q8_all);
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(_mm512_maddubs_epi16(q2_512, q8_s), v_ls));
            }
        }
        {
            const __m256i s256_0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y0[i].d), _mm256_cvtepi32_ps(s256_0), acc0);
        }
        {
            const __m256i s256_1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(dx * y1[i].d), _mm256_cvtepi32_ps(s256_1), acc1);
        }
    }
    s[0] = 0.125f * hsum_float_8(acc0);
    s[1] = 0.125f * hsum_float_8(acc1);
#else
    for (int k = 0; k < 2; ++k) ggml_vec_dot_iq2_xxs_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_iq1_m_q8_K_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__BMI2__)
    const int nb = n / QK_K;
    const block_iq1_m * GGML_RESTRICT x = (const block_iq1_m *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    __m256 acc1_0 = _mm256_setzero_ps(), acc2_0 = _mm256_setzero_ps();
    __m256 acc1_1 = _mm256_setzero_ps(), acc2_1 = _mm256_setzero_ps();
    iq1m_scale_t scale;
    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mtwo8 = _mm256_set1_epi8(2);
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);

    for (int i = 0; i < nb; ++i) {
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const float dx = GGML_CPU_FP16_TO_FP32(scale.f16);

        __m256i scales = _mm256_set1_epi64x(*(const uint64_t*)sc);
        scales = _mm256_srlv_epi64(scales, scales_shift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);

        __m256i scales_idx1 = _mm256_set1_epi16(0x0100);
        __m256i scales_idx2 = _mm256_add_epi8(scales_idx1, _mm256_set1_epi8(8));
        __m512i sumi1_0 = _mm512_setzero_si512(), sumi2_0 = _mm512_setzero_si512();
        __m512i sumi1_1 = _mm512_setzero_si512(), sumi2_1 = _mm512_setzero_si512();
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint64_t packed_idx1 = _pdep_u64(*(const uint32_t *)qs, 0x00ff00ff00ff00ffULL)
                                       | _pdep_u64(*(const uint16_t*)(qh) & 0x7777, 0xf000f000f000f00ULL);
            const uint64_t packed_idx2 = _pdep_u64(*(const uint32_t *)(qs + 4), 0x00ff00ff00ff00ffULL)
                                       | _pdep_u64(*(const uint16_t*)(qh + 2) & 0x7777, 0xf000f000f000f00ULL);
            const __m256i q1b_1 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx1 >> 48)], iq1s_grid[(uint16_t)(packed_idx1 >> 32)], iq1s_grid[(uint16_t)(packed_idx1 >> 16)], iq1s_grid[(uint16_t)packed_idx1]);
            const __m256i q1b_2 = _mm256_set_epi64x(iq1s_grid[(uint16_t)(packed_idx2 >> 48)], iq1s_grid[(uint16_t)(packed_idx2 >> 32)], iq1s_grid[(uint16_t)(packed_idx2 >> 16)], iq1s_grid[(uint16_t)packed_idx2]);
            const __m512i q1b_512 = _mm512_inserti64x4(_mm512_castsi256_si512(q1b_1), q1b_2, 1);
            const __m512i q1_abs  = _mm512_abs_epi8(q1b_512);
            const __mmask64 q1_neg = _mm512_movepi8_mask(q1b_512);

            const uint64_t delta_sign = _pdep_u64(*(const uint32_t*)(qh) & 0x88888888, 0xf0f0f0f0f0f0f0f0ULL);
            const __m256i delta1 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_set1_epi32(delta_sign)));
            const __m256i delta2 = _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(_mm_set1_epi32(delta_sign >> 32)));
            const __m512i delta_512 = _mm512_inserti64x4(_mm512_castsi256_si512(delta1), delta2, 1);
            const __mmask64 delta_neg = _mm512_movepi8_mask(delta_512);

            const __m256i scale1 = _mm256_shuffle_epi8(scales, scales_idx1);
            const __m256i scale2 = _mm256_shuffle_epi8(scales, scales_idx2);
            scales_idx1 = _mm256_add_epi8(scales_idx1, mtwo8);
            scales_idx2 = _mm256_add_epi8(scales_idx2, mtwo8);
            const __m512i scale_512 = _mm512_inserti64x4(_mm512_castsi256_si512(scale1), scale2, 1);
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_0 = _mm512_add_epi32(sumi1_0, _mm512_madd_epi16(dot12, scale_512));
                sumi2_0 = _mm512_add_epi32(sumi2_0, _mm512_madd_epi16(dot34, scale_512));
            }
            {
                const __m512i q8_all = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 32*ib));
                const __m512i dot12  = _mm512_maddubs_epi16(q1_abs, _mm512_mask_sub_epi8(q8_all, q1_neg, zero512, q8_all));
                const __m512i dot34  = _mm512_maddubs_epi16(ones512, _mm512_mask_sub_epi8(q8_all, delta_neg, zero512, q8_all));
                sumi1_1 = _mm512_add_epi32(sumi1_1, _mm512_madd_epi16(dot12, scale_512));
                sumi2_1 = _mm512_add_epi32(sumi2_1, _mm512_madd_epi16(dot34, scale_512));
            }
            qs += 8; qh += 4;
        }
        {
            const __m256 d0 = _mm256_set1_ps(y0[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_0), _mm512_extracti64x4_epi64(sumi1_0, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_0), _mm512_extracti64x4_epi64(sumi2_0, 1));
            acc1_0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s1_256), acc1_0);
            acc2_0 = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s2_256), acc2_0);
        }
        {
            const __m256 d1 = _mm256_set1_ps(y1[i].d * dx);
            const __m256i s1_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1_1), _mm512_extracti64x4_epi64(sumi1_1, 1));
            const __m256i s2_256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi2_1), _mm512_extracti64x4_epi64(sumi2_1, 1));
            acc1_1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(s1_256), acc1_1);
            acc2_1 = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(s2_256), acc2_1);
        }
    }
    const __m256 v_delta = _mm256_set1_ps(IQ1M_DELTA);
    s[0] = hsum_float_8(_mm256_fmadd_ps(acc2_0, v_delta, acc1_0));
    s[1] = hsum_float_8(_mm256_fmadd_ps(acc2_1, v_delta, acc1_1));
#else
    for (int k = 0; k < 2; ++k) ggml_vec_dot_iq1_m_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_q5_K_q8_K_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int nb = n / QK_K;
    const block_q5_K * GGML_RESTRICT x = (const block_q5_K *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone  = _mm256_set1_epi8(1);
    __m256 acc0 = _mm256_setzero_ps(); float summs0 = 0.0f;
    __m256 acc1 = _mm256_setzero_ps(); float summs1 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q5 = x[i].qs;
        const float dx   = GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = -GGML_CPU_FP16_TO_FP32(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y0[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs0 += y0[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y1[i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins128, q8s);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs1 += y1[i].d * dmin * _mm_extract_epi32(hsum, 0);
        }
        const __m128i sc128  = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = MM256_SET_M128I(sc128, sc128);
        const __m256i hbits  = _mm256_loadu_si256((const __m256i*)x[i].qh);
        __m256i hmask = mone;
        __m512i sumi0 = _mm512_setzero_si512();
        __m512i sumi1 = _mm512_setzero_si512();
        int bit = 0;

        for (int j = 0; j < QK_K/64; ++j) {
            const __m256i scale_0 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2*j+1));
            const __m256i q5bits  = _mm256_loadu_si256((const __m256i*)q5); q5 += 32;

            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m512i q5_01 = _mm512_inserti64x4(_mm512_castsi256_si512(q5_0), q5_1, 1);
            const __m512i sc_01 = _mm512_inserti64x4(_mm512_castsi256_si512(scale_0), scale_1, 1);
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 64*j));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 64*j));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q5_01, q8_01)));
            }
        }
        {
            const __m256i s256_0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1));
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(y0[i].d * dx), _mm256_cvtepi32_ps(s256_0), acc0);
        }
        {
            const __m256i s256_1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1));
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(y1[i].d * dx), _mm256_cvtepi32_ps(s256_1), acc1);
        }
    }
    s[0] = hsum_float_8(acc0) + summs0;
    s[1] = hsum_float_8(acc1) + summs1;
#elif defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
    mc_vec_dot_q5_K_q8_K_1xK_avx2(n, s, vx, vy, 2);
#else
    for (int k = 0; k < 2; ++k) ggml_vec_dot_q5_K_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

void ggml_vec_dot_q6_K_q8_K_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int nb = n / QK_K;
    const block_q6_K * GGML_RESTRICT x = (const block_q6_K *)vx;
    const block_q8_K * GGML_RESTRICT y0 = (const block_q8_K *)vy[0];
    const block_q8_K * GGML_RESTRICT y1 = (const block_q8_K *)vy[1];
    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const __m128i scales    = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        const __m256i q8sclsub0 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y0[i].bsums), scales_16), 5);
        const __m256i q8sclsub1 = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)y1[i].bsums), scales_16), 5);
        __m512i sumi0 = _mm512_setzero_si512();
        __m512i sumi1 = _mm512_setzero_si512();
        int is = 0;
        for (int j = 0; j < QK_K/128; ++j) {
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh); qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            const __m256i sc16_0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 0)));
            const __m256i sc16_1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 1)));
            const __m256i sc16_2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 2)));
            const __m256i sc16_3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, get_scale_shuffle(is + 3)));
            is += 4;

            const __m512i q6_01 = _mm512_inserti64x4(_mm512_castsi256_si512(q4_0), q4_1, 1);
            const __m512i q6_23 = _mm512_inserti64x4(_mm512_castsi256_si512(q4_2), q4_3, 1);
            const __m512i sc_01 = _mm512_inserti64x4(_mm512_castsi256_si512(sc16_0), sc16_1, 1);
            const __m512i sc_23 = _mm512_inserti64x4(_mm512_castsi256_si512(sc16_2), sc16_3, 1);
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y0[i].qs + 128*j + 64));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi0 = _mm512_add_epi32(sumi0, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
            {
                const __m512i q8_01 = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 128*j +  0));
                const __m512i q8_23 = _mm512_loadu_si512((const __m512i *)(y1[i].qs + 128*j + 64));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(sc_01, _mm512_maddubs_epi16(q6_01, q8_01)));
                sumi1 = _mm512_add_epi32(sumi1, _mm512_madd_epi16(sc_23, _mm512_maddubs_epi16(q6_23, q8_23)));
            }
        }
        {
            const __m256i s256_0 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi0), _mm512_extracti64x4_epi64(sumi0, 1)), q8sclsub0);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(y0[i].d * dx), _mm256_cvtepi32_ps(s256_0), acc0);
        }
        {
            const __m256i s256_1 = _mm256_sub_epi32(_mm256_add_epi32(_mm512_castsi512_si256(sumi1), _mm512_extracti64x4_epi64(sumi1, 1)), q8sclsub1);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(y1[i].d * dx), _mm256_cvtepi32_ps(s256_1), acc1);
        }
    }
    s[0] = hsum_float_8(acc0);
    s[1] = hsum_float_8(acc1);
#elif defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
    mc_vec_dot_q6_K_q8_K_1xK_avx2(n, s, vx, vy, 2);
#else
    for (int k = 0; k < 2; ++k) ggml_vec_dot_q6_K_q8_K(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
}

// ============================================================================
// AVX-512 VNNI + BW 512-bit Multi-Column (1x8, 1x4, 1x3, 1x2) Fast Paths
// for Q1_0, signed-scale Q2_0, Q8_0, and MXFP4 (zero %zmm leak on -avx2)
// ============================================================================

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
static inline void ggml_vec_dot_q1_0_q8_0_1xK_avx512(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    const int nb = n / QK1_0;
    const block_q1_0 * GGML_RESTRICT x = (const block_q1_0 *) vx;
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);
    const bool nt_pf = ggml_cpu_nt_stream_active;
    __m512 acc[8];
    for (int k = 0; k < K; ++k) {
        acc[k] = _mm512_setzero_ps();
    }

    for (int ib = 0; ib < nb; ++ib) {
        if (nt_pf && ib + 4 < nb) {
            _mm_prefetch((const char *) &x[ib + 4], _MM_HINT_NTA);
        }
        const float d0 = GGML_CPU_FP16_TO_FP32(x[ib].d);
        uint64_t bits01, bits23;
        memcpy(&bits01, &x[ib].qs[0], sizeof(uint64_t));
        memcpy(&bits23, &x[ib].qs[8], sizeof(uint64_t));
        const __m512i u01 = _mm512_maskz_set1_epi8((__mmask64) bits01, 2);
        const __m512i u23 = _mm512_maskz_set1_epi8((__mmask64) bits23, 2);

        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT y_ptr = ((const block_q8_0 *) vy[k]) + ib * 4;
            const __m512i qy01 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y_ptr[0].qs)),
                    _mm256_loadu_si256((const __m256i *) y_ptr[1].qs), 1);
            const __m512i qy23 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y_ptr[2].qs)),
                    _mm256_loadu_si256((const __m256i *) y_ptr[3].qs), 1);
            const __m512i s01 = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, u01, qy01), _mm512_dpbusd_epi32(zero512, ones512, qy01));
            const __m512i s23 = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, u23, qy23), _mm512_dpbusd_epi32(zero512, ones512, qy23));
            const __m512 sc01 = mc_insertf32x8_hi(
                    _mm512_castps256_ps512(_mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(y_ptr[0].d))),
                    _mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(y_ptr[1].d)));
            const __m512 sc23 = mc_insertf32x8_hi(
                    _mm512_castps256_ps512(_mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(y_ptr[2].d))),
                    _mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(y_ptr[3].d)));
            acc[k] = _mm512_fmadd_ps(sc01, _mm512_cvtepi32_ps(s01), acc[k]);
            acc[k] = _mm512_fmadd_ps(sc23, _mm512_cvtepi32_ps(s23), acc[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_16(acc[k]);
    }
}

static inline void ggml_vec_dot_q2_0_q8_0_1xK_avx512(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    const int nb = n / QK2_0;
    const block_q2_0 * GGML_RESTRICT x = (const block_q2_0 *) vx;
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i ones512 = _mm512_set1_epi8(1);
    const bool nt_pf = ggml_cpu_nt_stream_active;
    __m512 acc[8];
    for (int k = 0; k < K; ++k) {
        acc[k] = _mm512_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        if (nt_pf && i + 4 < nb) {
            _mm_prefetch((const char *) &x[i + 4], _MM_HINT_NTA);
        }
        const float   dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        const __m512i v  = q2_0_unpack_64_avx512(x[i].qs);
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT y_ptr = ((const block_q8_0 *) vy[k]) + 2 * i;
            const __m512i qy = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) y_ptr[0].qs)),
                    _mm256_loadu_si256((const __m256i *) y_ptr[1].qs), 1);
            const __m512i p  = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, v, qy), _mm512_dpbusd_epi32(zero512, ones512, qy));
            const __m512  sc = mc_insertf32x8_hi(
                    _mm512_castps256_ps512(_mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(y_ptr[0].d))),
                    _mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(y_ptr[1].d)));
            acc[k] = _mm512_fmadd_ps(sc, _mm512_cvtepi32_ps(p), acc[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_16(acc[k]);
    }
}

static inline void ggml_vec_dot_q8_0_q8_0_1xK_avx512(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    const int nb = n / QK8_0;
    const block_q8_0 * GGML_RESTRICT x = (const block_q8_0 *) vx;
    const __m512i zero512     = _mm512_setzero_si512();
    const __m512i bias128_512 = _mm512_set1_epi8((char) 0x80);
    const bool nt_pf = ggml_cpu_nt_stream_active;
    __m512 acc[8];
    for (int k = 0; k < K; ++k) {
        acc[k] = _mm512_setzero_ps();
    }

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (nt_pf && ib + 6 < nb) {
            _mm_prefetch((const char *) &x[ib + 6], _MM_HINT_NTA);
        }
        const float dx0 = GGML_CPU_FP16_TO_FP32(x[ib + 0].d);
        const float dx1 = GGML_CPU_FP16_TO_FP32(x[ib + 1].d);
        const __m512i qx01 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[ib + 0].qs)),
                _mm256_loadu_si256((const __m256i *) x[ib + 1].qs), 1);
        const __m512i u01  = _mm512_xor_si512(qx01, bias128_512);
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
            const __m512i qy01 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) yk[ib + 0].qs)),
                    _mm256_loadu_si256((const __m256i *) yk[ib + 1].qs), 1);
            const __m512i p01  = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, u01, qy01), _mm512_dpbusd_epi32(zero512, bias128_512, qy01));
            const __m512  sc01 = mc_insertf32x8_hi(
                    _mm512_castps256_ps512(_mm256_set1_ps(dx0 * GGML_CPU_FP16_TO_FP32(yk[ib + 0].d))),
                    _mm256_set1_ps(dx1 * GGML_CPU_FP16_TO_FP32(yk[ib + 1].d)));
            acc[k] = _mm512_fmadd_ps(sc01, _mm512_cvtepi32_ps(p01), acc[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        float sumf = hsum_float_16(acc[k]);
        if (ib < nb) {
            float tail = 0.0f;
            const block_q8_0 * yk = (const block_q8_0 *) vy[k];
            ggml_vec_dot_q8_0_q8_0(QK8_0, &tail, 0, &x[ib], 0, &yk[ib], 0, 1);
            sumf += tail;
        }
        s[k] = sumf;
    }
}

static inline void ggml_vec_dot_mxfp4_q8_0_1xK_avx512(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    const int nb = n / QK_MXFP4;
    const block_mxfp4 * GGML_RESTRICT x = (const block_mxfp4 *) vx;
    const __m128i lut128  = _mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_fp4), _mm_set1_epi8(16));
    const __m512i lut512  = _mm512_broadcast_i32x4(lut128);
    const __m512i m4b512  = _mm512_set1_epi8(0x0f);
    const __m512i zero512 = _mm512_setzero_si512();
    const __m512i bias512 = _mm512_set1_epi8(16);
    const bool nt_pf = ggml_cpu_nt_stream_active;
    __m512 acc[8];
    for (int k = 0; k < K; ++k) {
        acc[k] = _mm512_setzero_ps();
    }

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (nt_pf && ib + 6 < nb) {
            _mm_prefetch((const char *) &x[ib + 6], _MM_HINT_NTA);
        }
        const float dx0 = GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 0].e);
        const float dx1 = GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 1].e);
        const __m128i q4_0  = _mm_loadu_si128((const __m128i *) x[ib + 0].qs);
        const __m128i q4_1  = _mm_loadu_si128((const __m128i *) x[ib + 1].qs);
        const __m256i nib0  = MM256_SET_M128I(_mm_srli_epi16(q4_0, 4), q4_0);
        const __m256i nib1  = MM256_SET_M128I(_mm_srli_epi16(q4_1, 4), q4_1);
        const __m512i nib01 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(nib0), nib1, 1), m4b512);
        const __m512i u01   = _mm512_shuffle_epi8(lut512, nib01);
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
            const __m512i qy01 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) yk[ib + 0].qs)),
                    _mm256_loadu_si256((const __m256i *) yk[ib + 1].qs), 1);
            const __m512i p01  = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, u01, qy01), _mm512_dpbusd_epi32(zero512, bias512, qy01));
            const __m512  sc01 = mc_insertf32x8_hi(
                    _mm512_castps256_ps512(_mm256_set1_ps(dx0 * GGML_CPU_FP16_TO_FP32(yk[ib + 0].d))),
                    _mm256_set1_ps(dx1 * GGML_CPU_FP16_TO_FP32(yk[ib + 1].d)));
            acc[k] = _mm512_fmadd_ps(sc01, _mm512_cvtepi32_ps(p01), acc[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        float sumf = hsum_float_16(acc[k]);
        if (ib < nb) {
            float tail = 0.0f;
            const block_q8_0 * yk = (const block_q8_0 *) vy[k];
            ggml_vec_dot_mxfp4_q8_0(QK_MXFP4, &tail, 0, &x[ib], 0, &yk[ib], 0, 1);
            sumf += tail;
        }
        s[k] = sumf;
    }
}
#elif defined(__AVX2__)
static inline __m256 mc_fmadd_ps_avx2(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline void ggml_vec_dot_q1_0_q8_0_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    if (K == 8) {
        ggml_vec_dot_q1_0_q8_0_1xK_avx2(n, s,     vx, vy,     4);
        ggml_vec_dot_q1_0_q8_0_1xK_avx2(n, s + 4, vx, vy + 4, 4);
        return;
    }
    const int nb = n / QK1_0;
    const block_q1_0 * GGML_RESTRICT x = (const block_q1_0 *) vx;
    const __m256i ones_8    = _mm256_set1_epi8(1);
    const __m256i ones_16   = _mm256_set1_epi16(1);
    const __m256i byte_shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_masks = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, (char) -128, 1, 2, 4, 8, 16, 32, 64, (char) -128,
            1, 2, 4, 8, 16, 32, 64, (char) -128, 1, 2, 4, 8, 16, 32, 64, (char) -128);
    const __m256i zero = _mm256_setzero_si256();
    const bool nt_pf = ggml_cpu_nt_stream_active;

    __m256 acc[4];
    for (int k = 0; k < K; ++k) {
        acc[k] = _mm256_setzero_ps();
    }

    for (int ib = 0; ib < nb; ++ib) {
        if (nt_pf && ib + 4 < nb) {
            _mm_prefetch((const char *) &x[ib + 4], _MM_HINT_NTA);
        }
        const float d0 = GGML_CPU_FP16_TO_FP32(x[ib].d);
        for (int sub = 0; sub < 4; ++sub) {
            uint32_t qs32;
            memcpy(&qs32, x[ib].qs + sub * 4, sizeof(qs32));
            const __m256i sm = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qs32), byte_shuf), bit_masks), zero);
            for (int k = 0; k < K; ++k) {
                const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
                const __m256i qy  = _mm256_loadu_si256((const __m256i *) yk[ib * 4 + sub].qs);
                const __m256i sy  = _mm256_sub_epi8(_mm256_xor_si256(qy, sm), sm);
                const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_8, sy), ones_16);
                const __m256  sc  = _mm256_set1_ps(d0 * GGML_CPU_FP16_TO_FP32(yk[ib * 4 + sub].d));
                acc[k] = mc_fmadd_ps_avx2(sc, _mm256_cvtepi32_ps(s32), acc[k]);
            }
        }
    }

    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(acc[k]);
    }
}

static inline __attribute__((always_inline)) void ggml_vec_dot_q2_0_q8_0_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    if (K == 8) {
        mc_vec_dot_q2_0_q8_0_1xK(n, s,     vx, vy,     4);
        mc_vec_dot_q2_0_q8_0_1xK(n, s + 4, vx, vy + 4, 4);
        return;
    }
    mc_vec_dot_q2_0_q8_0_1xK(n, s, vx, vy, K);
}

static inline void ggml_vec_dot_q8_0_q8_0_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    if (K == 8) {
        ggml_vec_dot_q8_0_q8_0_1xK_avx2(n, s,     vx, vy,     4);
        ggml_vec_dot_q8_0_q8_0_1xK_avx2(n, s + 4, vx, vy + 4, 4);
        return;
    }
    const int nb = n / QK8_0;
    const block_q8_0 * GGML_RESTRICT x = (const block_q8_0 *) vx;
#if defined(__AVXVNNI__)
    const __m256i zero256 = _mm256_setzero_si256();
    const __m256i bias128 = _mm256_set1_epi8((char) 0x80);
#else
    const __m256i ones_16 = _mm256_set1_epi16(1);
#endif
    const bool nt_pf = ggml_cpu_nt_stream_active;

    __m256 acc[4];
    for (int k = 0; k < K; ++k) {
        acc[k] = _mm256_setzero_ps();
    }

    for (int ib = 0; ib < nb; ++ib) {
        if (nt_pf && ib + 12 < nb) {
            _mm_prefetch((const char *) &x[ib + 12], _MM_HINT_NTA);
        }
        const float   dx = GGML_CPU_FP16_TO_FP32(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i *) x[ib].qs);
#if defined(__AVXVNNI__)
        const __m256i ux = _mm256_xor_si256(qx, bias128);
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
            const __m256i qy = _mm256_loadu_si256((const __m256i *) yk[ib].qs);
            const __m256i p  = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, ux, qy), _mm256_dpbusd_avx_epi32(zero256, bias128, qy));
            acc[k] = mc_fmadd_ps_avx2(_mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(yk[ib].d)), _mm256_cvtepi32_ps(p), acc[k]);
        }
#else
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
            const __m256i qy = _mm256_loadu_si256((const __m256i *) yk[ib].qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256i p  = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones_16);
            acc[k] = mc_fmadd_ps_avx2(_mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(yk[ib].d)), _mm256_cvtepi32_ps(p), acc[k]);
        }
#endif
    }

    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(acc[k]);
    }
}

static inline void ggml_vec_dot_mxfp4_q8_0_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    if (K == 8) {
        ggml_vec_dot_mxfp4_q8_0_1xK_avx2(n, s,     vx, vy,     4);
        ggml_vec_dot_mxfp4_q8_0_1xK_avx2(n, s + 4, vx, vy + 4, 4);
        return;
    }
    const int nb = n / QK_MXFP4;
    const block_mxfp4 * GGML_RESTRICT x = (const block_mxfp4 *) vx;
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_fp4), _mm_set1_epi8(16));
    const __m256i lut256 = MM256_SET_M128I(lut128, lut128);
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
    const __m256i bias16 = _mm256_set1_epi8(16);
#if defined(__AVXVNNI__)
    const __m256i zero256 = _mm256_setzero_si256();
#else
    const __m256i ones_16 = _mm256_set1_epi16(1);
#endif
    const bool nt_pf = ggml_cpu_nt_stream_active;

    __m256 acc[4];
    for (int k = 0; k < K; ++k) {
        acc[k] = _mm256_setzero_ps();
    }

    for (int ib = 0; ib < nb; ++ib) {
        if (nt_pf && ib + 16 < nb) {
            _mm_prefetch((const char *) &x[ib + 16], _MM_HINT_NTA);
        }
        const float   dx  = GGML_CPU_E8M0_TO_FP32_HALF(x[ib].e);
        const __m128i q4  = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(q4, 4), q4), m4b256);
        const __m256i u   = _mm256_shuffle_epi8(lut256, nib);
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
            const __m256i qy = _mm256_loadu_si256((const __m256i *) yk[ib].qs);
#if defined(__AVXVNNI__)
            const __m256i p = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, u, qy), _mm256_dpbusd_avx_epi32(zero256, bias16, qy));
#else
            const __m256i p = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_maddubs_epi16(u, qy), _mm256_maddubs_epi16(bias16, qy)), ones_16);
#endif
            acc[k] = mc_fmadd_ps_avx2(_mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(yk[ib].d)), _mm256_cvtepi32_ps(p), acc[k]);
        }
    }

    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(acc[k]);
    }
}

static inline void ggml_vec_dot_iq4_nl_q8_0_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    if (K == 8) {
        ggml_vec_dot_iq4_nl_q8_0_1xK_avx2(n, s,     vx, vy,     4);
        ggml_vec_dot_iq4_nl_q8_0_1xK_avx2(n, s + 4, vx, vy + 4, 4);
        return;
    }
    const int nb = n / QK4_NL;
    const block_iq4_nl * GGML_RESTRICT x = (const block_iq4_nl *) vx;
    const __m256i m4b256 = _mm256_set1_epi8(0x0f);
#if defined(__AVXVNNI__)
    const __m128i lut128  = _mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80));
    const __m256i lut256  = MM256_SET_M128I(lut128, lut128);
    const __m256i zero256 = _mm256_setzero_si256();
    const __m256i bias128 = _mm256_set1_epi8((char) 0x80);
#else
    const __m128i lut128  = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
    const __m256i lut256  = MM256_SET_M128I(lut128, lut128);
    const __m256i ones_16 = _mm256_set1_epi16(1);
#endif
    const bool nt_pf = ggml_cpu_nt_stream_active;

    __m256 acc[4];
    for (int k = 0; k < K; ++k) {
        acc[k] = _mm256_setzero_ps();
    }

    for (int ib = 0; ib < nb; ++ib) {
        if (nt_pf && ib + 16 < nb) {
            _mm_prefetch((const char *) &x[ib + 16], _MM_HINT_NTA);
        }
        const float   dx  = GGML_CPU_FP16_TO_FP32(x[ib].d);
        const __m128i q4  = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(q4, 4), q4), m4b256);
#if defined(__AVXVNNI__)
        const __m256i u = _mm256_shuffle_epi8(lut256, nib);
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
            const __m256i qy = _mm256_loadu_si256((const __m256i *) yk[ib].qs);
            const __m256i p  = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, u, qy), _mm256_dpbusd_avx_epi32(zero256, bias128, qy));
            acc[k] = mc_fmadd_ps_avx2(_mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(yk[ib].d)), _mm256_cvtepi32_ps(p), acc[k]);
        }
#else
        const __m256i qx = _mm256_shuffle_epi8(lut256, nib);
        const __m256i ax = _mm256_abs_epi8(qx);
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
            const __m256i qy = _mm256_loadu_si256((const __m256i *) yk[ib].qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256i p  = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones_16);
            acc[k] = mc_fmadd_ps_avx2(_mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(yk[ib].d)), _mm256_cvtepi32_ps(p), acc[k]);
        }
#endif
    }

    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(acc[k]);
    }
}
#endif

#define DEFINE_VEC_DOT_1XK_WRAPPER(NAME, SINGLE_FN, AVX512_FN) \
void NAME##_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { \
    AVX512_FN(n, s, vx, vy, 8, SINGLE_FN) \
} \
void NAME##_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { \
    AVX512_FN(n, s, vx, vy, 4, SINGLE_FN) \
} \
void NAME##_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { \
    AVX512_FN(n, s, vx, vy, 3, SINGLE_FN) \
} \
void NAME##_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { \
    AVX512_FN(n, s, vx, vy, 2, SINGLE_FN) \
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#define DISPATCH_1XK_Q1_0(n, s, vx, vy, K, FN)  ggml_vec_dot_q1_0_q8_0_1xK_avx512(n, s, vx, vy, K);
#define DISPATCH_1XK_Q2_0(n, s, vx, vy, K, FN)  ggml_vec_dot_q2_0_q8_0_1xK_avx512(n, s, vx, vy, K);
#define DISPATCH_1XK_Q8_0(n, s, vx, vy, K, FN)  ggml_vec_dot_q8_0_q8_0_1xK_avx512(n, s, vx, vy, K);
#define DISPATCH_1XK_MXFP4(n, s, vx, vy, K, FN) ggml_vec_dot_mxfp4_q8_0_1xK_avx512(n, s, vx, vy, K);
#elif defined(__AVX2__)
#define DISPATCH_1XK_Q1_0(n, s, vx, vy, K, FN)  ggml_vec_dot_q1_0_q8_0_1xK_avx2(n, s, vx, vy, K);
#define DISPATCH_1XK_Q2_0(n, s, vx, vy, K, FN)  ggml_vec_dot_q2_0_q8_0_1xK_avx2(n, s, vx, vy, K);
#define DISPATCH_1XK_Q8_0(n, s, vx, vy, K, FN)  ggml_vec_dot_q8_0_q8_0_1xK_avx2(n, s, vx, vy, K);
#define DISPATCH_1XK_MXFP4(n, s, vx, vy, K, FN) ggml_vec_dot_mxfp4_q8_0_1xK_avx2(n, s, vx, vy, K);
#else
#define DISPATCH_1XK_Q1_0(n, s, vx, vy, K, FN)  for (int k = 0; k < (K); ++k) FN(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#define DISPATCH_1XK_Q2_0(n, s, vx, vy, K, FN)  for (int k = 0; k < (K); ++k) FN(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#define DISPATCH_1XK_Q8_0(n, s, vx, vy, K, FN)  for (int k = 0; k < (K); ++k) FN(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#define DISPATCH_1XK_MXFP4(n, s, vx, vy, K, FN) for (int k = 0; k < (K); ++k) FN(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif

#if defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
static inline void ggml_vec_dot_nvfp4_q8_0_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    assert(n % QK_NVFP4 == 0);
    const block_nvfp4 * GGML_RESTRICT x = (const block_nvfp4 *) vx;
    const int nb = n / QK_NVFP4;
#if defined(__AVXVNNI__) && defined(__F16C__)
    const __m128i values128 = _mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_fp4), _mm_set1_epi8(16));
    const __m256i bias16    = _mm256_set1_epi8(16);
    const __m256i zero256   = _mm256_setzero_si256();
#else
    const __m128i values128 = _mm_loadu_si128((const __m128i *) kvalues_fp4);
    const __m256i mone      = _mm256_set1_epi16(1);
#endif
    const __m128i m4b       = _mm_set1_epi8(0x0f);

    __m256 accum[8];
    for (int k = 0; k < K; ++k) accum[k] = _mm256_setzero_ps();

    for (int ib = 0; ib < nb; ++ib) {
        const __m128i q4bits_01 = _mm_loadu_si128((const __m128i *) (x[ib].qs + 0));
        const __m128i q4bits_23 = _mm_loadu_si128((const __m128i *) (x[ib].qs + 16));

        const __m128i q4_01_lo = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_01, m4b));
        const __m128i q4_01_hi = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_01, 4), m4b));
        const __m128i q4_23_lo = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_23, m4b));
        const __m128i q4_23_hi = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_23, 4), m4b));

        const __m256i q4_01 = MM256_SET_M128I(_mm_unpackhi_epi64(q4_01_lo, q4_01_hi), _mm_unpacklo_epi64(q4_01_lo, q4_01_hi));
        const __m256i q4_23 = MM256_SET_M128I(_mm_unpackhi_epi64(q4_23_lo, q4_23_hi), _mm_unpacklo_epi64(q4_23_lo, q4_23_hi));

        const __m256 sx01 = _mm256_set_m128(_mm_set1_ps(GGML_CPU_UE4M3_TO_FP32(x[ib].d[1])), _mm_set1_ps(GGML_CPU_UE4M3_TO_FP32(x[ib].d[0])));
        const __m256 sx23 = _mm256_set_m128(_mm_set1_ps(GGML_CPU_UE4M3_TO_FP32(x[ib].d[3])), _mm_set1_ps(GGML_CPU_UE4M3_TO_FP32(x[ib].d[2])));

        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
            const __m256i q8_01 = _mm256_loadu_si256((const __m256i *) yk[2 * ib + 0].qs);
            const __m256i q8_23 = _mm256_loadu_si256((const __m256i *) yk[2 * ib + 1].qs);

#if defined(__AVXVNNI__) && defined(__F16C__)
            const __m256i p_1 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, q4_01, q8_01), _mm256_dpbusd_avx_epi32(zero256, bias16, q8_01));
            const __m256i p_2 = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero256, q4_23, q8_23), _mm256_dpbusd_avx_epi32(zero256, bias16, q8_23));
            const __m256 scales01 = _mm256_mul_ps(sx01, _mm256_set1_ps(_cvtsh_ss(yk[2 * ib + 0].d)));
            const __m256 scales23 = _mm256_mul_ps(sx23, _mm256_set1_ps(_cvtsh_ss(yk[2 * ib + 1].d)));
#else
            const __m256i p_1 = _mm256_madd_epi16(mul_add_epi8(q4_01, q8_01), mone);
            const __m256i p_2 = _mm256_madd_epi16(mul_add_epi8(q4_23, q8_23), mone);
            const __m256 scales01 = _mm256_mul_ps(sx01, _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(yk[2 * ib + 0].d)));
            const __m256 scales23 = _mm256_mul_ps(sx23, _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(yk[2 * ib + 1].d)));
#endif

            accum[k] = _mm256_fmadd_ps(scales01, _mm256_cvtepi32_ps(p_1), accum[k]);
            accum[k] = _mm256_fmadd_ps(scales23, _mm256_cvtepi32_ps(p_2), accum[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(accum[k]);
    }
}
static inline void ggml_vec_dot_iq4_xs_q8_K_1xK_avx2(
        int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, int K) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const block_iq4_xs * GGML_RESTRICT x = (const block_iq4_xs *) vx;
    const __m128i values128 = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
    const __m128i m4b       = _mm_set1_epi8(0x0f);

    if (K > 4) {
        ggml_vec_dot_iq4_xs_q8_K_1xK_avx2(n, s, vx, vy, 4);
        ggml_vec_dot_iq4_xs_q8_K_1xK_avx2(n, s + 4, vx, vy + 4, K - 4);
        return;
    }

    __m256 accum[4];
    for (int k = 0; k < K; ++k) {
        accum[k] = _mm256_setzero_ps();
    }

    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        uint16_t sh = x[ibl].scales_h;
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const __m128i q4bits_1 = _mm_loadu_si128((const __m128i *) qs); qs += 16;
            const __m128i q4bits_2 = _mm_loadu_si128((const __m128i *) qs); qs += 16;
            const __m256i q4b_1 = MM256_SET_M128I(
                _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
            const __m256i q4b_2 = MM256_SET_M128I(
                _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
            const __m256i aq4_1 = _mm256_abs_epi8(q4b_1);
            const __m256i aq4_2 = _mm256_abs_epi8(q4b_2);
            const int16_t ls1 = ((x[ibl].scales_l[ib / 2] & 0xf) | ((sh << 4) & 0x30)) - 32;
            const int16_t ls2 = ((x[ibl].scales_l[ib / 2] >>  4) | ((sh << 2) & 0x30)) - 32;
            sh >>= 4;
            const __m256i vls1 = _mm256_set1_epi16(ls1);
            const __m256i vls2 = _mm256_set1_epi16(ls2);
            const int q8_off = ib * 32;
            for (int k = 0; k < K; ++k) {
                const int8_t * q8 = ((const block_q8_K *) vy[k])[ibl].qs + q8_off;
                const __m256i sy1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (q8 +  0)), q4b_1);
                const __m256i sy2 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (q8 + 32)), q4b_2);
                sumi[k] = MC_KQ_DPWSSD(sumi[k], _mm256_maddubs_epi16(aq4_1, sy1), vls1);
                sumi[k] = MC_KQ_DPWSSD(sumi[k], _mm256_maddubs_epi16(aq4_2, sy2), vls2);
            }
        }
        const __m256 vdx = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ibl].d));
        for (int k = 0; k < K; ++k) {
            const __m256 dxy = _mm256_mul_ps(vdx, _mm256_set1_ps(((const block_q8_K *) vy[k])[ibl].d));
            accum[k] = _mm256_fmadd_ps(dxy, _mm256_cvtepi32_ps(sumi[k]), accum[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(accum[k]);
    }
}
// modchip: iq4_ks x q8_K for K activation columns (the tails of the prefill panels, decode/verify batches): the values
// of a block are looked up once for all columns. Per column the integer and float operations are those of
// ggml_vec_dot_iq4_ks_q8_K (AVX2 branch) in the same order, so the results are identical. Without these kernels the
// expert path (MUL_MAT_ID) does not take the panel either: it asks for the 1x4 kernel first.
static inline void ggml_vec_dot_iq4_ks_q8_K_1xK_avx2(
        int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, int K) {
    assert(n % QK_K == 0);
    if (K > 4) {
        ggml_vec_dot_iq4_ks_q8_K_1xK_avx2(n, s, vx, vy, 4);
        ggml_vec_dot_iq4_ks_q8_K_1xK_avx2(n, s + 4, vx, vy + 4, K - 4);
        return;
    }
    const int nb = n / QK_K;
    float d;
    memcpy(&d, vx, sizeof(float));
    const block_iq4_ks * GGML_RESTRICT x = (const block_iq4_ks *) ((const char *) vx + sizeof(float));
    __m128i values128[2];
    values128[0] = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
    values128[1] = _mm_add_epi8(values128[0], _mm_set1_epi8(4));
    const __m128i m4b = _mm_set1_epi8(0x0f);

    __m256 accum[4];
    for (int k = 0; k < K; ++k) {
        accum[k] = _mm256_setzero_ps();
    }
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        __m256i sumi1[4], sumi2[4];
        for (int k = 0; k < K; ++k) {
            sumi1[k] = _mm256_setzero_si256();
            sumi2[k] = _mm256_setzero_si256();
        }
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const uint8_t s1 = x[ibl].scales[ib], s2 = x[ibl].scales[ib + 1];
            const __m128i v1 = values128[s1 & 1], v2 = values128[s2 & 1];
            const __m128i q4bits_1 = _mm_loadu_si128((const __m128i *) qs); qs += 16;
            const __m128i q4bits_2 = _mm_loadu_si128((const __m128i *) qs); qs += 16;
            const __m256i q4b_1 = MM256_SET_M128I(_mm_shuffle_epi8(v1, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                                  _mm_shuffle_epi8(v1, _mm_and_si128(q4bits_1, m4b)));
            const __m256i q4b_2 = MM256_SET_M128I(_mm_shuffle_epi8(v2, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                                  _mm_shuffle_epi8(v2, _mm_and_si128(q4bits_2, m4b)));
            const __m256i aq4_1 = _mm256_abs_epi8(q4b_1);
            const __m256i aq4_2 = _mm256_abs_epi8(q4b_2);
            const __m256i vls1 = _mm256_set1_epi16((int16_t) ((s1 & 254) - 127));
            const __m256i vls2 = _mm256_set1_epi16((int16_t) ((s2 & 254) - 127));
            const int q8_off = ib * 32;
            for (int k = 0; k < K; ++k) {
                const int8_t * q8 = ((const block_q8_K *) vy[k])[ibl].qs + q8_off;
                const __m256i sy1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (q8 +  0)), q4b_1);
                const __m256i sy2 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (q8 + 32)), q4b_2);
                sumi1[k] = MC_KQ_DPWSSD(sumi1[k], _mm256_maddubs_epi16(aq4_1, sy1), vls1);
                sumi2[k] = MC_KQ_DPWSSD(sumi2[k], _mm256_maddubs_epi16(aq4_2, sy2), vls2);
            }
        }
        for (int k = 0; k < K; ++k) {
            accum[k] = _mm256_fmadd_ps(_mm256_set1_ps(((const block_q8_K *) vy[k])[ibl].d),
                                       _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1[k], sumi2[k])), accum[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = d * hsum_float_8(accum[k]);
    }
}
// modchip: iq3_s / iq3_xxs x q8_K for K activation columns (decode/verify batches of 2-4 tokens, the tail of the
// prefill panels): the grid lookups and sign masks of a 64 value group are built once and used for every column. Per
// column the integer and float operations are those of ggml_vec_dot_iq3_s_q8_K / ggml_vec_dot_iq3_xxs_q8_K (AVX2
// branch); the two per-group accumulators are one vpdpwssd chain (same int32 lane sums), so the results are
// bit-identical. MODCHIP_IQ3_MULTI=0 turns them off (see ggml_get_vec_dot_multi).
static inline void ggml_vec_dot_iq3_s_q8_K_1xK_avx2(
        int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, int K) {
    assert(n % QK_K == 0);
    if (K > 4) {
        ggml_vec_dot_iq3_s_q8_K_1xK_avx2(n, s, vx, vy, 4);
        ggml_vec_dot_iq3_s_q8_K_1xK_avx2(n, s + 4, vx, vy + 4, K - 4);
        return;
    }
    const int nb = n / QK_K;
    const block_iq3_s * GGML_RESTRICT x = (const block_iq3_s *) vx;

    static const uint8_t k_mask1[32] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
                                        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03};
    static const uint8_t k_mask2[32] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
                                        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};
    const __m256i mask1 = _mm256_loadu_si256((const __m256i *) k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i *) k_mask2);
    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i idx_mask  = _mm256_set1_epi32(256);
    const int gmode = mc_iq3_gmode();

    typedef union {
        __m256i  vec[2];
        uint32_t index[16];
    } index_t;
    index_t idx;

    __m256 accumf[4];
    for (int k = 0; k < K; ++k) {
        accumf[k] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        const uint8_t  * GGML_RESTRICT qs    = x[i].qs;
        const uint8_t  * GGML_RESTRICT qh    = x[i].qh;
        const uint16_t * GGML_RESTRICT signs = (const uint16_t *) x[i].signs;
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const __m256i idx_l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) qs)); qs += 16;
            idx.vec[0] = _mm256_set1_epi32(qh[ib32 + 0]);
            idx.vec[1] = _mm256_set1_epi32(qh[ib32 + 1]);
            idx.vec[0] = _mm256_and_si256(_mm256_sllv_epi32(idx.vec[0], idx_shift), idx_mask);
            idx.vec[1] = _mm256_and_si256(_mm256_sllv_epi32(idx.vec[1], idx_shift), idx_mask);
            idx.vec[0] = _mm256_or_si256(idx.vec[0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(idx_l)));
            idx.vec[1] = _mm256_or_si256(idx.vec[1], _mm256_cvtepi16_epi32(_mm256_extractf128_si256(idx_l, 1)));
            __m256i q2_1, q2_2;
            if (gmode == 2) {
                q2_1 = _mm256_i32gather_epi32((const int *) iq3s_grid, idx.vec[0], 4);
                q2_2 = _mm256_i32gather_epi32((const int *) iq3s_grid, idx.vec[1], 4);
            } else if (gmode) {
                q2_1 = mc_iq3s_grid8(idx.vec[0]);
                q2_2 = mc_iq3s_grid8(idx.vec[1]);
            } else {
                q2_1 = _mm256_set_epi32(
                        iq3s_grid[idx.index[7]], iq3s_grid[idx.index[6]], iq3s_grid[idx.index[5]], iq3s_grid[idx.index[4]],
                        iq3s_grid[idx.index[3]], iq3s_grid[idx.index[2]], iq3s_grid[idx.index[1]], iq3s_grid[idx.index[0]]);
                q2_2 = _mm256_set_epi32(
                        iq3s_grid[idx.index[15]], iq3s_grid[idx.index[14]], iq3s_grid[idx.index[13]], iq3s_grid[idx.index[12]],
                        iq3s_grid[idx.index[11]], iq3s_grid[idx.index[10]], iq3s_grid[idx.index[ 9]], iq3s_grid[idx.index[ 8]]);
            }
            __m256i aux256 = _mm256_set1_epi32(signs[0] | (signs[1] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
            const __m256i s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            aux256 = _mm256_set1_epi32(signs[2] | (signs[3] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
            const __m256i s2_2 = _mm256_cmpeq_epi8(aux256, mask2);
            signs += 4;
            const uint16_t ls1 = x[i].scales[ib32/2] & 0xf;
            const uint16_t ls2 = x[i].scales[ib32/2] >>  4;
            const __m256i vls1 = _mm256_set1_epi16(2*ls1 + 1);
            const __m256i vls2 = _mm256_set1_epi16(2*ls2 + 1);
            const int q8_off = ib32 * 32;
            for (int k = 0; k < K; ++k) {
                const int8_t * q8 = ((const block_q8_K *) vy[k])[i].qs + q8_off;
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) (q8 +  0));
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) (q8 + 32));
                const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
                const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
                sumi[k] = MC_KQ_DPWSSD(sumi[k], _mm256_maddubs_epi16(q2_1, q8s_1), vls1);
                sumi[k] = MC_KQ_DPWSSD(sumi[k], _mm256_maddubs_epi16(q2_2, q8s_2), vls2);
            }
        }
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        for (int k = 0; k < K; ++k) {
            const float d = dx * ((const block_q8_K *) vy[k])[i].d;
            accumf[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[k]), accumf[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(accumf[k]);
    }
}
static inline void ggml_vec_dot_iq3_xxs_q8_K_1xK_avx2(
        int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const void * const * GGML_RESTRICT vy, int K) {
    assert(n % QK_K == 0);
    if (K > 4) {
        ggml_vec_dot_iq3_xxs_q8_K_1xK_avx2(n, s, vx, vy, 4);
        ggml_vec_dot_iq3_xxs_q8_K_1xK_avx2(n, s + 4, vx, vy + 4, K - 4);
        return;
    }
    const int nb = n / QK_K;
    const block_iq3_xxs * GGML_RESTRICT x = (const block_iq3_xxs *) vx;
    const uint64_t * signs64 = (const uint64_t *) keven_signs_q2xs;
    const int gmode = mc_iq3_gmode();
    uint32_t aux32[2];

    __m256 accumf[4];
    for (int k = 0; k < K; ++k) {
        accumf[k] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q3  = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        __m256i sumi[4];
        for (int k = 0; k < K; ++k) {
            sumi[k] = _mm256_setzero_si256();
        }
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            __m256i q2_1, q2_2;
            if (gmode == 2) {
                q2_1 = _mm256_i32gather_epi32((const int *) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) q3)), 4);
                q2_2 = _mm256_i32gather_epi32((const int *) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (q3 + 8))), 4);
            } else {
                q2_1 = _mm256_set_epi32(iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                                        iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
                q2_2 = _mm256_set_epi32(iq3xxs_grid[q3[15]], iq3xxs_grid[q3[14]], iq3xxs_grid[q3[13]], iq3xxs_grid[q3[12]],
                                        iq3xxs_grid[q3[11]], iq3xxs_grid[q3[10]], iq3xxs_grid[q3[9]], iq3xxs_grid[q3[8]]);
            }
            q3 += 16;
            memcpy(aux32, gas, 8); gas += 8;
            const __m256i s2_1 = _mm256_set_epi64x(signs64[(aux32[0] >> 21) & 127], signs64[(aux32[0] >> 14) & 127],
                                                   signs64[(aux32[0] >>  7) & 127], signs64[(aux32[0] >>  0) & 127]);
            const __m256i s2_2 = _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                                   signs64[(aux32[1] >>  7) & 127], signs64[(aux32[1] >>  0) & 127]);
            const uint16_t ls1 = aux32[0] >> 28;
            const uint16_t ls2 = aux32[1] >> 28;
            const __m256i vls1 = _mm256_set1_epi16(2*ls1 + 1);
            const __m256i vls2 = _mm256_set1_epi16(2*ls2 + 1);
            const int q8_off = ib32 * 32;
            for (int k = 0; k < K; ++k) {
                const int8_t * q8 = ((const block_q8_K *) vy[k])[i].qs + q8_off;
                const __m256i q8s_1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (q8 +  0)), s2_1);
                const __m256i q8s_2 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (q8 + 32)), s2_2);
                sumi[k] = MC_KQ_DPWSSD(sumi[k], _mm256_maddubs_epi16(q2_1, q8s_1), vls1);
                sumi[k] = MC_KQ_DPWSSD(sumi[k], _mm256_maddubs_epi16(q2_2, q8s_2), vls2);
            }
        }
        const float dx = GGML_CPU_FP16_TO_FP32(x[i].d);
        for (int k = 0; k < K; ++k) {
            const float d = dx * ((const block_q8_K *) vy[k])[i].d;
            accumf[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[k]), accumf[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = 0.25f * hsum_float_8(accumf[k]);
    }
}
// modchip: q8_0 x q8_0 for K activation columns (decode/verify batches of 2-8 tokens): each weight block is loaded and
// sign-split once and used for every column; per column the operations and their order are those of
// ggml_vec_dot_q8_0_q8_0 (AVX2 branch), so the results are bit-identical. MODCHIP_Q8_0_1XK=0 goes back to K single calls.
#if !(defined(__AVX512VNNI__) && defined(__AVX512BW__))
static int mc_q8_0_1xk_state = -1;
static inline bool mc_q8_0_1xk_enabled(void) {
    int v = mc_q8_0_1xk_state;
    if (v < 0) {
        const char * e = getenv("MODCHIP_Q8_0_1XK");
        v = (e && e[0] != '\0' && atoi(e) == 0) ? 0 : 1;
        mc_q8_0_1xk_state = v;
    }
    return v != 0;
}

static inline void mc_vec_dot_q8_0_q8_0_1xK_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    assert(n % QK8_0 == 0);
    const int nb = n / QK8_0;
    const block_q8_0 * GGML_RESTRICT x = (const block_q8_0 *) vx;
    const bool nt_pf = ggml_cpu_nt_stream_active;

    __m256 acc[8];
    for (int k = 0; k < K; ++k) {
        acc[k] = _mm256_setzero_ps();
    }
    for (int ib = 0; ib < nb; ++ib) {
        if (nt_pf && ib + 4 < nb) {
            _mm_prefetch((const char *) &x[ib + 4], _MM_HINT_NTA);
        }
        const float dx = GGML_CPU_FP16_TO_FP32(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i *) x[ib].qs);
#if !__AVXVNNIINT8__
        const __m256i ax = _mm256_sign_epi8(qx, qx);
#endif
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
            const __m256 d = _mm256_set1_ps(dx * GGML_CPU_FP16_TO_FP32(yk[ib].d));
            const __m256i qy = _mm256_loadu_si256((const __m256i *) yk[ib].qs);
#if __AVXVNNIINT8__
            const __m256 q = mul_sum_i8_pairs_float(qx, qy);
#else
            const __m256 q = mul_sum_us8_pairs_float(ax, _mm256_sign_epi8(qy, qx));
#endif
            acc[k] = _mm256_fmadd_ps(d, q, acc[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        s[k] = hsum_float_8(acc[k]);
    }
}
#undef DISPATCH_1XK_Q8_0
#define DISPATCH_1XK_Q8_0(n, s, vx, vy, K, FN) \
    if (mc_q8_0_1xk_enabled()) { mc_vec_dot_q8_0_q8_0_1xK_avx2(n, s, vx, vy, K); } \
    else { for (int k = 0; k < (K); ++k) FN(n, &s[k], 0, vx, 0, vy[k], 0, 1); }
#endif
#define DISPATCH_1XK_NVFP4(n, s, vx, vy, K, FN) ggml_vec_dot_nvfp4_q8_0_1xK_avx2(n, s, vx, vy, K);
#define DISPATCH_1XK_IQ4_XS(n, s, vx, vy, K, FN) ggml_vec_dot_iq4_xs_q8_K_1xK_avx2(n, s, vx, vy, K);
#define DISPATCH_1XK_IQ4_KS(n, s, vx, vy, K, FN) ggml_vec_dot_iq4_ks_q8_K_1xK_avx2(n, s, vx, vy, K);
#define DISPATCH_1XK_IQ3_S(n, s, vx, vy, K, FN) ggml_vec_dot_iq3_s_q8_K_1xK_avx2(n, s, vx, vy, K);
#define DISPATCH_1XK_IQ3_XXS(n, s, vx, vy, K, FN) ggml_vec_dot_iq3_xxs_q8_K_1xK_avx2(n, s, vx, vy, K);
#else
#define DISPATCH_1XK_NVFP4(n, s, vx, vy, K, FN) for (int k = 0; k < (K); ++k) FN(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#define DISPATCH_1XK_IQ4_XS(n, s, vx, vy, K, FN) for (int k = 0; k < (K); ++k) FN(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#define DISPATCH_1XK_IQ4_KS(n, s, vx, vy, K, FN) for (int k = 0; k < (K); ++k) FN(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#define DISPATCH_1XK_IQ3_S(n, s, vx, vy, K, FN) for (int k = 0; k < (K); ++k) FN(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#define DISPATCH_1XK_IQ3_XXS(n, s, vx, vy, K, FN) for (int k = 0; k < (K); ++k) FN(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif

DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_q1_0_q8_0,  ggml_vec_dot_q1_0_q8_0,  DISPATCH_1XK_Q1_0)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_q2_0_q8_0,  ggml_vec_dot_q2_0_q8_0,  DISPATCH_1XK_Q2_0)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_q8_0_q8_0,  ggml_vec_dot_q8_0_q8_0,  DISPATCH_1XK_Q8_0)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_mxfp4_q8_0, ggml_vec_dot_mxfp4_q8_0, DISPATCH_1XK_MXFP4)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_nvfp4_q8_0, ggml_vec_dot_nvfp4_q8_0, DISPATCH_1XK_NVFP4)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq4_xs_q8_K, ggml_vec_dot_iq4_xs_q8_K, DISPATCH_1XK_IQ4_XS)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq4_ks_q8_K, ggml_vec_dot_iq4_ks_q8_K, DISPATCH_1XK_IQ4_KS)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq3_s_q8_K, ggml_vec_dot_iq3_s_q8_K, DISPATCH_1XK_IQ3_S)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq3_xxs_q8_K, ggml_vec_dot_iq3_xxs_q8_K, DISPATCH_1XK_IQ3_XXS)
// the ik_llama.cpp formats with their own K-column kernel (FN##_1xK, see mc_iq3_ks_q8_K_core)
#if defined(__AVX2__)
#define MC_DISPATCH_1XK_IK(n, s, vx, vy, K, FN) FN##_1xK(n, s, vx, vy, K);
#else
#define MC_DISPATCH_1XK_IK(n, s, vx, vy, K, FN) for (int k = 0; k < (K); ++k) FN(n, &s[k], 0, vx, 0, vy[k], 0, 1);
#endif
#define MC_DISPATCH_1XK_LOOP(n, s, vx, vy, K, FN) for (int k = 0; k < (K); ++k) FN(n, &s[k], 0, vx, 0, vy[k], 0, 1);
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq2_xs_q8_K, ggml_vec_dot_iq2_xs_q8_K, MC_DISPATCH_1XK_LOOP)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq2_s_q8_K, ggml_vec_dot_iq2_s_q8_K, MC_DISPATCH_1XK_LOOP)
#undef MC_DISPATCH_1XK_LOOP
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq3_ks_q8_K, ggml_vec_dot_iq3_ks_q8_K, MC_DISPATCH_1XK_IK)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq3_k_q8_K, ggml_vec_dot_iq3_k_q8_K, MC_DISPATCH_1XK_IK)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq4_k_q8_K, ggml_vec_dot_iq4_k_q8_K, MC_DISPATCH_1XK_IK)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq5_ks_q8_K, ggml_vec_dot_iq5_ks_q8_K, MC_DISPATCH_1XK_IK)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq5_k_q8_K, ggml_vec_dot_iq5_k_q8_K, MC_DISPATCH_1XK_IK)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq6_k_q8_K, ggml_vec_dot_iq6_k_q8_K, MC_DISPATCH_1XK_IK)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq2_ks_q8_K, ggml_vec_dot_iq2_ks_q8_K, MC_DISPATCH_1XK_IK)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq2_k_q8_K, ggml_vec_dot_iq2_k_q8_K, MC_DISPATCH_1XK_IK)
DEFINE_VEC_DOT_1XK_WRAPPER(ggml_vec_dot_iq2_kl_q8_K, ggml_vec_dot_iq2_kl_q8_K, MC_DISPATCH_1XK_IK)
#undef MC_DISPATCH_1XK_IK

#undef DISPATCH_1XK_Q1_0
#undef DISPATCH_1XK_Q2_0
#undef DISPATCH_1XK_Q8_0
#undef DISPATCH_1XK_MXFP4
#undef DISPATCH_1XK_NVFP4
#undef DISPATCH_1XK_IQ4_XS
#undef DISPATCH_1XK_IQ4_KS
#undef DISPATCH_1XK_IQ3_S
#undef DISPATCH_1XK_IQ3_XXS
#undef DEFINE_VEC_DOT_1XK_WRAPPER

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
// Pure AVX-512F scale pair helper (avoids AVX-512DQ vinsertf32x8 for full -mno-avx512dq compatibility)
static inline __m512 mc_pair_scale_512(float a0, float a1) {
    return _mm512_castpd_ps(_mm512_insertf64x4(
            _mm512_castps_pd(_mm512_castps256_ps512(_mm256_set1_ps(a0))),
            _mm256_castps_pd(_mm256_set1_ps(a1)), 1));
}

static inline __m512i mc_unpack_iq4_or_mx4_pair(const uint8_t * qs0, const uint8_t * qs1, __m512i lut512, __m512i m4b512) {
    const __m128i q0 = _mm_loadu_si128((const __m128i *) qs0);
    const __m128i q1 = _mm_loadu_si128((const __m128i *) qs1);
    const __m256i n0 = MM256_SET_M128I(_mm_srli_epi16(q0, 4), q0);
    const __m256i n1 = MM256_SET_M128I(_mm_srli_epi16(q1, 4), q1);
    return _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), m4b512));
}

static inline void ggml_vec_dot_iq4_nl_q8_0_1xK_avx512(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy, const int K) {
    const int nb = n / QK4_NL;
    const block_iq4_nl * GGML_RESTRICT x = (const block_iq4_nl *) vx;
    const __m128i lut128      = _mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80));
    const __m512i lut512      = _mm512_broadcast_i32x4(lut128);
    const __m512i m4b512      = _mm512_set1_epi8(0x0f);
    const __m512i zero512     = _mm512_setzero_si512();
    const __m512i bias128_512 = _mm512_set1_epi8((char) 0x80);
    const bool nt_pf = ggml_cpu_nt_stream_active;
    __m512 acc[8];
    for (int k = 0; k < K; ++k) acc[k] = _mm512_setzero_ps();

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (nt_pf && ib + 16 < nb) _mm_prefetch((const char *) &x[ib + 16], _MM_HINT_NTA);
        const __m512  vdx = mc_pair_scale_512(GGML_CPU_FP16_TO_FP32(x[ib + 0].d), GGML_CPU_FP16_TO_FP32(x[ib + 1].d));
        const __m512i u01 = mc_unpack_iq4_or_mx4_pair(x[ib + 0].qs, x[ib + 1].qs, lut512, m4b512);
        for (int k = 0; k < K; ++k) {
            const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
            const __m512i qy01 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) yk[ib + 0].qs)),
                    _mm256_loadu_si256((const __m256i *) yk[ib + 1].qs), 1);
            const __m512i p01  = _mm512_sub_epi32(_mm512_dpbusd_epi32(zero512, u01, qy01), _mm512_dpbusd_epi32(zero512, bias128_512, qy01));
            const __m512  vdy  = mc_pair_scale_512(GGML_CPU_FP16_TO_FP32(yk[ib + 0].d), GGML_CPU_FP16_TO_FP32(yk[ib + 1].d));
            acc[k] = _mm512_fmadd_ps(_mm512_mul_ps(vdx, vdy), _mm512_cvtepi32_ps(p01), acc[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        float sumf = hsum_float_16(acc[k]);
        if (ib < nb) {
            float tail = 0.0f;
            const block_q8_0 * yk = (const block_q8_0 *) vy[k];
            ggml_vec_dot_iq4_nl_q8_0(QK4_NL, &tail, 0, &x[ib], 0, &yk[ib], 0, 1);
            sumf += tail;
        }
        s[k] = sumf;
    }
}

void ggml_vec_dot_iq4_nl_q8_0_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { ggml_vec_dot_iq4_nl_q8_0_1xK_avx512(n, s, vx, vy, 8); }
void ggml_vec_dot_iq4_nl_q8_0_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { ggml_vec_dot_iq4_nl_q8_0_1xK_avx512(n, s, vx, vy, 4); }
void ggml_vec_dot_iq4_nl_q8_0_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { ggml_vec_dot_iq4_nl_q8_0_1xK_avx512(n, s, vx, vy, 3); }
void ggml_vec_dot_iq4_nl_q8_0_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { ggml_vec_dot_iq4_nl_q8_0_1xK_avx512(n, s, vx, vy, 2); }

// =============================================================================
// Modchip 16-Row On-the-Fly A-Packed + {1to16} Broadcast-B ILP-8 VNNI Panel GEMM
// - Processes 16 output rows per ZMM lane with zero horizontal reductions, zero
//   register spills, zero AVX-512DQ instructions, and 38 KB total stack footprint.
// - K-blocked (KB=12 blocks = 384 elements) & N-blocked (JB=64 columns): both
//   packed A (6.9 KB) and packed B (30.7 KB) fit 100% simultaneously in 48 KB L1d
//   for arbitrary K (no K<=4096 cap) and arbitrary odd M/K/N.
// - Exact int32 accumulation over all 32 elements of each block (|p| < 2^21 << 2^24)
//   before single vcvtdq2ps + vmulps + vfmadd231ps per 512 MACs.
// =============================================================================
#if defined(_MSC_VER)
#define MC_ALIGN64 __declspec(align(64))
#else
#define MC_ALIGN64 __attribute__((aligned(64)))
#endif

typedef struct {
    int32_t qs[8];
    int32_t neg_bias;
    float   dy;
} mc_b16_blk_t;

static inline void mc_pack_b16_panel(
        const void * const * GGML_RESTRICT vy, int j_cnt, int ib0, int k_cnt,
        int32_t bias_scalar, mc_b16_blk_t * GGML_RESTRICT bp) {
    const __m256i ones_u8  = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);
    for (int k = 0; k < j_cnt; ++k) {
        const block_q8_0 * GGML_RESTRICT yk = (const block_q8_0 *) vy[k];
        mc_b16_blk_t * GGML_RESTRICT dst = bp + k * k_cnt;
        for (int b = 0; b < k_cnt; ++b) {
            const block_q8_0 * yb = &yk[ib0 + b];
            const __m256i q = _mm256_loadu_si256((const __m256i *) yb->qs);
            _mm256_storeu_si256((__m256i *) dst[b].qs, q);
            const __m256i s16 = _mm256_maddubs_epi16(ones_u8, q);
            const __m256i s32 = _mm256_madd_epi16(s16, ones_i16);
            __m128i v128 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
            v128 = _mm_add_epi32(v128, _mm_shuffle_epi32(v128, 0x4E));
            v128 = _mm_add_epi32(v128, _mm_shuffle_epi32(v128, 0xB1));
            dst[b].neg_bias = -bias_scalar * _mm_cvtsi128_si32(v128);
            dst[b].dy       = GGML_CPU_FP16_TO_FP32(yb->d);
        }
    }
}

// 4-row x 8-dword transpose into 128-bit slice q of uA[0..7]
static inline void mc_transpose_store_quad(__m512i * GGML_RESTRICT ub, int q, __m256i v0, __m256i v1, __m256i v2, __m256i v3) {
    const __m256i t0 = _mm256_unpacklo_epi32(v0, v1);
    const __m256i t1 = _mm256_unpackhi_epi32(v0, v1);
    const __m256i t2 = _mm256_unpacklo_epi32(v2, v3);
    const __m256i t3 = _mm256_unpackhi_epi32(v2, v3);
    const __m256i p0 = _mm256_unpacklo_epi64(t0, t2);
    const __m256i p1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i p2 = _mm256_unpacklo_epi64(t1, t3);
    const __m256i p3 = _mm256_unpackhi_epi64(t1, t3);
    _mm_store_si128(((__m128i *) &ub[0]) + q, _mm256_castsi256_si128(p0));
    _mm_store_si128(((__m128i *) &ub[4]) + q, _mm256_extracti128_si256(p0, 1));
    _mm_store_si128(((__m128i *) &ub[1]) + q, _mm256_castsi256_si128(p1));
    _mm_store_si128(((__m128i *) &ub[5]) + q, _mm256_extracti128_si256(p1, 1));
    _mm_store_si128(((__m128i *) &ub[2]) + q, _mm256_castsi256_si128(p2));
    _mm_store_si128(((__m128i *) &ub[6]) + q, _mm256_extracti128_si256(p2, 1));
    _mm_store_si128(((__m128i *) &ub[3]) + q, _mm256_castsi256_si128(p3));
    _mm_store_si128(((__m128i *) &ub[7]) + q, _mm256_extracti128_si256(p3, 1));
}

static inline void mc_kernel_16x8_vnni(
        int k_cnt, const __m512i * GGML_RESTRICT uA, const __m512 * GGML_RESTRICT dxA,
        const mc_b16_blk_t * GGML_RESTRICT bp, int bp_stride,
        float * const * GGML_RESTRICT dst_cols, int64_t r0, int n_rows, int first_k) {
    __m512 acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7;
    const __mmask16 rmask = (n_rows == 16) ? (__mmask16) 0xFFFFu : (__mmask16) ((1u << n_rows) - 1u);
    if (first_k) {
        acc0 = acc1 = acc2 = acc3 = acc4 = acc5 = acc6 = acc7 = _mm512_setzero_ps();
    } else if (n_rows == 16) {
        acc0 = _mm512_loadu_ps(dst_cols[0] + r0); acc1 = _mm512_loadu_ps(dst_cols[1] + r0);
        acc2 = _mm512_loadu_ps(dst_cols[2] + r0); acc3 = _mm512_loadu_ps(dst_cols[3] + r0);
        acc4 = _mm512_loadu_ps(dst_cols[4] + r0); acc5 = _mm512_loadu_ps(dst_cols[5] + r0);
        acc6 = _mm512_loadu_ps(dst_cols[6] + r0); acc7 = _mm512_loadu_ps(dst_cols[7] + r0);
    } else {
        acc0 = _mm512_maskz_loadu_ps(rmask, dst_cols[0] + r0); acc1 = _mm512_maskz_loadu_ps(rmask, dst_cols[1] + r0);
        acc2 = _mm512_maskz_loadu_ps(rmask, dst_cols[2] + r0); acc3 = _mm512_maskz_loadu_ps(rmask, dst_cols[3] + r0);
        acc4 = _mm512_maskz_loadu_ps(rmask, dst_cols[4] + r0); acc5 = _mm512_maskz_loadu_ps(rmask, dst_cols[5] + r0);
        acc6 = _mm512_maskz_loadu_ps(rmask, dst_cols[6] + r0); acc7 = _mm512_maskz_loadu_ps(rmask, dst_cols[7] + r0);
    }
    const mc_b16_blk_t * b0 = bp + 0 * bp_stride;
    const mc_b16_blk_t * b1 = bp + 1 * bp_stride;
    const mc_b16_blk_t * b2 = bp + 2 * bp_stride;
    const mc_b16_blk_t * b3 = bp + 3 * bp_stride;
    const mc_b16_blk_t * b4 = bp + 4 * bp_stride;
    const mc_b16_blk_t * b5 = bp + 5 * bp_stride;
    const mc_b16_blk_t * b6 = bp + 6 * bp_stride;
    const mc_b16_blk_t * b7 = bp + 7 * bp_stride;

    for (int b = 0; b < k_cnt; ++b) {
        const __m512i * ub = uA + b * 8;
        const __m512  vdx  = dxA[b];
        __m512i p0 = _mm512_set1_epi32(b0[b].neg_bias);
        __m512i p1 = _mm512_set1_epi32(b1[b].neg_bias);
        __m512i p2 = _mm512_set1_epi32(b2[b].neg_bias);
        __m512i p3 = _mm512_set1_epi32(b3[b].neg_bias);
        __m512i p4 = _mm512_set1_epi32(b4[b].neg_bias);
        __m512i p5 = _mm512_set1_epi32(b5[b].neg_bias);
        __m512i p6 = _mm512_set1_epi32(b6[b].neg_bias);
        __m512i p7 = _mm512_set1_epi32(b7[b].neg_bias);
        for (int g = 0; g < 8; ++g) {
            const __m512i ug = ub[g];
            p0 = _mm512_dpbusd_epi32(p0, ug, _mm512_set1_epi32(b0[b].qs[g]));
            p1 = _mm512_dpbusd_epi32(p1, ug, _mm512_set1_epi32(b1[b].qs[g]));
            p2 = _mm512_dpbusd_epi32(p2, ug, _mm512_set1_epi32(b2[b].qs[g]));
            p3 = _mm512_dpbusd_epi32(p3, ug, _mm512_set1_epi32(b3[b].qs[g]));
            p4 = _mm512_dpbusd_epi32(p4, ug, _mm512_set1_epi32(b4[b].qs[g]));
            p5 = _mm512_dpbusd_epi32(p5, ug, _mm512_set1_epi32(b5[b].qs[g]));
            p6 = _mm512_dpbusd_epi32(p6, ug, _mm512_set1_epi32(b6[b].qs[g]));
            p7 = _mm512_dpbusd_epi32(p7, ug, _mm512_set1_epi32(b7[b].qs[g]));
        }
        acc0 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b0[b].dy)), _mm512_cvtepi32_ps(p0), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b1[b].dy)), _mm512_cvtepi32_ps(p1), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b2[b].dy)), _mm512_cvtepi32_ps(p2), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b3[b].dy)), _mm512_cvtepi32_ps(p3), acc3);
        acc4 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b4[b].dy)), _mm512_cvtepi32_ps(p4), acc4);
        acc5 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b5[b].dy)), _mm512_cvtepi32_ps(p5), acc5);
        acc6 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b6[b].dy)), _mm512_cvtepi32_ps(p6), acc6);
        acc7 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b7[b].dy)), _mm512_cvtepi32_ps(p7), acc7);
    }
    if (n_rows == 16) {
        _mm512_storeu_ps(dst_cols[0] + r0, acc0); _mm512_storeu_ps(dst_cols[1] + r0, acc1);
        _mm512_storeu_ps(dst_cols[2] + r0, acc2); _mm512_storeu_ps(dst_cols[3] + r0, acc3);
        _mm512_storeu_ps(dst_cols[4] + r0, acc4); _mm512_storeu_ps(dst_cols[5] + r0, acc5);
        _mm512_storeu_ps(dst_cols[6] + r0, acc6); _mm512_storeu_ps(dst_cols[7] + r0, acc7);
    } else {
        _mm512_mask_storeu_ps(dst_cols[0] + r0, rmask, acc0); _mm512_mask_storeu_ps(dst_cols[1] + r0, rmask, acc1);
        _mm512_mask_storeu_ps(dst_cols[2] + r0, rmask, acc2); _mm512_mask_storeu_ps(dst_cols[3] + r0, rmask, acc3);
        _mm512_mask_storeu_ps(dst_cols[4] + r0, rmask, acc4); _mm512_mask_storeu_ps(dst_cols[5] + r0, rmask, acc5);
        _mm512_mask_storeu_ps(dst_cols[6] + r0, rmask, acc6); _mm512_mask_storeu_ps(dst_cols[7] + r0, rmask, acc7);
    }
}

static inline void mc_kernel_16x4_vnni(
        int k_cnt, const __m512i * GGML_RESTRICT uA, const __m512 * GGML_RESTRICT dxA,
        const mc_b16_blk_t * GGML_RESTRICT bp, int bp_stride,
        float * const * GGML_RESTRICT dst_cols, int64_t r0, int n_rows, int first_k) {
    __m512 acc0, acc1, acc2, acc3;
    const __mmask16 rmask = (n_rows == 16) ? (__mmask16) 0xFFFFu : (__mmask16) ((1u << n_rows) - 1u);
    if (first_k) {
        acc0 = acc1 = acc2 = acc3 = _mm512_setzero_ps();
    } else if (n_rows == 16) {
        acc0 = _mm512_loadu_ps(dst_cols[0] + r0); acc1 = _mm512_loadu_ps(dst_cols[1] + r0);
        acc2 = _mm512_loadu_ps(dst_cols[2] + r0); acc3 = _mm512_loadu_ps(dst_cols[3] + r0);
    } else {
        acc0 = _mm512_maskz_loadu_ps(rmask, dst_cols[0] + r0); acc1 = _mm512_maskz_loadu_ps(rmask, dst_cols[1] + r0);
        acc2 = _mm512_maskz_loadu_ps(rmask, dst_cols[2] + r0); acc3 = _mm512_maskz_loadu_ps(rmask, dst_cols[3] + r0);
    }
    const mc_b16_blk_t * b0 = bp + 0 * bp_stride;
    const mc_b16_blk_t * b1 = bp + 1 * bp_stride;
    const mc_b16_blk_t * b2 = bp + 2 * bp_stride;
    const mc_b16_blk_t * b3 = bp + 3 * bp_stride;
    for (int b = 0; b < k_cnt; ++b) {
        const __m512i * ub = uA + b * 8;
        const __m512  vdx  = dxA[b];
        __m512i p0 = _mm512_set1_epi32(b0[b].neg_bias);
        __m512i p1 = _mm512_set1_epi32(b1[b].neg_bias);
        __m512i p2 = _mm512_set1_epi32(b2[b].neg_bias);
        __m512i p3 = _mm512_set1_epi32(b3[b].neg_bias);
        for (int g = 0; g < 8; ++g) {
            const __m512i ug = ub[g];
            p0 = _mm512_dpbusd_epi32(p0, ug, _mm512_set1_epi32(b0[b].qs[g]));
            p1 = _mm512_dpbusd_epi32(p1, ug, _mm512_set1_epi32(b1[b].qs[g]));
            p2 = _mm512_dpbusd_epi32(p2, ug, _mm512_set1_epi32(b2[b].qs[g]));
            p3 = _mm512_dpbusd_epi32(p3, ug, _mm512_set1_epi32(b3[b].qs[g]));
        }
        acc0 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b0[b].dy)), _mm512_cvtepi32_ps(p0), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b1[b].dy)), _mm512_cvtepi32_ps(p1), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b2[b].dy)), _mm512_cvtepi32_ps(p2), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b3[b].dy)), _mm512_cvtepi32_ps(p3), acc3);
    }
    if (n_rows == 16) {
        _mm512_storeu_ps(dst_cols[0] + r0, acc0); _mm512_storeu_ps(dst_cols[1] + r0, acc1);
        _mm512_storeu_ps(dst_cols[2] + r0, acc2); _mm512_storeu_ps(dst_cols[3] + r0, acc3);
    } else {
        _mm512_mask_storeu_ps(dst_cols[0] + r0, rmask, acc0); _mm512_mask_storeu_ps(dst_cols[1] + r0, rmask, acc1);
        _mm512_mask_storeu_ps(dst_cols[2] + r0, rmask, acc2); _mm512_mask_storeu_ps(dst_cols[3] + r0, rmask, acc3);
    }
}

static inline void mc_kernel_16x2_vnni(
        int k_cnt, const __m512i * GGML_RESTRICT uA, const __m512 * GGML_RESTRICT dxA,
        const mc_b16_blk_t * GGML_RESTRICT bp, int bp_stride,
        float * const * GGML_RESTRICT dst_cols, int64_t r0, int n_rows, int first_k) {
    __m512 acc0, acc1;
    const __mmask16 rmask = (n_rows == 16) ? (__mmask16) 0xFFFFu : (__mmask16) ((1u << n_rows) - 1u);
    if (first_k) {
        acc0 = acc1 = _mm512_setzero_ps();
    } else if (n_rows == 16) {
        acc0 = _mm512_loadu_ps(dst_cols[0] + r0); acc1 = _mm512_loadu_ps(dst_cols[1] + r0);
    } else {
        acc0 = _mm512_maskz_loadu_ps(rmask, dst_cols[0] + r0); acc1 = _mm512_maskz_loadu_ps(rmask, dst_cols[1] + r0);
    }
    const mc_b16_blk_t * b0 = bp + 0 * bp_stride;
    const mc_b16_blk_t * b1 = bp + 1 * bp_stride;
    for (int b = 0; b < k_cnt; ++b) {
        const __m512i * ub = uA + b * 8;
        const __m512  vdx  = dxA[b];
        __m512i p0 = _mm512_set1_epi32(b0[b].neg_bias);
        __m512i p1 = _mm512_set1_epi32(b1[b].neg_bias);
        for (int g = 0; g < 8; ++g) {
            const __m512i ug = ub[g];
            p0 = _mm512_dpbusd_epi32(p0, ug, _mm512_set1_epi32(b0[b].qs[g]));
            p1 = _mm512_dpbusd_epi32(p1, ug, _mm512_set1_epi32(b1[b].qs[g]));
        }
        acc0 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b0[b].dy)), _mm512_cvtepi32_ps(p0), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_mul_ps(vdx, _mm512_set1_ps(b1[b].dy)), _mm512_cvtepi32_ps(p1), acc1);
    }
    if (n_rows == 16) {
        _mm512_storeu_ps(dst_cols[0] + r0, acc0); _mm512_storeu_ps(dst_cols[1] + r0, acc1);
    } else {
        _mm512_mask_storeu_ps(dst_cols[0] + r0, rmask, acc0); _mm512_mask_storeu_ps(dst_cols[1] + r0, rmask, acc1);
    }
}

static inline void mc_kernel_16x1_vnni(
        int k_cnt, const __m512i * GGML_RESTRICT uA, const __m512 * GGML_RESTRICT dxA,
        const mc_b16_blk_t * GGML_RESTRICT bp,
        float * GGML_RESTRICT dst_col, int64_t r0, int n_rows, int first_k) {
    const __mmask16 rmask = (n_rows == 16) ? (__mmask16) 0xFFFFu : (__mmask16) ((1u << n_rows) - 1u);
    __m512 acc0 = first_k ? _mm512_setzero_ps()
                          : (n_rows == 16 ? _mm512_loadu_ps(dst_col + r0) : _mm512_maskz_loadu_ps(rmask, dst_col + r0));
    for (int b = 0; b < k_cnt; ++b) {
        const __m512i * ub = uA + b * 8;
        __m512i p0 = _mm512_set1_epi32(bp[b].neg_bias);
        __m512i p1 = _mm512_setzero_si512();
        p0 = _mm512_dpbusd_epi32(p0, ub[0], _mm512_set1_epi32(bp[b].qs[0]));
        p1 = _mm512_dpbusd_epi32(p1, ub[1], _mm512_set1_epi32(bp[b].qs[1]));
        p0 = _mm512_dpbusd_epi32(p0, ub[2], _mm512_set1_epi32(bp[b].qs[2]));
        p1 = _mm512_dpbusd_epi32(p1, ub[3], _mm512_set1_epi32(bp[b].qs[3]));
        p0 = _mm512_dpbusd_epi32(p0, ub[4], _mm512_set1_epi32(bp[b].qs[4]));
        p1 = _mm512_dpbusd_epi32(p1, ub[5], _mm512_set1_epi32(bp[b].qs[5]));
        p0 = _mm512_dpbusd_epi32(p0, ub[6], _mm512_set1_epi32(bp[b].qs[6]));
        p1 = _mm512_dpbusd_epi32(p1, ub[7], _mm512_set1_epi32(bp[b].qs[7]));
        acc0 = _mm512_fmadd_ps(_mm512_mul_ps(dxA[b], _mm512_set1_ps(bp[b].dy)), _mm512_cvtepi32_ps(_mm512_add_epi32(p0, p1)), acc0);
    }
    if (n_rows == 16) {
        _mm512_storeu_ps(dst_col + r0, acc0);
    } else {
        _mm512_mask_storeu_ps(dst_col + r0, rmask, acc0);
    }
}

static inline void mc_run_packed_strip(
        int k_cnt, const __m512i * GGML_RESTRICT uA, const __m512 * GGML_RESTRICT dxA,
        const mc_b16_blk_t * GGML_RESTRICT bp,
        float * const * GGML_RESTRICT dst_cols, int j_cnt, int64_t r0, int n_rows, int first_k) {
    int j = 0;
    for (; j + 7 < j_cnt; j += 8) {
        mc_kernel_16x8_vnni(k_cnt, uA, dxA, bp + j * k_cnt, k_cnt, dst_cols + j, r0, n_rows, first_k);
    }
    for (; j + 3 < j_cnt; j += 4) {
        mc_kernel_16x4_vnni(k_cnt, uA, dxA, bp + j * k_cnt, k_cnt, dst_cols + j, r0, n_rows, first_k);
    }
    for (; j + 1 < j_cnt; j += 2) {
        mc_kernel_16x2_vnni(k_cnt, uA, dxA, bp + j * k_cnt, k_cnt, dst_cols + j, r0, n_rows, first_k);
    }
    if (j < j_cnt) {
        mc_kernel_16x1_vnni(k_cnt, uA, dxA, bp + j * k_cnt, dst_cols[j], r0, n_rows, first_k);
    }
}

#define MC_DEFINE_PACK_A16_LUT(NAME, BLK_T, LUT_EXPR, SCALE_EXPR) \
static inline void mc_pack_a16_##NAME( \
        const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows, \
        int ib0, int k_cnt, __m512i * GGML_RESTRICT uA, __m512 * GGML_RESTRICT dxA) { \
    const __m128i lut128 = (LUT_EXPR); \
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128); \
    const __m256i m4b256 = _mm256_set1_epi8(0x0f); \
    const BLK_T * row0 = (const BLK_T *) (src0_base + r0 * nb01); \
    const BLK_T * rows[16]; \
    for (int r = 0; r < 16; ++r) rows[r] = (r < n_rows) ? (const BLK_T *) (src0_base + (r0 + r) * nb01) : row0; \
    for (int b = 0; b < k_cnt; ++b) { \
        const int ib = ib0 + b; \
        MC_ALIGN64 float sc[16]; \
        __m512i * ub = uA + b * 8; \
        for (int q = 0; q < 4; ++q) { \
            const int r = q * 4; \
            sc[r + 0] = (r + 0 < n_rows) ? (SCALE_EXPR(rows[r + 0][ib])) : 0.0f; \
            sc[r + 1] = (r + 1 < n_rows) ? (SCALE_EXPR(rows[r + 1][ib])) : 0.0f; \
            sc[r + 2] = (r + 2 < n_rows) ? (SCALE_EXPR(rows[r + 2][ib])) : 0.0f; \
            sc[r + 3] = (r + 3 < n_rows) ? (SCALE_EXPR(rows[r + 3][ib])) : 0.0f; \
            const __m128i q0 = _mm_loadu_si128((const __m128i *) rows[r + 0][ib].qs); \
            const __m128i q1 = _mm_loadu_si128((const __m128i *) rows[r + 1][ib].qs); \
            const __m128i q2 = _mm_loadu_si128((const __m128i *) rows[r + 2][ib].qs); \
            const __m128i q3 = _mm_loadu_si128((const __m128i *) rows[r + 3][ib].qs); \
            const __m256i v0 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(q0, 4), q0), m4b256)); \
            const __m256i v1 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(q1, 4), q1), m4b256)); \
            const __m256i v2 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(q2, 4), q2), m4b256)); \
            const __m256i v3 = _mm256_shuffle_epi8(lut256, _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(q3, 4), q3), m4b256)); \
            mc_transpose_store_quad(ub, q, v0, v1, v2, v3); \
        } \
        dxA[b] = _mm512_load_ps(sc); \
    } \
}

#define MC_SC_FP16(B) GGML_CPU_FP16_TO_FP32((B).d)
#define MC_SC_E8M0(B) GGML_CPU_E8M0_TO_FP32_HALF((B).e)

MC_DEFINE_PACK_A16_LUT(iq4_nl, block_iq4_nl,
    _mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80)), MC_SC_FP16)
MC_DEFINE_PACK_A16_LUT(mxfp4,  block_mxfp4,
    _mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_fp4), _mm_set1_epi8(16)), MC_SC_E8M0)

static inline void mc_pack_a16_q8_0(
        const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib0, int k_cnt, __m512i * GGML_RESTRICT uA, __m512 * GGML_RESTRICT dxA) {
    const __m256i bias128_256 = _mm256_set1_epi8((char) 0x80);
    const block_q8_0 * row0 = (const block_q8_0 *) (src0_base + r0 * nb01);
    const block_q8_0 * rows[16];
    for (int r = 0; r < 16; ++r) rows[r] = (r < n_rows) ? (const block_q8_0 *) (src0_base + (r0 + r) * nb01) : row0;
    for (int b = 0; b < k_cnt; ++b) {
        const int ib = ib0 + b;
        MC_ALIGN64 float sc[16];
        __m512i * ub = uA + b * 8;
        for (int q = 0; q < 4; ++q) {
            const int r = q * 4;
            sc[r + 0] = (r + 0 < n_rows) ? GGML_CPU_FP16_TO_FP32(rows[r + 0][ib].d) : 0.0f;
            sc[r + 1] = (r + 1 < n_rows) ? GGML_CPU_FP16_TO_FP32(rows[r + 1][ib].d) : 0.0f;
            sc[r + 2] = (r + 2 < n_rows) ? GGML_CPU_FP16_TO_FP32(rows[r + 2][ib].d) : 0.0f;
            sc[r + 3] = (r + 3 < n_rows) ? GGML_CPU_FP16_TO_FP32(rows[r + 3][ib].d) : 0.0f;
            const __m256i v0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) rows[r + 0][ib].qs), bias128_256);
            const __m256i v1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) rows[r + 1][ib].qs), bias128_256);
            const __m256i v2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) rows[r + 2][ib].qs), bias128_256);
            const __m256i v3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) rows[r + 3][ib].qs), bias128_256);
            mc_transpose_store_quad(ub, q, v0, v1, v2, v3);
        }
        dxA[b] = _mm512_load_ps(sc);
    }
}

#define MC_DEFINE_GEMM_PANEL(NAME, QK_VAL, BIAS_SCALAR, PACK_A_FN) \
void ggml_gemm_panel_##NAME##_q8_0( \
        int n, int64_t ir0_start, int64_t ir0_end, \
        const char * GGML_RESTRICT src0_base, size_t nb01, \
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) { \
    if (ir0_start >= ir0_end || n_cols <= 0 || n <= 0) return; \
    const int nb = n / (QK_VAL); \
    enum { KB = 12, JB = 64 }; \
    MC_ALIGN64 __m512i      uA[KB * 8]; \
    MC_ALIGN64 __m512       dxA[KB]; \
    MC_ALIGN64 mc_b16_blk_t bp[JB * KB]; \
    for (int ib0 = 0; ib0 < nb; ib0 += KB) { \
        const int k_cnt   = (ib0 + KB <= nb) ? KB : (nb - ib0); \
        const int first_k = (ib0 == 0); \
        for (int j0 = 0; j0 < n_cols; j0 += JB) { \
            const int j_cnt = (j0 + JB <= n_cols) ? JB : (n_cols - j0); \
            mc_pack_b16_panel(vy + j0, j_cnt, ib0, k_cnt, (BIAS_SCALAR), bp); \
            for (int64_t r0 = ir0_start; r0 < ir0_end; r0 += 16) { \
                const int n_rows = (r0 + 16 <= ir0_end) ? 16 : (int) (ir0_end - r0); \
                PACK_A_FN(src0_base, nb01, r0, n_rows, ib0, k_cnt, uA, dxA); \
                mc_run_packed_strip(k_cnt, uA, dxA, bp, dst_cols + j0, j_cnt, r0, n_rows, first_k); \
            } \
        } \
    } \
}

MC_DEFINE_GEMM_PANEL(iq4_nl, QK4_NL,   128, mc_pack_a16_iq4_nl)
MC_DEFINE_GEMM_PANEL(mxfp4,  QK_MXFP4,  16, mc_pack_a16_mxfp4)
MC_DEFINE_GEMM_PANEL(q8_0,   QK8_0,    128, mc_pack_a16_q8_0)

#undef MC_DEFINE_GEMM_PANEL
#undef MC_DEFINE_PACK_A16_LUT
#undef MC_SC_FP16
#undef MC_SC_E8M0
#undef MC_ALIGN64

#elif defined(__AVXVNNI__) && defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
void ggml_vec_dot_iq4_nl_q8_0_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { ggml_vec_dot_iq4_nl_q8_0_1xK_avx2(n, s, vx, vy, 8); }
void ggml_vec_dot_iq4_nl_q8_0_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { ggml_vec_dot_iq4_nl_q8_0_1xK_avx2(n, s, vx, vy, 4); }
void ggml_vec_dot_iq4_nl_q8_0_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { ggml_vec_dot_iq4_nl_q8_0_1xK_avx2(n, s, vx, vy, 3); }
void ggml_vec_dot_iq4_nl_q8_0_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { ggml_vec_dot_iq4_nl_q8_0_1xK_avx2(n, s, vx, vy, 2); }

#if defined(_MSC_VER)
#define MC_ALIGN32 __declspec(align(32))
#else
#define MC_ALIGN32 __attribute__((aligned(32)))
#endif

static inline int32_t mc_hsum_epi32_128_avx2(__m128i v) {
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
    return _mm_cvtsi128_si32(v);
}

static inline void mc_transpose_store_quad_avx2(
        __m256i * uA, int row_half, __m256i v0, __m256i v1, __m256i v2, __m256i v3) {
    const __m256i t0 = _mm256_unpacklo_epi32(v0, v1);
    const __m256i t1 = _mm256_unpackhi_epi32(v0, v1);
    const __m256i t2 = _mm256_unpacklo_epi32(v2, v3);
    const __m256i t3 = _mm256_unpackhi_epi32(v2, v3);
    const __m256i g04 = _mm256_unpacklo_epi64(t0, t2);
    const __m256i g15 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i g26 = _mm256_unpacklo_epi64(t1, t3);
    const __m256i g37 = _mm256_unpackhi_epi64(t1, t3);
    __m128i * p0 = (__m128i *) &uA[0] + row_half;
    __m128i * p1 = (__m128i *) &uA[1] + row_half;
    __m128i * p2 = (__m128i *) &uA[2] + row_half;
    __m128i * p3 = (__m128i *) &uA[3] + row_half;
    __m128i * p4 = (__m128i *) &uA[4] + row_half;
    __m128i * p5 = (__m128i *) &uA[5] + row_half;
    __m128i * p6 = (__m128i *) &uA[6] + row_half;
    __m128i * p7 = (__m128i *) &uA[7] + row_half;
    _mm_storeu_si128(p0, _mm256_castsi256_si128(g04));
    _mm_storeu_si128(p1, _mm256_castsi256_si128(g15));
    _mm_storeu_si128(p2, _mm256_castsi256_si128(g26));
    _mm_storeu_si128(p3, _mm256_castsi256_si128(g37));
    _mm_storeu_si128(p4, _mm256_extracti128_si256(g04, 1));
    _mm_storeu_si128(p5, _mm256_extracti128_si256(g15, 1));
    _mm_storeu_si128(p6, _mm256_extracti128_si256(g26, 1));
    _mm_storeu_si128(p7, _mm256_extracti128_si256(g37, 1));
}

typedef struct {
    int8_t  qs[32];
    float   d;
    int32_t neg16_sum;
} mc_b8_blk_t;

static inline void mc_pack_b8_panel_q8_0(
        const void * const * GGML_RESTRICT vy, int n_cols, int ib0, int k_cnt,
        mc_b8_blk_t * GGML_RESTRICT bp) {
    const __m256i ones256 = _mm256_set1_epi8(1);
    const __m256i zero256 = _mm256_setzero_si256();
    for (int j = 0; j < n_cols; ++j) {
        const block_q8_0 * col = (const block_q8_0 *) vy[j];
        for (int b = 0; b < k_cnt; ++b) {
            const block_q8_0 * blk = &col[ib0 + b];
            mc_b8_blk_t * dst = &bp[j * k_cnt + b];
            const __m256i q = _mm256_loadu_si256((const __m256i *) blk->qs);
            _mm256_storeu_si256((__m256i *) dst->qs, q);
            dst->d = _cvtsh_ss(blk->d);
            const __m256i s256 = _mm256_dpbusd_avx_epi32(zero256, ones256, q);
            const int32_t sum_y = mc_hsum_epi32_128_avx2(_mm256_castsi256_si128(s256))
                                + mc_hsum_epi32_128_avx2(_mm256_extracti128_si256(s256, 1));
            dst->neg16_sum = -16 * sum_y;
        }
    }
}

static inline int32_t mc_load_i32_u(const void * p) {
    int32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void mc_run_packed_strip_32(
        int k_cnt, const __m256i * GGML_RESTRICT uA, const __m256 * GGML_RESTRICT dxA,
        const mc_b8_blk_t * GGML_RESTRICT bp,
        float * const * GGML_RESTRICT dst_cols, int n_cols,
        int64_t r0, int n_rows, int first_k, int bias_scalar) {
    int j = 0;
    for (; j + 5 < n_cols; j += 6) {
        const mc_b8_blk_t * b0 = &bp[(j + 0) * k_cnt];
        const mc_b8_blk_t * b1 = &bp[(j + 1) * k_cnt];
        const mc_b8_blk_t * b2 = &bp[(j + 2) * k_cnt];
        const mc_b8_blk_t * b3 = &bp[(j + 3) * k_cnt];
        const mc_b8_blk_t * b4 = &bp[(j + 4) * k_cnt];
        const mc_b8_blk_t * b5 = &bp[(j + 5) * k_cnt];
        __m256 f0 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 0] + r0);
        __m256 f1 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 1] + r0);
        __m256 f2 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 2] + r0);
        __m256 f3 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 3] + r0);
        __m256 f4 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 4] + r0);
        __m256 f5 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 5] + r0);
        for (int b = 0; b < k_cnt; ++b) {
            const __m256i * ub = uA + b * 8;
            __m256i i0 = _mm256_set1_epi32(bias_scalar == 16 ? b0[b].neg16_sum : (b0[b].neg16_sum * 8));
            __m256i i1 = _mm256_set1_epi32(bias_scalar == 16 ? b1[b].neg16_sum : (b1[b].neg16_sum * 8));
            __m256i i2 = _mm256_set1_epi32(bias_scalar == 16 ? b2[b].neg16_sum : (b2[b].neg16_sum * 8));
            __m256i i3 = _mm256_set1_epi32(bias_scalar == 16 ? b3[b].neg16_sum : (b3[b].neg16_sum * 8));
            __m256i i4 = _mm256_set1_epi32(bias_scalar == 16 ? b4[b].neg16_sum : (b4[b].neg16_sum * 8));
            __m256i i5 = _mm256_set1_epi32(bias_scalar == 16 ? b5[b].neg16_sum : (b5[b].neg16_sum * 8));
            const int8_t * p0 = b0[b].qs;
            const int8_t * p1 = b1[b].qs;
            const int8_t * p2 = b2[b].qs;
            const int8_t * p3 = b3[b].qs;
            const int8_t * p4 = b4[b].qs;
            const int8_t * p5 = b5[b].qs;
            for (int g = 0; g < 8; ++g) {
                const __m256i ua = ub[g];
                i0 = _mm256_dpbusd_avx_epi32(i0, ua, _mm256_set1_epi32(mc_load_i32_u(p0 + g * 4)));
                i1 = _mm256_dpbusd_avx_epi32(i1, ua, _mm256_set1_epi32(mc_load_i32_u(p1 + g * 4)));
                i2 = _mm256_dpbusd_avx_epi32(i2, ua, _mm256_set1_epi32(mc_load_i32_u(p2 + g * 4)));
                i3 = _mm256_dpbusd_avx_epi32(i3, ua, _mm256_set1_epi32(mc_load_i32_u(p3 + g * 4)));
                i4 = _mm256_dpbusd_avx_epi32(i4, ua, _mm256_set1_epi32(mc_load_i32_u(p4 + g * 4)));
                i5 = _mm256_dpbusd_avx_epi32(i5, ua, _mm256_set1_epi32(mc_load_i32_u(p5 + g * 4)));
            }
            const __m256 da = dxA[b];
            f0 = _mm256_fmadd_ps(_mm256_mul_ps(da, _mm256_set1_ps(b0[b].d)), _mm256_cvtepi32_ps(i0), f0);
            f1 = _mm256_fmadd_ps(_mm256_mul_ps(da, _mm256_set1_ps(b1[b].d)), _mm256_cvtepi32_ps(i1), f1);
            f2 = _mm256_fmadd_ps(_mm256_mul_ps(da, _mm256_set1_ps(b2[b].d)), _mm256_cvtepi32_ps(i2), f2);
            f3 = _mm256_fmadd_ps(_mm256_mul_ps(da, _mm256_set1_ps(b3[b].d)), _mm256_cvtepi32_ps(i3), f3);
            f4 = _mm256_fmadd_ps(_mm256_mul_ps(da, _mm256_set1_ps(b4[b].d)), _mm256_cvtepi32_ps(i4), f4);
            f5 = _mm256_fmadd_ps(_mm256_mul_ps(da, _mm256_set1_ps(b5[b].d)), _mm256_cvtepi32_ps(i5), f5);
        }
        if (n_rows == 8) {
            _mm256_storeu_ps(dst_cols[j + 0] + r0, f0);
            _mm256_storeu_ps(dst_cols[j + 1] + r0, f1);
            _mm256_storeu_ps(dst_cols[j + 2] + r0, f2);
            _mm256_storeu_ps(dst_cols[j + 3] + r0, f3);
            _mm256_storeu_ps(dst_cols[j + 4] + r0, f4);
            _mm256_storeu_ps(dst_cols[j + 5] + r0, f5);
        } else {
            MC_ALIGN32 float t0[8], t1[8], t2[8], t3[8], t4[8], t5[8];
            _mm256_store_ps(t0, f0); _mm256_store_ps(t1, f1); _mm256_store_ps(t2, f2);
            _mm256_store_ps(t3, f3); _mm256_store_ps(t4, f4); _mm256_store_ps(t5, f5);
            for (int r = 0; r < n_rows; ++r) {
                dst_cols[j + 0][r0 + r] = t0[r]; dst_cols[j + 1][r0 + r] = t1[r];
                dst_cols[j + 2][r0 + r] = t2[r]; dst_cols[j + 3][r0 + r] = t3[r];
                dst_cols[j + 4][r0 + r] = t4[r]; dst_cols[j + 5][r0 + r] = t5[r];
            }
        }
    }
    for (; j + 3 < n_cols; j += 4) {
        const mc_b8_blk_t * b0 = &bp[(j + 0) * k_cnt];
        const mc_b8_blk_t * b1 = &bp[(j + 1) * k_cnt];
        const mc_b8_blk_t * b2 = &bp[(j + 2) * k_cnt];
        const mc_b8_blk_t * b3 = &bp[(j + 3) * k_cnt];
        __m256 f0 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 0] + r0);
        __m256 f1 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 1] + r0);
        __m256 f2 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 2] + r0);
        __m256 f3 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 3] + r0);
        for (int b = 0; b < k_cnt; ++b) {
            const __m256i * ub = uA + b * 8;
            __m256i i0 = _mm256_set1_epi32(bias_scalar == 16 ? b0[b].neg16_sum : (b0[b].neg16_sum * 8));
            __m256i i1 = _mm256_set1_epi32(bias_scalar == 16 ? b1[b].neg16_sum : (b1[b].neg16_sum * 8));
            __m256i i2 = _mm256_set1_epi32(bias_scalar == 16 ? b2[b].neg16_sum : (b2[b].neg16_sum * 8));
            __m256i i3 = _mm256_set1_epi32(bias_scalar == 16 ? b3[b].neg16_sum : (b3[b].neg16_sum * 8));
            const int8_t * p0 = b0[b].qs;
            const int8_t * p1 = b1[b].qs;
            const int8_t * p2 = b2[b].qs;
            const int8_t * p3 = b3[b].qs;
            for (int g = 0; g < 8; ++g) {
                const __m256i ua = ub[g];
                i0 = _mm256_dpbusd_avx_epi32(i0, ua, _mm256_set1_epi32(mc_load_i32_u(p0 + g * 4)));
                i1 = _mm256_dpbusd_avx_epi32(i1, ua, _mm256_set1_epi32(mc_load_i32_u(p1 + g * 4)));
                i2 = _mm256_dpbusd_avx_epi32(i2, ua, _mm256_set1_epi32(mc_load_i32_u(p2 + g * 4)));
                i3 = _mm256_dpbusd_avx_epi32(i3, ua, _mm256_set1_epi32(mc_load_i32_u(p3 + g * 4)));
            }
            const __m256 da = dxA[b];
            f0 = _mm256_fmadd_ps(_mm256_mul_ps(da, _mm256_set1_ps(b0[b].d)), _mm256_cvtepi32_ps(i0), f0);
            f1 = _mm256_fmadd_ps(_mm256_mul_ps(da, _mm256_set1_ps(b1[b].d)), _mm256_cvtepi32_ps(i1), f1);
            f2 = _mm256_fmadd_ps(_mm256_mul_ps(da, _mm256_set1_ps(b2[b].d)), _mm256_cvtepi32_ps(i2), f2);
            f3 = _mm256_fmadd_ps(_mm256_mul_ps(da, _mm256_set1_ps(b3[b].d)), _mm256_cvtepi32_ps(i3), f3);
        }
        if (n_rows == 8) {
            _mm256_storeu_ps(dst_cols[j + 0] + r0, f0);
            _mm256_storeu_ps(dst_cols[j + 1] + r0, f1);
            _mm256_storeu_ps(dst_cols[j + 2] + r0, f2);
            _mm256_storeu_ps(dst_cols[j + 3] + r0, f3);
        } else {
            MC_ALIGN32 float t0[8], t1[8], t2[8], t3[8];
            _mm256_store_ps(t0, f0); _mm256_store_ps(t1, f1);
            _mm256_store_ps(t2, f2); _mm256_store_ps(t3, f3);
            for (int r = 0; r < n_rows; ++r) {
                dst_cols[j + 0][r0 + r] = t0[r]; dst_cols[j + 1][r0 + r] = t1[r];
                dst_cols[j + 2][r0 + r] = t2[r]; dst_cols[j + 3][r0 + r] = t3[r];
            }
        }
    }
    for (; j < n_cols; ++j) {
        const mc_b8_blk_t * b0 = &bp[j * k_cnt];
        __m256 f0 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j] + r0);
        for (int b = 0; b < k_cnt; ++b) {
            const __m256i * ub = uA + b * 8;
            __m256i i0 = _mm256_set1_epi32(bias_scalar == 16 ? b0[b].neg16_sum : (b0[b].neg16_sum * 8));
            const int8_t * p0 = b0[b].qs;
            for (int g = 0; g < 8; ++g) {
                i0 = _mm256_dpbusd_avx_epi32(i0, ub[g], _mm256_set1_epi32(mc_load_i32_u(p0 + g * 4)));
            }
            f0 = _mm256_fmadd_ps(_mm256_mul_ps(dxA[b], _mm256_set1_ps(b0[b].d)), _mm256_cvtepi32_ps(i0), f0);
        }
        if (n_rows == 8) {
            _mm256_storeu_ps(dst_cols[j] + r0, f0);
        } else {
            MC_ALIGN32 float t0[8];
            _mm256_store_ps(t0, f0);
            for (int r = 0; r < n_rows; ++r) dst_cols[j][r0 + r] = t0[r];
        }
    }
}

static inline void mc_pack_a8_q8_0(
        const char * GGML_RESTRICT src0_base, size_t nb01,
        int64_t r0, int n_rows, int ib0, int k_cnt,
        __m256i * GGML_RESTRICT uA, __m256 * GGML_RESTRICT dxA) {
    const block_q8_0 * rows[8];
    for (int r = 0; r < n_rows; ++r) rows[r] = (const block_q8_0 *) (src0_base + (r0 + r) * nb01);
    for (int r = n_rows; r < 8; ++r) rows[r] = rows[0];
    const __m256i bias128 = _mm256_set1_epi8((char) 0x80);
    for (int b = 0; b < k_cnt; ++b) {
        const int ib = ib0 + b;
        const __m128i ph = _mm_set_epi16(
            (int16_t) rows[7][ib].d, (int16_t) rows[6][ib].d, (int16_t) rows[5][ib].d, (int16_t) rows[4][ib].d,
            (int16_t) rows[3][ib].d, (int16_t) rows[2][ib].d, (int16_t) rows[1][ib].d, (int16_t) rows[0][ib].d);
        dxA[b] = _mm256_cvtph_ps(ph);
        for (int q = 0; q < 2; ++q) {
            const int r = q * 4;
            const __m256i v0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) rows[r + 0][ib].qs), bias128);
            const __m256i v1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) rows[r + 1][ib].qs), bias128);
            const __m256i v2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) rows[r + 2][ib].qs), bias128);
            const __m256i v3 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *) rows[r + 3][ib].qs), bias128);
            mc_transpose_store_quad_avx2(uA + b * 8, q, v0, v1, v2, v3);
        }
    }
}

static inline void mc_pack_a8_iq4_nl(
        const char * GGML_RESTRICT src0_base, size_t nb01,
        int64_t r0, int n_rows, int ib0, int k_cnt,
        __m256i * GGML_RESTRICT uA, __m256 * GGML_RESTRICT dxA) {
    const block_iq4_nl * rows[8];
    for (int r = 0; r < n_rows; ++r) rows[r] = (const block_iq4_nl *) (src0_base + (r0 + r) * nb01);
    for (int r = n_rows; r < 8; ++r) rows[r] = rows[0];
    const __m128i lut128 = _mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80));
    const __m256i lut256 = _mm256_set_m128i(lut128, lut128);
    const __m128i m4b128 = _mm_set1_epi8(0x0f);
    for (int b = 0; b < k_cnt; ++b) {
        const int ib = ib0 + b;
        const __m128i ph = _mm_set_epi16(
            (int16_t) rows[7][ib].d, (int16_t) rows[6][ib].d, (int16_t) rows[5][ib].d, (int16_t) rows[4][ib].d,
            (int16_t) rows[3][ib].d, (int16_t) rows[2][ib].d, (int16_t) rows[1][ib].d, (int16_t) rows[0][ib].d);
        dxA[b] = _mm256_cvtph_ps(ph);
        for (int q = 0; q < 2; ++q) {
            const int r = q * 4;
            const __m128i q0 = _mm_loadu_si128((const __m128i *) rows[r + 0][ib].qs);
            const __m128i q1 = _mm_loadu_si128((const __m128i *) rows[r + 1][ib].qs);
            const __m128i q2 = _mm_loadu_si128((const __m128i *) rows[r + 2][ib].qs);
            const __m128i q3 = _mm_loadu_si128((const __m128i *) rows[r + 3][ib].qs);
            const __m256i v0 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q0, 4), m4b128), _mm_and_si128(q0, m4b128)));
            const __m256i v1 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q1, 4), m4b128), _mm_and_si128(q1, m4b128)));
            const __m256i v2 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q2, 4), m4b128), _mm_and_si128(q2, m4b128)));
            const __m256i v3 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q3, 4), m4b128), _mm_and_si128(q3, m4b128)));
            mc_transpose_store_quad_avx2(uA + b * 8, q, v0, v1, v2, v3);
        }
    }
}

static inline void mc_pack_a8_mxfp4(
        const char * GGML_RESTRICT src0_base, size_t nb01,
        int64_t r0, int n_rows, int ib0, int k_cnt,
        __m256i * GGML_RESTRICT uA, __m256 * GGML_RESTRICT dxA) {
    const block_mxfp4 * rows[8];
    for (int r = 0; r < n_rows; ++r) rows[r] = (const block_mxfp4 *) (src0_base + (r0 + r) * nb01);
    for (int r = n_rows; r < 8; ++r) rows[r] = rows[0];
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_fp4), _mm_set1_epi8(16));
    const __m256i lut256 = _mm256_set_m128i(lut128, lut128);
    const __m128i m4b128 = _mm_set1_epi8(0x0f);
    for (int b = 0; b < k_cnt; ++b) {
        const int ib = ib0 + b;
        MC_ALIGN32 float sc[8];
        for (int r = 0; r < 8; ++r) sc[r] = GGML_CPU_E8M0_TO_FP32_HALF(rows[r][ib].e);
        dxA[b] = _mm256_load_ps(sc);
        for (int q = 0; q < 2; ++q) {
            const int r = q * 4;
            const __m128i q0 = _mm_loadu_si128((const __m128i *) rows[r + 0][ib].qs);
            const __m128i q1 = _mm_loadu_si128((const __m128i *) rows[r + 1][ib].qs);
            const __m128i q2 = _mm_loadu_si128((const __m128i *) rows[r + 2][ib].qs);
            const __m128i q3 = _mm_loadu_si128((const __m128i *) rows[r + 3][ib].qs);
            const __m256i v0 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q0, 4), m4b128), _mm_and_si128(q0, m4b128)));
            const __m256i v1 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q1, 4), m4b128), _mm_and_si128(q1, m4b128)));
            const __m256i v2 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q2, 4), m4b128), _mm_and_si128(q2, m4b128)));
            const __m256i v3 = _mm256_shuffle_epi8(lut256, MM256_SET_M128I(_mm_and_si128(_mm_srli_epi16(q3, 4), m4b128), _mm_and_si128(q3, m4b128)));
            mc_transpose_store_quad_avx2(uA + b * 8, q, v0, v1, v2, v3);
        }
    }
}

// q2_0 (64 values, one d, 2 bit codes c: value c - 1) as two 32 wide blocks (block ib0 + b = half (ib0 + b) & 1 of
// q2_0 block (ib0 + b) >> 1). Byte g of a half holds codes 4g..4g+3, which is dword g of the packed layout: the bytes
// of the 8 rows go to the 8 lanes, then x | x << 6 | x << 12 | x << 18 puts code k in byte k. Codes + 15 (bias 16).
static inline void mc_pack_a8_q2_0(
        const char * GGML_RESTRICT src0_base, size_t nb01,
        int64_t r0, int n_rows, int ib0, int k_cnt,
        __m256i * GGML_RESTRICT uA, __m256 * GGML_RESTRICT dxA) {
    const block_q2_0 * rows[8];
    for (int r = 0; r < n_rows; ++r) rows[r] = (const block_q2_0 *) (src0_base + (r0 + r) * nb01);
    for (int r = n_rows; r < 8; ++r) rows[r] = rows[0];
    const __m256i m2  = _mm256_set1_epi32(0x03030303);
    const __m256i b15 = _mm256_set1_epi32(0x0f0f0f0f);
    // per 128-bit lane: byte g of qword 0 -> dword 0 (or 2), of qword 1 -> dword 1 (or 3)
    const __m256i S0 = _mm256_setr_epi8(0, -128, -128, -128, 8, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
                                        0, -128, -128, -128, 8, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128);
    const __m256i S1 = _mm256_setr_epi8(-128, -128, -128, -128, -128, -128, -128, -128, 0, -128, -128, -128, 8, -128, -128, -128,
                                        -128, -128, -128, -128, -128, -128, -128, -128, 0, -128, -128, -128, 8, -128, -128, -128);
    for (int b = 0; b < k_cnt; ++b) {
        const int ib = (ib0 + b) >> 1;
        const int h  = (ib0 + b) & 1;
        const __m128i ph = _mm_set_epi16(
            (int16_t) rows[7][ib].d, (int16_t) rows[6][ib].d, (int16_t) rows[5][ib].d, (int16_t) rows[4][ib].d,
            (int16_t) rows[3][ib].d, (int16_t) rows[2][ib].d, (int16_t) rows[1][ib].d, (int16_t) rows[0][ib].d);
        dxA[b] = _mm256_cvtph_ps(ph);
        int64_t w[8];
        for (int r = 0; r < 8; ++r) memcpy(&w[r], rows[r][ib].qs + 8 * h, 8);
        // lanes: rows (0, 1 | 4, 5) and (2, 3 | 6, 7)
        const __m256i R0 = _mm256_set_epi64x(w[5], w[4], w[1], w[0]);
        const __m256i R1 = _mm256_set_epi64x(w[7], w[6], w[3], w[2]);
        for (int g = 0; g < 8; ++g) {
            const __m256i sg = _mm256_set1_epi8((char) g);
            const __m256i x  = _mm256_or_si256(_mm256_shuffle_epi8(R0, _mm256_add_epi8(S0, sg)),
                                               _mm256_shuffle_epi8(R1, _mm256_add_epi8(S1, sg)));
            __m256i t = _mm256_or_si256(x, _mm256_slli_epi32(x, 6));
            t = _mm256_or_si256(t, _mm256_slli_epi32(x, 12));
            t = _mm256_or_si256(t, _mm256_slli_epi32(x, 18));
            uA[b * 8 + g] = _mm256_add_epi8(_mm256_and_si256(t, m2), b15);
        }
    }
}

// modchip: 16-row panels (MODCHIP_PANEL16=0 keeps the 8-row kernels; default on unless the CPU reports AVX-512, =2
// forces them): two 8-row weight packs share every activation broadcast, the micro-kernels do 16 rows x 3 columns, one
// broadcast per two vpdpbusd instead of one per vpdpbusd. Used by the q8_0-style panels below and the K-quant panels.
static int mc_panel16_state = -1;
static inline int mc_panel16_enabled(void) {
    int v = mc_panel16_state;
    if (v < 0) {
        const char * e = getenv("MODCHIP_PANEL16");
        const int ev = (e && e[0] != '\0') ? atoi(e) : 1;
        v = (ev == 2 || (ev == 1 && !ggml_cpu_has_avx512())) ? 1 : 0;
        mc_panel16_state = v;
    }
    return v;
}

// modchip: 16-row tail (MODCHIP_PANEL_TAIL16=0 keeps two 8-row strips; default on unless the CPU reports AVX-512, =2
// forces it) for the 1-2 columns the 3-column micro-kernel below leaves over. The 8-row strip on each pack ran one or
// two dpbusd chains and waited on their latency (a leftover column cost ~1.5x a column of the 3-column kernel); here
// both packs go in one pass and every (pack, column) block sum is split over groups 0-3 and 4-7, added in int32
// before the float update: 4 or 8 chains, same block sums, same float ops per element, so bit-identical results.
static int mc_panel_tail16_state = -1;
static inline int mc_panel_tail16_enabled(void) {
    int v = mc_panel_tail16_state;
    if (v < 0) {
        const char * e = getenv("MODCHIP_PANEL_TAIL16");
        const int ev = (e && e[0] != '\0') ? atoi(e) : 1;
        v = (ev == 2 || (ev == 1 && !ggml_cpu_has_avx512())) ? 1 : 0;
        mc_panel_tail16_state = v;
    }
    return v;
}

// out of line: inlined into the panels, the 8-chain tail spilled and ran ~10% slower on the P-cores
#define MC_DEFINE_STRIP16_TAIL(NT) \
static __attribute__((noinline)) void mc_run_packed_strip16_tail##NT( \
        int k_cnt, const __m256i * GGML_RESTRICT uA0, const __m256 * GGML_RESTRICT dxA0, \
        const __m256i * GGML_RESTRICT uA1, const __m256 * GGML_RESTRICT dxA1, \
        const mc_b8_blk_t * GGML_RESTRICT bp, float * const * GGML_RESTRICT dst_cols, \
        int64_t r0, int n_rows1, int first_k, int bias_scalar) { \
    __m256 f0[NT], f1[NT]; \
    for (int c = 0; c < NT; ++c) { \
        const float * d = dst_cols[c]; \
        f0[c] = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(d + r0); \
        if (first_k) { \
            f1[c] = _mm256_setzero_ps(); \
        } else if (n_rows1 == 8) { \
            f1[c] = _mm256_loadu_ps(d + r0 + 8); \
        } else { \
            float t[8] = { 0 }; \
            for (int r = 0; r < n_rows1; ++r) t[r] = d[r0 + 8 + r]; \
            f1[c] = _mm256_loadu_ps(t); \
        } \
    } \
    for (int b = 0; b < k_cnt; ++b) { \
        const __m256i * ua0 = uA0 + b * 8; \
        const __m256i * ua1 = uA1 + b * 8; \
        __m256i x[NT], y[NT], xh[NT], yh[NT]; \
        for (int c = 0; c < NT; ++c) { \
            const int32_t ns = bp[c * k_cnt + b].neg16_sum; \
            x[c] = y[c] = _mm256_set1_epi32(bias_scalar == 16 ? ns : ns * 8); \
            xh[c] = yh[c] = _mm256_setzero_si256(); \
        } \
        for (int g = 0; g < 4; ++g) { \
            for (int c = 0; c < NT; ++c) { \
                const int8_t * q = bp[c * k_cnt + b].qs; \
                const __m256i bl = _mm256_set1_epi32(mc_load_i32_u(q + g * 4)); \
                const __m256i bh = _mm256_set1_epi32(mc_load_i32_u(q + g * 4 + 16)); \
                x[c]  = _mm256_dpbusd_avx_epi32(x[c],  ua0[g],     bl); \
                y[c]  = _mm256_dpbusd_avx_epi32(y[c],  ua1[g],     bl); \
                xh[c] = _mm256_dpbusd_avx_epi32(xh[c], ua0[g + 4], bh); \
                yh[c] = _mm256_dpbusd_avx_epi32(yh[c], ua1[g + 4], bh); \
            } \
        } \
        for (int c = 0; c < NT; ++c) { \
            const __m256 db = _mm256_set1_ps(bp[c * k_cnt + b].d); \
            const __m256 s0 = _mm256_cvtepi32_ps(_mm256_add_epi32(x[c], xh[c])); \
            const __m256 s1 = _mm256_cvtepi32_ps(_mm256_add_epi32(y[c], yh[c])); \
            f0[c] = _mm256_fmadd_ps(_mm256_mul_ps(dxA0[b], db), s0, f0[c]); \
            f1[c] = _mm256_fmadd_ps(_mm256_mul_ps(dxA1[b], db), s1, f1[c]); \
        } \
    } \
    for (int c = 0; c < NT; ++c) { \
        float * d = dst_cols[c]; \
        _mm256_storeu_ps(d + r0, f0[c]); \
        if (n_rows1 == 8) { \
            _mm256_storeu_ps(d + r0 + 8, f1[c]); \
        } else { \
            float t[8]; \
            _mm256_storeu_ps(t, f1[c]); \
            for (int r = 0; r < n_rows1; ++r) d[r0 + 8 + r] = t[r]; \
        } \
    } \
}

MC_DEFINE_STRIP16_TAIL(1)
MC_DEFINE_STRIP16_TAIL(2)
#undef MC_DEFINE_STRIP16_TAIL

#define MC8_DP(i, u, b) (i) = _mm256_dpbusd_avx_epi32((i), (u), (b))

// forced inline: GCC may keep it out of line, and a Win64 call saves xmm6-15 on every 16-row block
static inline __attribute__((always_inline)) void mc_run_packed_strip16_32(
        int k_cnt, const __m256i * GGML_RESTRICT uA0, const __m256 * GGML_RESTRICT dxA0,
        const __m256i * GGML_RESTRICT uA1, const __m256 * GGML_RESTRICT dxA1,
        const mc_b8_blk_t * GGML_RESTRICT bp, float * const * GGML_RESTRICT dst_cols, int n_cols,
        int64_t r0, int n_rows1, int first_k, int bias_scalar) {
    int j = 0;
    for (; j + 2 < n_cols; j += 3) {
        const mc_b8_blk_t * b0 = &bp[(j + 0) * k_cnt];
        const mc_b8_blk_t * b1 = &bp[(j + 1) * k_cnt];
        const mc_b8_blk_t * b2 = &bp[(j + 2) * k_cnt];
        float * d0 = dst_cols[j + 0];
        float * d1 = dst_cols[j + 1];
        float * d2 = dst_cols[j + 2];
        __m256 f00 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(d0 + r0);
        __m256 f01 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(d1 + r0);
        __m256 f02 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(d2 + r0);
        __m256 f10, f11, f12;
        if (first_k) {
            f10 = f11 = f12 = _mm256_setzero_ps();
        } else if (n_rows1 == 8) {
            f10 = _mm256_loadu_ps(d0 + r0 + 8); f11 = _mm256_loadu_ps(d1 + r0 + 8); f12 = _mm256_loadu_ps(d2 + r0 + 8);
        } else {
            MC_ALIGN32 float t0[8] = { 0 }, t1[8] = { 0 }, t2[8] = { 0 };
            for (int r = 0; r < n_rows1; ++r) { t0[r] = d0[r0 + 8 + r]; t1[r] = d1[r0 + 8 + r]; t2[r] = d2[r0 + 8 + r]; }
            f10 = _mm256_load_ps(t0); f11 = _mm256_load_ps(t1); f12 = _mm256_load_ps(t2);
        }
        for (int b = 0; b < k_cnt; ++b) {
            const __m256i * ua0 = uA0 + b * 8;
            const __m256i * ua1 = uA1 + b * 8;
            __m256i x0 = _mm256_set1_epi32(bias_scalar == 16 ? b0[b].neg16_sum : (b0[b].neg16_sum * 8));
            __m256i x1 = _mm256_set1_epi32(bias_scalar == 16 ? b1[b].neg16_sum : (b1[b].neg16_sum * 8));
            __m256i x2 = _mm256_set1_epi32(bias_scalar == 16 ? b2[b].neg16_sum : (b2[b].neg16_sum * 8));
            __m256i y0 = x0, y1 = x1, y2 = x2;
            const int8_t * p0 = b0[b].qs;
            const int8_t * p1 = b1[b].qs;
            const int8_t * p2 = b2[b].qs;
            for (int g = 0; g < 8; ++g) {
                const __m256i ua = ua0[g];
                const __m256i ub = ua1[g];
                __m256i bc;
                bc = _mm256_set1_epi32(mc_load_i32_u(p0 + g * 4)); MC8_DP(x0, ua, bc); MC8_DP(y0, ub, bc);
                bc = _mm256_set1_epi32(mc_load_i32_u(p1 + g * 4)); MC8_DP(x1, ua, bc); MC8_DP(y1, ub, bc);
                bc = _mm256_set1_epi32(mc_load_i32_u(p2 + g * 4)); MC8_DP(x2, ua, bc); MC8_DP(y2, ub, bc);
            }
            const __m256 da0 = dxA0[b];
            const __m256 da1 = dxA1[b];
            f00 = _mm256_fmadd_ps(_mm256_mul_ps(da0, _mm256_set1_ps(b0[b].d)), _mm256_cvtepi32_ps(x0), f00);
            f01 = _mm256_fmadd_ps(_mm256_mul_ps(da0, _mm256_set1_ps(b1[b].d)), _mm256_cvtepi32_ps(x1), f01);
            f02 = _mm256_fmadd_ps(_mm256_mul_ps(da0, _mm256_set1_ps(b2[b].d)), _mm256_cvtepi32_ps(x2), f02);
            f10 = _mm256_fmadd_ps(_mm256_mul_ps(da1, _mm256_set1_ps(b0[b].d)), _mm256_cvtepi32_ps(y0), f10);
            f11 = _mm256_fmadd_ps(_mm256_mul_ps(da1, _mm256_set1_ps(b1[b].d)), _mm256_cvtepi32_ps(y1), f11);
            f12 = _mm256_fmadd_ps(_mm256_mul_ps(da1, _mm256_set1_ps(b2[b].d)), _mm256_cvtepi32_ps(y2), f12);
        }
        _mm256_storeu_ps(d0 + r0, f00);
        _mm256_storeu_ps(d1 + r0, f01);
        _mm256_storeu_ps(d2 + r0, f02);
        if (n_rows1 == 8) {
            _mm256_storeu_ps(d0 + r0 + 8, f10); _mm256_storeu_ps(d1 + r0 + 8, f11); _mm256_storeu_ps(d2 + r0 + 8, f12);
        } else {
            MC_ALIGN32 float t0[8], t1[8], t2[8];
            _mm256_store_ps(t0, f10); _mm256_store_ps(t1, f11); _mm256_store_ps(t2, f12);
            for (int r = 0; r < n_rows1; ++r) { d0[r0 + 8 + r] = t0[r]; d1[r0 + 8 + r] = t1[r]; d2[r0 + 8 + r] = t2[r]; }
        }
    }
    if (j < n_cols && mc_panel_tail16_enabled()) {
        // 1-2 remaining columns: both packs in one pass
        if (n_cols - j == 1) {
            mc_run_packed_strip16_tail1(k_cnt, uA0, dxA0, uA1, dxA1, bp + j * k_cnt, dst_cols + j,
                                        r0, n_rows1, first_k, bias_scalar);
        } else {
            mc_run_packed_strip16_tail2(k_cnt, uA0, dxA0, uA1, dxA1, bp + j * k_cnt, dst_cols + j,
                                        r0, n_rows1, first_k, bias_scalar);
        }
    } else if (j < n_cols) {
        // 1-2 remaining columns: the 8-row strip on each pack
        mc_run_packed_strip_32(k_cnt, uA0, dxA0, bp + j * k_cnt, dst_cols + j, n_cols - j, r0, 8, first_k, bias_scalar);
        mc_run_packed_strip_32(k_cnt, uA1, dxA1, bp + j * k_cnt, dst_cols + j, n_cols - j, r0 + 8, n_rows1, first_k, bias_scalar);
    }
}
#undef MC8_DP

#define MC_DEFINE_GEMM_PANEL_AVX2(NAME, QK_VAL, BIAS_SCALAR, PACK_A_FN) \
void ggml_gemm_panel_##NAME##_q8_0( \
        int n, int64_t ir0_start, int64_t ir0_end, \
        const char * GGML_RESTRICT src0_base, size_t nb01, \
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) { \
    if (ir0_start >= ir0_end || n_cols <= 0 || n <= 0) return; \
    const int nb = n / (QK_VAL); \
    const int p16 = mc_panel16_enabled(); \
    enum { KB = 8, JB = 48 }; \
    MC_ALIGN32 __m256i      uA[KB * 8]; \
    MC_ALIGN32 __m256       dxA[KB]; \
    MC_ALIGN32 __m256i      uA1[KB * 8]; \
    MC_ALIGN32 __m256       dxA1[KB]; \
    MC_ALIGN32 mc_b8_blk_t  bp[JB * KB]; \
    for (int ib0 = 0; ib0 < nb; ib0 += KB) { \
        const int k_cnt   = (ib0 + KB <= nb) ? KB : (nb - ib0); \
        const int first_k = (ib0 == 0); \
        for (int j0 = 0; j0 < n_cols; j0 += JB) { \
            const int j_cnt = (j0 + JB <= n_cols) ? JB : (n_cols - j0); \
            mc_pack_b8_panel_q8_0(vy + j0, j_cnt, ib0, k_cnt, bp); \
            int64_t r0 = ir0_start; \
            if (p16) { \
                for (; ir0_end - r0 > 8; r0 += 16) { \
                    const int n1 = (r0 + 16 <= ir0_end) ? 8 : (int) (ir0_end - r0 - 8); \
                    PACK_A_FN(src0_base, nb01, r0, 8, ib0, k_cnt, uA, dxA); \
                    PACK_A_FN(src0_base, nb01, r0 + 8, n1, ib0, k_cnt, uA1, dxA1); \
                    mc_run_packed_strip16_32(k_cnt, uA, dxA, uA1, dxA1, bp, dst_cols + j0, j_cnt, r0, n1, first_k, (BIAS_SCALAR)); \
                } \
            } \
            for (; r0 < ir0_end; r0 += 8) { \
                const int n_rows = (r0 + 8 <= ir0_end) ? 8 : (int) (ir0_end - r0); \
                PACK_A_FN(src0_base, nb01, r0, n_rows, ib0, k_cnt, uA, dxA); \
                mc_run_packed_strip_32(k_cnt, uA, dxA, bp, dst_cols + j0, j_cnt, r0, n_rows, first_k, (BIAS_SCALAR)); \
            } \
        } \
    } \
}

MC_DEFINE_GEMM_PANEL_AVX2(q8_0,   QK8_0,    128, mc_pack_a8_q8_0)
MC_DEFINE_GEMM_PANEL_AVX2(iq4_nl, QK4_NL,   128, mc_pack_a8_iq4_nl)
MC_DEFINE_GEMM_PANEL_AVX2(mxfp4,  QK_MXFP4,  16, mc_pack_a8_mxfp4)
MC_DEFINE_GEMM_PANEL_AVX2(q2_0,   QK8_0,     16, mc_pack_a8_q2_0)
#undef MC_DEFINE_GEMM_PANEL_AVX2

#if !defined(__AVX512F__)
// modchip: q8_0-style panels on activations packed once per MUL_MAT (MODCHIP_PANEL_BPRE=0 keeps the pack per call; see
// ggml_compute_forward_mul_mat). The panel above packs the q8_0 activation blocks of its 48-column blocks
// (mc_pack_b8_panel_q8_0: copy, d as float, -16 * block sum) for every K block of every row chunk, so each block was
// packed once per row chunk (21 times for 2048 rows in chunks of 96), and a 64-column call packed the weights twice
// (48 + 16 columns). Here the thread that quantizes an activation column packs it once into gbp (per K block of 8
// q8_0 blocks: n_cols_total x k_cnt entries, column-major) and the panel takes the entries of its columns, all of them
// (at most 64) in one block. Same entries, same kernels, same per element operations (the column grouping does not
// change them), so the results are bit-identical.
size_t ggml_panel_q8_0_prepack_size(int64_t n, int64_t n_cols) {
    return (size_t) n_cols * (size_t) (n / QK8_0) * sizeof(mc_b8_blk_t);
}

void ggml_panel_q8_0_prepack_col(const void * GGML_RESTRICT vy_col, int n, int64_t col, int64_t n_cols_total,
        void * GGML_RESTRICT gbp) {
    const int nb = n / QK8_0;
    mc_b8_blk_t * g = (mc_b8_blk_t *) gbp;
    const void * v[1] = { vy_col };
    for (int ib0 = 0; ib0 < nb; ib0 += 8) {
        const int k_cnt = (ib0 + 8 <= nb) ? 8 : (nb - ib0);
        mc_pack_b8_panel_q8_0(v, 1, ib0, k_cnt, g + (size_t) ib0 * n_cols_total + (size_t) col * k_cnt);
    }
}

#define MC_DEFINE_GEMM_PANEL_PRE_AVX2(NAME, QK_VAL, BIAS_SCALAR, PACK_A_FN) \
void ggml_gemm_panel_pre_##NAME##_q8_0( \
        int n, int64_t ir0_start, int64_t ir0_end, \
        const char * GGML_RESTRICT src0_base, size_t nb01, \
        const void * GGML_RESTRICT gbp, int64_t n_cols_total, int64_t col0, \
        float * const * GGML_RESTRICT dst_cols, int n_cols) { \
    if (ir0_start >= ir0_end || n_cols <= 0 || n <= 0) return; \
    const int nb = n / (QK_VAL); \
    const int p16 = mc_panel16_enabled(); \
    enum { KB = 8 }; \
    MC_ALIGN32 __m256i      uA[KB * 8]; \
    MC_ALIGN32 __m256       dxA[KB]; \
    MC_ALIGN32 __m256i      uA1[KB * 8]; \
    MC_ALIGN32 __m256       dxA1[KB]; \
    for (int ib0 = 0; ib0 < nb; ib0 += KB) { \
        const int k_cnt   = (ib0 + KB <= nb) ? KB : (nb - ib0); \
        const int first_k = (ib0 == 0); \
        const mc_b8_blk_t * bp = (const mc_b8_blk_t *) gbp + (size_t) ib0 * n_cols_total + (size_t) col0 * k_cnt; \
        int64_t r0 = ir0_start; \
        if (p16) { \
            for (; ir0_end - r0 > 8; r0 += 16) { \
                const int n1 = (r0 + 16 <= ir0_end) ? 8 : (int) (ir0_end - r0 - 8); \
                PACK_A_FN(src0_base, nb01, r0, 8, ib0, k_cnt, uA, dxA); \
                PACK_A_FN(src0_base, nb01, r0 + 8, n1, ib0, k_cnt, uA1, dxA1); \
                mc_run_packed_strip16_32(k_cnt, uA, dxA, uA1, dxA1, bp, dst_cols, n_cols, r0, n1, first_k, (BIAS_SCALAR)); \
            } \
        } \
        for (; r0 < ir0_end; r0 += 8) { \
            const int n_rows = (r0 + 8 <= ir0_end) ? 8 : (int) (ir0_end - r0); \
            PACK_A_FN(src0_base, nb01, r0, n_rows, ib0, k_cnt, uA, dxA); \
            mc_run_packed_strip_32(k_cnt, uA, dxA, bp, dst_cols, n_cols, r0, n_rows, first_k, (BIAS_SCALAR)); \
        } \
    } \
}

MC_DEFINE_GEMM_PANEL_PRE_AVX2(q8_0,   QK8_0,    128, mc_pack_a8_q8_0)
MC_DEFINE_GEMM_PANEL_PRE_AVX2(iq4_nl, QK4_NL,   128, mc_pack_a8_iq4_nl)
MC_DEFINE_GEMM_PANEL_PRE_AVX2(mxfp4,  QK_MXFP4,  16, mc_pack_a8_mxfp4)
MC_DEFINE_GEMM_PANEL_PRE_AVX2(q2_0,   QK8_0,     16, mc_pack_a8_q2_0)
#undef MC_DEFINE_GEMM_PANEL_PRE_AVX2
#endif // !__AVX512F__

typedef struct {
    int8_t  qs[32];
    float   d;
    int32_t neg16_sum_lo;
    int32_t neg16_sum_hi;
} mc_b8_blk16_t;

static inline void mc_pack_b8_blk16_panel_q8_0(
        const void * const * GGML_RESTRICT vy, int n_cols, int ib0_q8, int k_cnt_q8,
        mc_b8_blk16_t * GGML_RESTRICT bp) {
    const __m256i ones256 = _mm256_set1_epi8(1);
    const __m256i zero256 = _mm256_setzero_si256();
    for (int j = 0; j < n_cols; ++j) {
        const block_q8_0 * col = (const block_q8_0 *) vy[j];
        for (int b = 0; b < k_cnt_q8; ++b) {
            const block_q8_0 * blk = &col[ib0_q8 + b];
            mc_b8_blk16_t * dst = &bp[j * k_cnt_q8 + b];
            const __m256i q = _mm256_loadu_si256((const __m256i *) blk->qs);
            _mm256_storeu_si256((__m256i *) dst->qs, q);
            dst->d = _cvtsh_ss(blk->d);
            const __m256i s256 = _mm256_dpbusd_avx_epi32(zero256, ones256, q);
            dst->neg16_sum_lo = -16 * mc_hsum_epi32_128_avx2(_mm256_castsi256_si128(s256));
            dst->neg16_sum_hi = -16 * mc_hsum_epi32_128_avx2(_mm256_extracti128_si256(s256, 1));
        }
    }
}

static inline void mc_pack_a8_nvfp4(
        const char * GGML_RESTRICT src0_base, size_t nb01,
        int64_t r0, int n_rows, int ib0_nv, int k_cnt_nv,
        __m256i * GGML_RESTRICT uA, __m256 * GGML_RESTRICT dxA16) {
    const block_nvfp4 * rows[8];
    for (int r = 0; r < n_rows; ++r) rows[r] = (const block_nvfp4 *) (src0_base + (r0 + r) * nb01);
    for (int r = n_rows; r < 8; ++r) rows[r] = rows[0];
    const __m128i lut128 = _mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_fp4), _mm_set1_epi8(16));
    const __m128i m4b128 = _mm_set1_epi8(0x0f);
    for (int b = 0; b < k_cnt_nv; ++b) {
        const int ib = ib0_nv + b;
        for (int s = 0; s < 4; ++s) {
            dxA16[b * 4 + s] = _mm256_setr_ps(
                GGML_CPU_UE4M3_TO_FP32(rows[0][ib].d[s]), GGML_CPU_UE4M3_TO_FP32(rows[1][ib].d[s]),
                GGML_CPU_UE4M3_TO_FP32(rows[2][ib].d[s]), GGML_CPU_UE4M3_TO_FP32(rows[3][ib].d[s]),
                GGML_CPU_UE4M3_TO_FP32(rows[4][ib].d[s]), GGML_CPU_UE4M3_TO_FP32(rows[5][ib].d[s]),
                GGML_CPU_UE4M3_TO_FP32(rows[6][ib].d[s]), GGML_CPU_UE4M3_TO_FP32(rows[7][ib].d[s]));
        }
        for (int half = 0; half < 2; ++half) {
            const int off = half * 16;
            __m256i * ub = uA + (b * 2 + half) * 8;
            for (int q = 0; q < 2; ++q) {
                const int r = q * 4;
                const __m128i q0 = _mm_loadu_si128((const __m128i *) (rows[r + 0][ib].qs + off));
                const __m128i q1 = _mm_loadu_si128((const __m128i *) (rows[r + 1][ib].qs + off));
                const __m128i q2 = _mm_loadu_si128((const __m128i *) (rows[r + 2][ib].qs + off));
                const __m128i q3 = _mm_loadu_si128((const __m128i *) (rows[r + 3][ib].qs + off));
                const __m128i l0 = _mm_shuffle_epi8(lut128, _mm_and_si128(q0, m4b128));
                const __m128i h0 = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q0, 4), m4b128));
                const __m128i l1 = _mm_shuffle_epi8(lut128, _mm_and_si128(q1, m4b128));
                const __m128i h1 = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q1, 4), m4b128));
                const __m128i l2 = _mm_shuffle_epi8(lut128, _mm_and_si128(q2, m4b128));
                const __m128i h2 = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q2, 4), m4b128));
                const __m128i l3 = _mm_shuffle_epi8(lut128, _mm_and_si128(q3, m4b128));
                const __m128i h3 = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q3, 4), m4b128));
                const __m256i v0 = MM256_SET_M128I(_mm_unpackhi_epi64(l0, h0), _mm_unpacklo_epi64(l0, h0));
                const __m256i v1 = MM256_SET_M128I(_mm_unpackhi_epi64(l1, h1), _mm_unpacklo_epi64(l1, h1));
                const __m256i v2 = MM256_SET_M128I(_mm_unpackhi_epi64(l2, h2), _mm_unpacklo_epi64(l2, h2));
                const __m256i v3 = MM256_SET_M128I(_mm_unpackhi_epi64(l3, h3), _mm_unpacklo_epi64(l3, h3));
                mc_transpose_store_quad_avx2(ub, q, v0, v1, v2, v3);
            }
        }
    }
}

static inline void mc_run_packed_strip_16x2(
        int k_cnt_q8, const __m256i * GGML_RESTRICT uA, const __m256 * GGML_RESTRICT dxA16,
        const mc_b8_blk16_t * GGML_RESTRICT bp,
        float * const * GGML_RESTRICT dst_cols, int n_cols,
        int64_t r0, int n_rows, int first_k) {
    int j = 0;
    for (; j + 5 < n_cols; j += 6) {
        const mc_b8_blk16_t * b0 = &bp[(j + 0) * k_cnt_q8];
        const mc_b8_blk16_t * b1 = &bp[(j + 1) * k_cnt_q8];
        const mc_b8_blk16_t * b2 = &bp[(j + 2) * k_cnt_q8];
        const mc_b8_blk16_t * b3 = &bp[(j + 3) * k_cnt_q8];
        const mc_b8_blk16_t * b4 = &bp[(j + 4) * k_cnt_q8];
        const mc_b8_blk16_t * b5 = &bp[(j + 5) * k_cnt_q8];
        __m256 f0 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 0] + r0);
        __m256 f1 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 1] + r0);
        __m256 f2 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 2] + r0);
        __m256 f3 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 3] + r0);
        __m256 f4 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 4] + r0);
        __m256 f5 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 5] + r0);
        for (int b = 0; b < k_cnt_q8; ++b) {
            const __m256i * ub = uA + b * 8;
            const int8_t * p0 = b0[b].qs;
            const int8_t * p1 = b1[b].qs;
            const int8_t * p2 = b2[b].qs;
            const int8_t * p3 = b3[b].qs;
            const int8_t * p4 = b4[b].qs;
            const int8_t * p5 = b5[b].qs;

            __m256i i0 = _mm256_set1_epi32(b0[b].neg16_sum_lo);
            __m256i i1 = _mm256_set1_epi32(b1[b].neg16_sum_lo);
            __m256i i2 = _mm256_set1_epi32(b2[b].neg16_sum_lo);
            __m256i i3 = _mm256_set1_epi32(b3[b].neg16_sum_lo);
            __m256i i4 = _mm256_set1_epi32(b4[b].neg16_sum_lo);
            __m256i i5 = _mm256_set1_epi32(b5[b].neg16_sum_lo);
            for (int g = 0; g < 4; ++g) {
                const __m256i ua = ub[g];
                i0 = _mm256_dpbusd_avx_epi32(i0, ua, _mm256_set1_epi32(mc_load_i32_u(p0 + g * 4)));
                i1 = _mm256_dpbusd_avx_epi32(i1, ua, _mm256_set1_epi32(mc_load_i32_u(p1 + g * 4)));
                i2 = _mm256_dpbusd_avx_epi32(i2, ua, _mm256_set1_epi32(mc_load_i32_u(p2 + g * 4)));
                i3 = _mm256_dpbusd_avx_epi32(i3, ua, _mm256_set1_epi32(mc_load_i32_u(p3 + g * 4)));
                i4 = _mm256_dpbusd_avx_epi32(i4, ua, _mm256_set1_epi32(mc_load_i32_u(p4 + g * 4)));
                i5 = _mm256_dpbusd_avx_epi32(i5, ua, _mm256_set1_epi32(mc_load_i32_u(p5 + g * 4)));
            }
            const __m256 da_lo = dxA16[b * 2 + 0];
            f0 = _mm256_fmadd_ps(_mm256_mul_ps(da_lo, _mm256_set1_ps(b0[b].d)), _mm256_cvtepi32_ps(i0), f0);
            f1 = _mm256_fmadd_ps(_mm256_mul_ps(da_lo, _mm256_set1_ps(b1[b].d)), _mm256_cvtepi32_ps(i1), f1);
            f2 = _mm256_fmadd_ps(_mm256_mul_ps(da_lo, _mm256_set1_ps(b2[b].d)), _mm256_cvtepi32_ps(i2), f2);
            f3 = _mm256_fmadd_ps(_mm256_mul_ps(da_lo, _mm256_set1_ps(b3[b].d)), _mm256_cvtepi32_ps(i3), f3);
            f4 = _mm256_fmadd_ps(_mm256_mul_ps(da_lo, _mm256_set1_ps(b4[b].d)), _mm256_cvtepi32_ps(i4), f4);
            f5 = _mm256_fmadd_ps(_mm256_mul_ps(da_lo, _mm256_set1_ps(b5[b].d)), _mm256_cvtepi32_ps(i5), f5);

            i0 = _mm256_set1_epi32(b0[b].neg16_sum_hi);
            i1 = _mm256_set1_epi32(b1[b].neg16_sum_hi);
            i2 = _mm256_set1_epi32(b2[b].neg16_sum_hi);
            i3 = _mm256_set1_epi32(b3[b].neg16_sum_hi);
            i4 = _mm256_set1_epi32(b4[b].neg16_sum_hi);
            i5 = _mm256_set1_epi32(b5[b].neg16_sum_hi);
            for (int g = 4; g < 8; ++g) {
                const __m256i ua = ub[g];
                i0 = _mm256_dpbusd_avx_epi32(i0, ua, _mm256_set1_epi32(mc_load_i32_u(p0 + g * 4)));
                i1 = _mm256_dpbusd_avx_epi32(i1, ua, _mm256_set1_epi32(mc_load_i32_u(p1 + g * 4)));
                i2 = _mm256_dpbusd_avx_epi32(i2, ua, _mm256_set1_epi32(mc_load_i32_u(p2 + g * 4)));
                i3 = _mm256_dpbusd_avx_epi32(i3, ua, _mm256_set1_epi32(mc_load_i32_u(p3 + g * 4)));
                i4 = _mm256_dpbusd_avx_epi32(i4, ua, _mm256_set1_epi32(mc_load_i32_u(p4 + g * 4)));
                i5 = _mm256_dpbusd_avx_epi32(i5, ua, _mm256_set1_epi32(mc_load_i32_u(p5 + g * 4)));
            }
            const __m256 da_hi = dxA16[b * 2 + 1];
            f0 = _mm256_fmadd_ps(_mm256_mul_ps(da_hi, _mm256_set1_ps(b0[b].d)), _mm256_cvtepi32_ps(i0), f0);
            f1 = _mm256_fmadd_ps(_mm256_mul_ps(da_hi, _mm256_set1_ps(b1[b].d)), _mm256_cvtepi32_ps(i1), f1);
            f2 = _mm256_fmadd_ps(_mm256_mul_ps(da_hi, _mm256_set1_ps(b2[b].d)), _mm256_cvtepi32_ps(i2), f2);
            f3 = _mm256_fmadd_ps(_mm256_mul_ps(da_hi, _mm256_set1_ps(b3[b].d)), _mm256_cvtepi32_ps(i3), f3);
            f4 = _mm256_fmadd_ps(_mm256_mul_ps(da_hi, _mm256_set1_ps(b4[b].d)), _mm256_cvtepi32_ps(i4), f4);
            f5 = _mm256_fmadd_ps(_mm256_mul_ps(da_hi, _mm256_set1_ps(b5[b].d)), _mm256_cvtepi32_ps(i5), f5);
        }
        if (n_rows == 8) {
            _mm256_storeu_ps(dst_cols[j + 0] + r0, f0);
            _mm256_storeu_ps(dst_cols[j + 1] + r0, f1);
            _mm256_storeu_ps(dst_cols[j + 2] + r0, f2);
            _mm256_storeu_ps(dst_cols[j + 3] + r0, f3);
            _mm256_storeu_ps(dst_cols[j + 4] + r0, f4);
            _mm256_storeu_ps(dst_cols[j + 5] + r0, f5);
        } else {
            float t0[8], t1[8], t2[8], t3[8], t4[8], t5[8];
            _mm256_storeu_ps(t0, f0); _mm256_storeu_ps(t1, f1); _mm256_storeu_ps(t2, f2);
            _mm256_storeu_ps(t3, f3); _mm256_storeu_ps(t4, f4); _mm256_storeu_ps(t5, f5);
            for (int r = 0; r < n_rows; ++r) {
                dst_cols[j + 0][r0 + r] = t0[r]; dst_cols[j + 1][r0 + r] = t1[r];
                dst_cols[j + 2][r0 + r] = t2[r]; dst_cols[j + 3][r0 + r] = t3[r];
                dst_cols[j + 4][r0 + r] = t4[r]; dst_cols[j + 5][r0 + r] = t5[r];
            }
        }
    }
    for (; j + 3 < n_cols; j += 4) {
        const mc_b8_blk16_t * b0 = &bp[(j + 0) * k_cnt_q8];
        const mc_b8_blk16_t * b1 = &bp[(j + 1) * k_cnt_q8];
        const mc_b8_blk16_t * b2 = &bp[(j + 2) * k_cnt_q8];
        const mc_b8_blk16_t * b3 = &bp[(j + 3) * k_cnt_q8];
        __m256 f0 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 0] + r0);
        __m256 f1 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 1] + r0);
        __m256 f2 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 2] + r0);
        __m256 f3 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j + 3] + r0);
        for (int b = 0; b < k_cnt_q8; ++b) {
            const __m256i * ub = uA + b * 8;
            const int8_t * p0 = b0[b].qs;
            const int8_t * p1 = b1[b].qs;
            const int8_t * p2 = b2[b].qs;
            const int8_t * p3 = b3[b].qs;

            __m256i i0 = _mm256_set1_epi32(b0[b].neg16_sum_lo);
            __m256i i1 = _mm256_set1_epi32(b1[b].neg16_sum_lo);
            __m256i i2 = _mm256_set1_epi32(b2[b].neg16_sum_lo);
            __m256i i3 = _mm256_set1_epi32(b3[b].neg16_sum_lo);
            for (int g = 0; g < 4; ++g) {
                const __m256i ua = ub[g];
                i0 = _mm256_dpbusd_avx_epi32(i0, ua, _mm256_set1_epi32(mc_load_i32_u(p0 + g * 4)));
                i1 = _mm256_dpbusd_avx_epi32(i1, ua, _mm256_set1_epi32(mc_load_i32_u(p1 + g * 4)));
                i2 = _mm256_dpbusd_avx_epi32(i2, ua, _mm256_set1_epi32(mc_load_i32_u(p2 + g * 4)));
                i3 = _mm256_dpbusd_avx_epi32(i3, ua, _mm256_set1_epi32(mc_load_i32_u(p3 + g * 4)));
            }
            const __m256 da_lo = dxA16[b * 2 + 0];
            f0 = _mm256_fmadd_ps(_mm256_mul_ps(da_lo, _mm256_set1_ps(b0[b].d)), _mm256_cvtepi32_ps(i0), f0);
            f1 = _mm256_fmadd_ps(_mm256_mul_ps(da_lo, _mm256_set1_ps(b1[b].d)), _mm256_cvtepi32_ps(i1), f1);
            f2 = _mm256_fmadd_ps(_mm256_mul_ps(da_lo, _mm256_set1_ps(b2[b].d)), _mm256_cvtepi32_ps(i2), f2);
            f3 = _mm256_fmadd_ps(_mm256_mul_ps(da_lo, _mm256_set1_ps(b3[b].d)), _mm256_cvtepi32_ps(i3), f3);

            i0 = _mm256_set1_epi32(b0[b].neg16_sum_hi);
            i1 = _mm256_set1_epi32(b1[b].neg16_sum_hi);
            i2 = _mm256_set1_epi32(b2[b].neg16_sum_hi);
            i3 = _mm256_set1_epi32(b3[b].neg16_sum_hi);
            for (int g = 4; g < 8; ++g) {
                const __m256i ua = ub[g];
                i0 = _mm256_dpbusd_avx_epi32(i0, ua, _mm256_set1_epi32(mc_load_i32_u(p0 + g * 4)));
                i1 = _mm256_dpbusd_avx_epi32(i1, ua, _mm256_set1_epi32(mc_load_i32_u(p1 + g * 4)));
                i2 = _mm256_dpbusd_avx_epi32(i2, ua, _mm256_set1_epi32(mc_load_i32_u(p2 + g * 4)));
                i3 = _mm256_dpbusd_avx_epi32(i3, ua, _mm256_set1_epi32(mc_load_i32_u(p3 + g * 4)));
            }
            const __m256 da_hi = dxA16[b * 2 + 1];
            f0 = _mm256_fmadd_ps(_mm256_mul_ps(da_hi, _mm256_set1_ps(b0[b].d)), _mm256_cvtepi32_ps(i0), f0);
            f1 = _mm256_fmadd_ps(_mm256_mul_ps(da_hi, _mm256_set1_ps(b1[b].d)), _mm256_cvtepi32_ps(i1), f1);
            f2 = _mm256_fmadd_ps(_mm256_mul_ps(da_hi, _mm256_set1_ps(b2[b].d)), _mm256_cvtepi32_ps(i2), f2);
            f3 = _mm256_fmadd_ps(_mm256_mul_ps(da_hi, _mm256_set1_ps(b3[b].d)), _mm256_cvtepi32_ps(i3), f3);
        }
        if (n_rows == 8) {
            _mm256_storeu_ps(dst_cols[j + 0] + r0, f0);
            _mm256_storeu_ps(dst_cols[j + 1] + r0, f1);
            _mm256_storeu_ps(dst_cols[j + 2] + r0, f2);
            _mm256_storeu_ps(dst_cols[j + 3] + r0, f3);
        } else {
            float t0[8], t1[8], t2[8], t3[8];
            _mm256_storeu_ps(t0, f0); _mm256_storeu_ps(t1, f1);
            _mm256_storeu_ps(t2, f2); _mm256_storeu_ps(t3, f3);
            for (int r = 0; r < n_rows; ++r) {
                dst_cols[j + 0][r0 + r] = t0[r]; dst_cols[j + 1][r0 + r] = t1[r];
                dst_cols[j + 2][r0 + r] = t2[r]; dst_cols[j + 3][r0 + r] = t3[r];
            }
        }
    }
    for (; j < n_cols; ++j) {
        const mc_b8_blk16_t * b0 = &bp[j * k_cnt_q8];
        __m256 f0 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(dst_cols[j] + r0);
        for (int b = 0; b < k_cnt_q8; ++b) {
            const __m256i * ub = uA + b * 8;
            const int8_t * p0 = b0[b].qs;
            __m256i i0 = _mm256_set1_epi32(b0[b].neg16_sum_lo);
            for (int g = 0; g < 4; ++g) {
                i0 = _mm256_dpbusd_avx_epi32(i0, ub[g], _mm256_set1_epi32(mc_load_i32_u(p0 + g * 4)));
            }
            const __m256 db = _mm256_set1_ps(b0[b].d);
            f0 = _mm256_fmadd_ps(_mm256_mul_ps(dxA16[b * 2 + 0], db), _mm256_cvtepi32_ps(i0), f0);

            i0 = _mm256_set1_epi32(b0[b].neg16_sum_hi);
            for (int g = 4; g < 8; ++g) {
                i0 = _mm256_dpbusd_avx_epi32(i0, ub[g], _mm256_set1_epi32(mc_load_i32_u(p0 + g * 4)));
            }
            f0 = _mm256_fmadd_ps(_mm256_mul_ps(dxA16[b * 2 + 1], db), _mm256_cvtepi32_ps(i0), f0);
        }
        if (n_rows == 8) {
            _mm256_storeu_ps(dst_cols[j] + r0, f0);
        } else {
            float t0[8];
            _mm256_storeu_ps(t0, f0);
            for (int r = 0; r < n_rows; ++r) dst_cols[j][r0 + r] = t0[r];
        }
    }
}

void ggml_gemm_panel_nvfp4_q8_0(
        int n, int64_t ir0_start, int64_t ir0_end,
        const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    if (ir0_start >= ir0_end || n_cols <= 0 || n <= 0) return;
    assert(n % QK_NVFP4 == 0);
    const int nb_nv = n / QK_NVFP4;
    enum { KB_NV = 4, JB = 48 };
    MC_ALIGN32 __m256i        uA[KB_NV * 2 * 8];
    MC_ALIGN32 __m256         dxA16[KB_NV * 4];
    MC_ALIGN32 mc_b8_blk16_t  bp[JB * (KB_NV * 2)];
    for (int ib0_nv = 0; ib0_nv < nb_nv; ib0_nv += KB_NV) {
        const int k_cnt_nv = (ib0_nv + KB_NV <= nb_nv) ? KB_NV : (nb_nv - ib0_nv);
        const int first_k  = (ib0_nv == 0);
        for (int j0 = 0; j0 < n_cols; j0 += JB) {
            const int j_cnt = (j0 + JB <= n_cols) ? JB : (n_cols - j0);
            mc_pack_b8_blk16_panel_q8_0(vy + j0, j_cnt, ib0_nv * 2, k_cnt_nv * 2, bp);
            for (int64_t r0 = ir0_start; r0 < ir0_end; r0 += 8) {
                const int n_rows = (r0 + 8 <= ir0_end) ? 8 : (int) (ir0_end - r0);
                mc_pack_a8_nvfp4(src0_base, nb01, r0, n_rows, ib0_nv, k_cnt_nv, uA, dxA16);
                mc_run_packed_strip_16x2(k_cnt_nv * 2, uA, dxA16, bp, dst_cols + j0, j_cnt, r0, n_rows, first_k);
            }
        }
    }
}

#if !defined(__AVX512F__)
// modchip: AVX-VNNI panel GEMM for the K-quants x q8_K (q4_K, q5_K, q6_K, iq4_xs), same layout as the q8_0 panel above:
// 8 weight rows in the 8 int32 lanes, 4 K bytes per lane, the activation dword broadcast, one vpdpbusd per 32 MACs.
// The per row scale of a 32 wide sub-block is applied once per sub-block (cvt + fmadd) instead of once per 32 MACs
// (vpmaddubsw + vpdpwssd per row and column in the 1xN and tiled kernels). Unsigned codes: q4_K/q5_K natively,
// iq4_xs biased by +128 and q6_K by +32 (the lane accumulator starts at -bias * sum(activation)); q6_K has 16 wide
// sub-blocks, the lower and upper half of a 32 byte group get their own scale. The integer sub-block dot products
// are exact; the scaled sums are accumulated in float (sc * dot < 2^24 is exact), so results match the vec_dot
// path up to float rounding of the per super-block sums (like the tiled path). Not built with AVX-512.
typedef struct {
    float   d;      // q8_K d
    int32_t c[16];  // bias correction per sub-block: iq4_xs -128 * bsum32[s] (8), q6_K -32 * bsums[s] (16)
    int32_t mp[8];  // q4_K/q5_K: bsum32[2k] | bsum32[2k+1] << 16 (4), q2_K: bsums[2k] | bsums[2k+1] << 16 (8), int16 pairs for the mins vpdpwssd
} mc_kq_col_t;

typedef struct {
    __m256i u[64];  // sub-block s, dword g: lane r = codes [32*s + 4*g, +4) of weight row r
    union {
    __m256  sc[16]; // sub-block scale per row (small integers, exact in float); 16 for q6_K, 8 otherwise
    __m256i si[16]; // q3_K/q2_K (mc_kq_iscale): the scale as int16 in the low half of each int32 lane, high half 0
    };
    __m256i mn[8];  // q4_K/q5_K (4), q2_K (8): mins[2k] | mins[2k+1] << 16 per row
    __m256  d;      // super-block d per row
    __m256  dmin;   // super-block dmin per row (q4_K/q5_K)
} mc_kq_a8_t;

enum { MC_KQ_Q4_K = 0, MC_KQ_Q5_K = 1, MC_KQ_IQ4_XS = 2, MC_KQ_Q6_K = 3, MC_KQ_IQ3_S = 4, MC_KQ_IQ3_XXS = 5,
       MC_KQ_IQ2_XXS = 6, MC_KQ_IQ2_XS = 7, MC_KQ_IQ2_S = 8, MC_KQ_IQ1_M = 9, MC_KQ_IQ4_KS = 10, MC_KQ_IQ4_K = 11, MC_KQ_IQ5_KS = 12,
       MC_KQ_IQ5_K = 13, MC_KQ_IQ6_K = 14, MC_KQ_IQ3_K = 15, MC_KQ_IQ3_KS = 16, MC_KQ_IQ2_K = 17, MC_KQ_IQ2_KS = 18, MC_KQ_IQ2_KL = 19,
       MC_KQ_Q3_K = 20, MC_KQ_Q2_K = 21 };

// kinds with 16 wide sub-block scales (16 entries of sc and c); the others have 8 sub-blocks of 32
static inline __attribute__((always_inline)) int mc_kq_is16(const int kind) {
    return kind == MC_KQ_Q6_K || kind == MC_KQ_IQ2_XS || kind == MC_KQ_IQ2_S || kind == MC_KQ_IQ1_M || kind == MC_KQ_IQ4_K ||
           kind == MC_KQ_IQ5_K || kind == MC_KQ_IQ6_K || kind == MC_KQ_IQ2_K || kind == MC_KQ_IQ3_K || kind == MC_KQ_Q3_K ||
           kind == MC_KQ_Q2_K;
}

// unsigned bias of the packed codes (the lane accumulators start at -bias * sum(activations) of the sub-block)
static inline __attribute__((always_inline)) int32_t mc_kq_bias(const int kind) {
    switch (kind) {
        case MC_KQ_Q6_K:    return 32;
        case MC_KQ_IQ4_XS:  return 128;
        case MC_KQ_IQ4_KS:  return 128;
        case MC_KQ_IQ4_K:   return 128;
        case MC_KQ_IQ5_KS:  return 128;
        case MC_KQ_IQ6_K:   return 128;
        case MC_KQ_IQ5_K:   return 128;
        case MC_KQ_IQ3_S:   return 16;
        case MC_KQ_IQ1_M:   return 16;
        case MC_KQ_Q3_K:    return 4;
        case MC_KQ_Q2_K:    return 0;
        default:            return 64;   // iq3_xxs, iq2_xxs, iq2_xs, iq2_s, iq3_k, iq3_ks
    }
}

static inline void mc_kq_pack_cols(const void * const * GGML_RESTRICT vy, int n_cols, int ib, int kind,
        mc_kq_col_t * GGML_RESTRICT bc, const int8_t ** GGML_RESTRICT q8) {
    for (int j = 0; j < n_cols; ++j) {
        const block_q8_K * y = (const block_q8_K *) vy[j] + ib;
        int32_t b32[8];
        for (int s = 0; s < 8; ++s) {
            b32[s] = (int32_t) y->bsums[2 * s] + (int32_t) y->bsums[2 * s + 1];
        }
        bc[j].d = y->d;
        if (mc_kq_is16(kind)) {
            const int32_t bias = mc_kq_bias(kind);
            for (int s = 0; s < 16; ++s) {
                bc[j].c[s] = -bias * (int32_t) y->bsums[s];
            }
            if (kind == MC_KQ_Q2_K) {
                for (int k = 0; k < 8; ++k) {
                    bc[j].mp[k] = (int32_t) (((uint32_t) (uint16_t) y->bsums[2 * k]) | ((uint32_t) (uint16_t) y->bsums[2 * k + 1] << 16));
                }
            }
        } else if (kind != MC_KQ_Q4_K && kind != MC_KQ_Q5_K) {
            const int32_t bias = mc_kq_bias(kind);
            for (int s = 0; s < 8; ++s) {
                bc[j].c[s] = -bias * b32[s];
            }
        } else {
            for (int k = 0; k < 4; ++k) {
                bc[j].mp[k] = (int32_t) (((uint32_t) b32[2 * k] & 0xffffu) | ((uint32_t) b32[2 * k + 1] << 16));
            }
        }
        q8[j] = y->qs;
    }
}

// q4_K and q5_K share the 12 byte scale/min packing and the nibble layout (64 wide chunk j: low nibbles of qs[32j..]
// = sub-block 2j, high nibbles = sub-block 2j+1); q5_K adds bit 2j / 2j+1 of qh as the 5th bit
static inline void mc_kq_pack_a8_q45_K(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, int is_q5, mc_kq_a8_t * GGML_RESTRICT A) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    const uint8_t * qs[8];
    const uint8_t * qh[8];
    MC_ALIGN32 int32_t sc[8][8];
    MC_ALIGN32 int32_t mp[4][8];
    MC_ALIGN32 float   dd[8];
    MC_ALIGN32 float   dm[8];
    for (int r = 0; r < 8; ++r) {
        const char * row = src0_base + (r0 + (r < n_rows ? r : 0)) * nb01;
        uint32_t utmp[4];
        const uint8_t * scales;
        ggml_half d, dmin;
        if (is_q5) {
            const block_q5_K * x = (const block_q5_K *) row + ib;
            qs[r] = x->qs; qh[r] = x->qh; scales = x->scales; d = x->d; dmin = x->dmin;
        } else {
            const block_q4_K * x = (const block_q4_K *) row + ib;
            qs[r] = x->qs; qh[r] = NULL; scales = x->scales; d = x->d; dmin = x->dmin;
        }
        memcpy(utmp, scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const uint8_t * s8 = (const uint8_t *) &utmp[0];
        const uint8_t * m8 = (const uint8_t *) &utmp[2];
        for (int s = 0; s < 8; ++s) {
            sc[s][r] = r < n_rows ? s8[s] : 0;
        }
        for (int k = 0; k < 4; ++k) {
            mp[k][r] = r < n_rows ? (int32_t) ((uint32_t) m8[2 * k] | ((uint32_t) m8[2 * k + 1] << 16)) : 0;
        }
        dd[r] = GGML_CPU_FP16_TO_FP32(d);
        dm[r] = GGML_CPU_FP16_TO_FP32(dmin);
    }
    const __m256i m4  = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi8(1);
    for (int q = 0; q < 2; ++q) {
        const int rb = 4 * q;
        __m256i h0 = _mm256_setzero_si256(), h1 = h0, h2 = h0, h3 = h0;
        if (is_q5) {
            h0 = _mm256_loadu_si256((const __m256i *) qh[rb + 0]);
            h1 = _mm256_loadu_si256((const __m256i *) qh[rb + 1]);
            h2 = _mm256_loadu_si256((const __m256i *) qh[rb + 2]);
            h3 = _mm256_loadu_si256((const __m256i *) qh[rb + 3]);
        }
        for (int j = 0; j < 4; ++j) {
            const __m256i b0 = _mm256_loadu_si256((const __m256i *) (qs[rb + 0] + 32 * j));
            const __m256i b1 = _mm256_loadu_si256((const __m256i *) (qs[rb + 1] + 32 * j));
            const __m256i b2 = _mm256_loadu_si256((const __m256i *) (qs[rb + 2] + 32 * j));
            const __m256i b3 = _mm256_loadu_si256((const __m256i *) (qs[rb + 3] + 32 * j));
            __m256i l0 = _mm256_and_si256(b0, m4), l1 = _mm256_and_si256(b1, m4);
            __m256i l2 = _mm256_and_si256(b2, m4), l3 = _mm256_and_si256(b3, m4);
            __m256i u0 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), m4), u1 = _mm256_and_si256(_mm256_srli_epi16(b1, 4), m4);
            __m256i u2 = _mm256_and_si256(_mm256_srli_epi16(b2, 4), m4), u3 = _mm256_and_si256(_mm256_srli_epi16(b3, 4), m4);
            if (is_q5) {
                // bit (2j) of each qh byte -> bit 4 of the low code, bit (2j+1) -> bit 4 of the high code
                const __m128i sl = _mm_cvtsi32_si128(2 * j);
                const __m128i sh = _mm_cvtsi32_si128(2 * j + 1);
                l0 = _mm256_or_si256(l0, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h0, sl), one), 4));
                l1 = _mm256_or_si256(l1, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h1, sl), one), 4));
                l2 = _mm256_or_si256(l2, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h2, sl), one), 4));
                l3 = _mm256_or_si256(l3, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h3, sl), one), 4));
                u0 = _mm256_or_si256(u0, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h0, sh), one), 4));
                u1 = _mm256_or_si256(u1, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h1, sh), one), 4));
                u2 = _mm256_or_si256(u2, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h2, sh), one), 4));
                u3 = _mm256_or_si256(u3, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h3, sh), one), 4));
            }
            mc_transpose_store_quad_avx2(A->u + (2 * j + 0) * 8, q, l0, l1, l2, l3);
            mc_transpose_store_quad_avx2(A->u + (2 * j + 1) * 8, q, u0, u1, u2, u3);
        }
    }
    for (int s = 0; s < 8; ++s) {
        A->sc[s] = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *) sc[s]));
    }
    for (int k = 0; k < 4; ++k) {
        A->mn[k] = _mm256_loadu_si256((const __m256i *) mp[k]);
    }
    A->d    = _mm256_loadu_ps(dd);
    A->dmin = _mm256_loadu_ps(dm);
}

static inline void mc_kq_pack_a8_iq4_xs(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const block_iq4_xs * x[8];
    MC_ALIGN32 int32_t sc[8][8];
    MC_ALIGN32 float   dd[8];
    for (int r = 0; r < 8; ++r) {
        x[r] = (const block_iq4_xs *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        const uint16_t sh = x[r]->scales_h;
        for (int s = 0; s < 8; ++s) {
            const int ls = ((x[r]->scales_l[s / 2] >> (4 * (s % 2))) & 0xf) | (((sh >> (2 * s)) & 3) << 4);
            sc[s][r] = r < n_rows ? ls - 32 : 0;
        }
        dd[r] = GGML_CPU_FP16_TO_FP32(x[r]->d);
    }
    // codes biased to unsigned: kvalues_iq4nl + 128
    const __m128i lut = _mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80));
    const __m128i m4  = _mm_set1_epi8(0x0f);
    for (int s = 0; s < 8; ++s) {
        for (int q = 0; q < 2; ++q) {
            __m256i v[4];
            for (int k = 0; k < 4; ++k) {
                const __m128i b = _mm_loadu_si128((const __m128i *) (x[4 * q + k]->qs + 16 * s));
                v[k] = MM256_SET_M128I(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(b, 4), m4)),
                                       _mm_shuffle_epi8(lut, _mm_and_si128(b, m4)));
            }
            mc_transpose_store_quad_avx2(A->u + s * 8, q, v[0], v[1], v[2], v[3]);
        }
        A->sc[s] = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *) sc[s]));
    }
    A->d = _mm256_loadu_ps(dd);
}

// q6_K: in half n (128 values) the 32 wide group m takes its low 4 bits from ql[64n + 32(m & 1) ..] (low nibble for
// m < 2, high nibble for m >= 2) and its high 2 bits from bits 2m, 2m+1 of qh[32n ..]; the codes are q + 32 (0..63)
static inline void mc_kq_pack_a8_q6_K(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const block_q6_K * x[8];
    MC_ALIGN32 int32_t sc[16][8];
    MC_ALIGN32 float   dd[8];
    for (int r = 0; r < 8; ++r) {
        x[r] = (const block_q6_K *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        for (int s = 0; s < 16; ++s) {
            sc[s][r] = r < n_rows ? (int32_t) x[r]->scales[s] : 0;
        }
        dd[r] = GGML_CPU_FP16_TO_FP32(x[r]->d);
    }
    const __m256i m4  = _mm256_set1_epi8(0x0f);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    for (int n = 0; n < 2; ++n) {
        for (int m = 0; m < 4; ++m) {
            for (int q = 0; q < 2; ++q) {
                __m256i v[4];
                for (int k = 0; k < 4; ++k) {
                    const block_q6_K * xr = x[4 * q + k];
                    const __m256i ql = _mm256_loadu_si256((const __m256i *) (xr->ql + 64 * n + 32 * (m & 1)));
                    const __m256i qh = _mm256_loadu_si256((const __m256i *) (xr->qh + 32 * n));
                    const __m256i lo = (m < 2) ? _mm256_and_si256(ql, m4) : _mm256_and_si256(_mm256_srli_epi16(ql, 4), m4);
                    __m256i hi;
                    switch (m) {
                        case 0:  hi = _mm256_slli_epi16(qh, 4); break;
                        case 1:  hi = _mm256_slli_epi16(qh, 2); break;
                        case 2:  hi = qh; break;
                        default: hi = _mm256_srli_epi16(qh, 2); break;
                    }
                    v[k] = _mm256_or_si256(lo, _mm256_and_si256(hi, m30));
                }
                mc_transpose_store_quad_avx2(A->u + (4 * n + m) * 8, q, v[0], v[1], v[2], v[3]);
            }
        }
    }
    for (int s = 0; s < 16; ++s) {
        A->sc[s] = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *) sc[s]));
    }
    A->d = _mm256_loadu_ps(dd);
}

// iq3_s / iq3_xxs: a grid entry holds 4 consecutive values, i.e. exactly one dword of the panel (lane = row), so the
// rows are unpacked into 8-dword vectors (grid gather, then the signs) and transposed 4 rows at a time like iq4_xs.
// The magnitudes get the sign of their sign bit and a bias that makes them unsigned for vpdpbusd: iq3_s +16 (1..31),
// iq3_xxs +64 (2..126); the lane accumulator starts at -bias * sum(activations) of the sub-block (mc_kq_col_t.c).
// Sub-block scales are 2*ls+1; the 1/4 of iq3_xxs is folded into d (a power of two, exact).
static inline __m256i mc_kq_iq3_signed_biased(__m256i grid, uint32_t sgn32, __m256i bias) {
    // dword g takes sign bits 4g..4g+3 of sgn32, bit 4g+j for byte j
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i bcast  = _mm256_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12,
                                            0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12);
    const __m256i bitsel = _mm256_set1_epi32(0x08040201);
    const __m256i t = _mm256_shuffle_epi8(_mm256_srlv_epi32(_mm256_set1_epi32((int) sgn32), shifts), bcast);
    const __m256i m = _mm256_cmpeq_epi8(_mm256_and_si256(t, bitsel), bitsel);
    return _mm256_add_epi8(_mm256_sub_epi8(_mm256_xor_si256(grid, m), m), bias);
}

static inline void mc_kq_pack_a8_iq3_s(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const int gx = mc_iq3_gmode() == 1;
    const block_iq3_s * x[8];
    MC_ALIGN32 int32_t sc[8][8];
    MC_ALIGN32 float   dd[8];
    for (int r = 0; r < 8; ++r) {
        x[r] = (const block_iq3_s *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        for (int s = 0; s < 8; ++s) {
            sc[s][r] = r < n_rows ? 2 * ((x[r]->scales[s / 2] >> (4 * (s % 2))) & 0xf) + 1 : 0;
        }
        dd[r] = GGML_CPU_FP16_TO_FP32(x[r]->d);
    }
    // grid index of dword g in sub-block s: qs[8s + g] | bit g of qh[s] << 8
    const __m256i hshift = _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1);
    const __m256i hmask  = _mm256_set1_epi32(256);
    const __m256i bias   = _mm256_set1_epi8(16);
    for (int s = 0; s < 8; ++s) {
        for (int q = 0; q < 2; ++q) {
            __m256i v[4];
            for (int k = 0; k < 4; ++k) {
                const block_iq3_s * xr = x[4 * q + k];
                const __m256i idx = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (xr->qs + 8 * s))),
                        _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(xr->qh[s]), hshift), hmask));
                const __m256i grid = gx ? mc_iq3_grid8_tab(iq3s_grid, idx) : _mm256_i32gather_epi32((const int *) iq3s_grid, idx, 4);
                uint32_t sg;
                memcpy(&sg, xr->signs + 4 * s, sizeof(sg));
                v[k] = mc_kq_iq3_signed_biased(grid, sg, bias);
            }
            mc_transpose_store_quad_avx2(A->u + s * 8, q, v[0], v[1], v[2], v[3]);
        }
        A->sc[s] = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *) sc[s]));
    }
    A->d = _mm256_loadu_ps(dd);
}

static inline void mc_kq_pack_a8_iq3_xxs(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const int gx = mc_iq3_gmode() == 1;
    const block_iq3_xxs * x[8];
    MC_ALIGN32 int32_t  sc[8][8];
    MC_ALIGN32 uint32_t sg[8][8];
    MC_ALIGN32 float    dd[8];
    for (int r = 0; r < 8; ++r) {
        x[r] = (const block_iq3_xxs *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        const uint8_t * gas = x[r]->qs + QK_K/4;
        for (int s = 0; s < 8; ++s) {
            uint32_t aux;
            memcpy(&aux, gas + 4 * s, sizeof(aux));
            sc[s][r] = r < n_rows ? 2 * (int32_t) (aux >> 28) + 1 : 0;
            sg[s][r] = (uint32_t) ksigns_iq2xs[aux & 127] | ((uint32_t) ksigns_iq2xs[(aux >> 7) & 127] << 8) |
                       ((uint32_t) ksigns_iq2xs[(aux >> 14) & 127] << 16) | ((uint32_t) ksigns_iq2xs[(aux >> 21) & 127] << 24);
        }
        dd[r] = 0.25f * GGML_CPU_FP16_TO_FP32(x[r]->d);
    }
    const __m256i bias = _mm256_set1_epi8(64);
    for (int s = 0; s < 8; ++s) {
        for (int q = 0; q < 2; ++q) {
            __m256i v[4];
            for (int k = 0; k < 4; ++k) {
                const int r = 4 * q + k;
                const __m256i idx  = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (x[r]->qs + 8 * s)));
                const __m256i grid = gx ? mc_iq3_grid8_tab(iq3xxs_grid, idx) : _mm256_i32gather_epi32((const int *) iq3xxs_grid, idx, 4);
                v[k] = mc_kq_iq3_signed_biased(grid, sg[s][r], bias);
            }
            mc_transpose_store_quad_avx2(A->u + s * 8, q, v[0], v[1], v[2], v[3]);
        }
        A->sc[s] = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *) sc[s]));
    }
    A->d = _mm256_loadu_ps(dd);
}

// iq2_xxs / iq2_xs / iq2_s / iq1_m: a grid entry holds 8 values (two panel dwords), so the 8 dwords of a 32 wide
// sub-block of one row are 4 grid entries (one 4 x 64-bit gather). iq2: magnitudes {8, 25, 43} with explicit sign bits,
// bias +64, scales (2*ls+1)/8 per 32 (iq2_xxs) or per 16 values (iq2_xs, iq2_s). iq1_m: grid values -1/0/1 plus a
// +-1/8 shift per 8 values, packed exactly as 8*grid +- 1 (-9..9, bias +16) with the 1/8 folded into d; 3-bit scales
// 2*ls+1 per 16 values. The powers of two folded into d are exact.
static inline __m256i mc_kq_grid4(const uint64_t * grid, __m128i idx, const int gx) {
    if (!gx) {
        return _mm256_i32gather_epi64((const long long *) grid, idx, 8);
    }
    const uint64_t i01 = (uint64_t) _mm_cvtsi128_si64(idx), i23 = (uint64_t) _mm_extract_epi64(idx, 1);
    return _mm256_setr_epi64x((long long) grid[(uint32_t) i01], (long long) grid[i01 >> 32],
                              (long long) grid[(uint32_t) i23], (long long) grid[i23 >> 32]);
}

static inline uint32_t mc_kq_ksigns4(uint32_t a) {
    return (uint32_t) ksigns_iq2xs[a & 127] | ((uint32_t) ksigns_iq2xs[(a >> 7) & 127] << 8) |
           ((uint32_t) ksigns_iq2xs[(a >> 14) & 127] << 16) | ((uint32_t) ksigns_iq2xs[(a >> 21) & 127] << 24);
}

static inline void mc_kq_pack_a8_iq2_xxs(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const int gx = mc_iq3_gmode() == 1;
    const block_iq2_xxs * x[8];
    MC_ALIGN32 int32_t  sc[8][8];
    MC_ALIGN32 uint32_t sg[8][8];
    MC_ALIGN32 uint32_t gi[8][8];
    MC_ALIGN32 float    dd[8];
    for (int r = 0; r < 8; ++r) {
        x[r] = (const block_iq2_xxs *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        const uint8_t * q = (const uint8_t *) x[r]->qs;
        for (int s = 0; s < 8; ++s) {
            uint32_t a0, a1;
            memcpy(&a0, q + 8 * s, 4);
            memcpy(&a1, q + 8 * s + 4, 4);
            gi[s][r] = a0;
            sg[s][r] = mc_kq_ksigns4(a1);
            sc[s][r] = r < n_rows ? 2 * (int32_t) (a1 >> 28) + 1 : 0;
        }
        dd[r] = 0.125f * GGML_CPU_FP16_TO_FP32(x[r]->d);
    }
    const __m256i bias = _mm256_set1_epi8(64);
    for (int s = 0; s < 8; ++s) {
        for (int q = 0; q < 2; ++q) {
            __m256i v[4];
            for (int k = 0; k < 4; ++k) {
                const int r = 4 * q + k;
                const __m256i grid = mc_kq_grid4(iq2xxs_grid, _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) gi[s][r])), gx);
                v[k] = mc_kq_iq3_signed_biased(grid, sg[s][r], bias);
            }
            mc_transpose_store_quad_avx2(A->u + s * 8, q, v[0], v[1], v[2], v[3]);
        }
        A->sc[s] = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *) sc[s]));
    }
    A->d = _mm256_loadu_ps(dd);
}

// iq2_xs and iq2_s share the scales (two nibbles per 32 values, 16 wide sub-blocks) and the (2*ls+1)/8 factor
static inline void mc_kq_pack_a8_iq2_xs_s(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, int is_s, mc_kq_a8_t * GGML_RESTRICT A) {
    const int gx = mc_iq3_gmode() == 1;
    MC_ALIGN32 int32_t  sc[16][8];
    MC_ALIGN32 uint32_t sg[8][8];
    MC_ALIGN32 float    dd[8];
    __m128i gidx[8][8];
    for (int r = 0; r < 8; ++r) {
        const char * row = src0_base + (r0 + (r < n_rows ? r : 0)) * nb01;
        const uint8_t * scales;
        if (is_s) {
            const block_iq2_s * x = (const block_iq2_s *) row + ib;
            scales = x->scales;
            dd[r] = 0.125f * GGML_CPU_FP16_TO_FP32(x->d);
            for (int s = 0; s < 8; ++s) {
                uint32_t q4, s4;
                memcpy(&q4, x->qs + 4 * s, 4);
                memcpy(&s4, x->qs + QK_K/8 + 4 * s, 4);
                const __m128i lo = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) q4));
                const __m128i hi = _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(x->qh[s]), _mm_setr_epi32(8, 6, 4, 2)),
                                                 _mm_set1_epi32(0x300));
                gidx[s][r] = _mm_or_si128(lo, hi);
                sg[s][r] = s4;
            }
        } else {
            const block_iq2_xs * x = (const block_iq2_xs *) row + ib;
            scales = x->scales;
            dd[r] = 0.125f * GGML_CPU_FP16_TO_FP32(x->d);
            for (int s = 0; s < 8; ++s) {
                const __m128i q = _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *) (x->qs + 4 * s)));
                gidx[s][r] = _mm_and_si128(q, _mm_set1_epi32(511));
                sg[s][r] = (uint32_t) ksigns_iq2xs[x->qs[4 * s + 0] >> 9] | ((uint32_t) ksigns_iq2xs[x->qs[4 * s + 1] >> 9] << 8) |
                           ((uint32_t) ksigns_iq2xs[x->qs[4 * s + 2] >> 9] << 16) | ((uint32_t) ksigns_iq2xs[x->qs[4 * s + 3] >> 9] << 24);
            }
        }
        for (int s = 0; s < 8; ++s) {
            sc[2 * s + 0][r] = r < n_rows ? 2 * (scales[s] & 0xf) + 1 : 0;
            sc[2 * s + 1][r] = r < n_rows ? 2 * (scales[s] >> 4) + 1 : 0;
        }
    }
    const uint64_t * table = is_s ? iq2s_grid : iq2xs_grid;
    const __m256i bias = _mm256_set1_epi8(64);
    for (int s = 0; s < 8; ++s) {
        for (int q = 0; q < 2; ++q) {
            __m256i v[4];
            for (int k = 0; k < 4; ++k) {
                const int r = 4 * q + k;
                v[k] = mc_kq_iq3_signed_biased(mc_kq_grid4(table, gidx[s][r], gx), sg[s][r], bias);
            }
            mc_transpose_store_quad_avx2(A->u + s * 8, q, v[0], v[1], v[2], v[3]);
        }
    }
    for (int s = 0; s < 16; ++s) {
        A->sc[s] = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *) sc[s]));
    }
    A->d = _mm256_loadu_ps(dd);
}

static inline void mc_kq_pack_a8_iq1_m(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const int gx = mc_iq3_gmode() == 1;
    MC_ALIGN32 int32_t  sc[16][8];
    MC_ALIGN32 float    dd[8];
    __m128i gidx[8][8];
    MC_ALIGN32 int32_t  dsh[8][8][4];   // per sub-block and row: the +-1 shift of each 8 value group, in all 4 bytes
    for (int r = 0; r < 8; ++r) {
        const block_iq1_m * x = (const block_iq1_m *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        uint16_t sc16[4];
        memcpy(sc16, x->scales, sizeof(sc16));
        iq1m_scale_t scale;
        scale.u16 = (sc16[0] >> 12) | ((sc16[1] >> 8) & 0x00f0) | ((sc16[2] >> 4) & 0x0f00) | (sc16[3] & 0xf000);
        dd[r] = 0.125f * GGML_CPU_FP16_TO_FP32(scale.f16);
        for (int s = 0; s < 8; ++s) {
            const uint8_t * qs = x->qs + 4 * s;
            const uint8_t * qh = x->qh + 2 * s;
            gidx[s][r] = _mm_setr_epi32(qs[0] | ((qh[0] << 8) & 0x700), qs[1] | ((qh[0] << 4) & 0x700),
                                        qs[2] | ((qh[1] << 8) & 0x700), qs[3] | ((qh[1] << 4) & 0x700));
            dsh[s][r][0] = qh[0] & 0x08 ? (int32_t) 0xffffffff : 0x01010101;
            dsh[s][r][1] = qh[0] & 0x80 ? (int32_t) 0xffffffff : 0x01010101;
            dsh[s][r][2] = qh[1] & 0x08 ? (int32_t) 0xffffffff : 0x01010101;
            dsh[s][r][3] = qh[1] & 0x80 ? (int32_t) 0xffffffff : 0x01010101;
            sc[2 * s + 0][r] = r < n_rows ? 2 * ((sc16[s / 2] >> (6 * (s % 2) + 0)) & 0x7) + 1 : 0;
            sc[2 * s + 1][r] = r < n_rows ? 2 * ((sc16[s / 2] >> (6 * (s % 2) + 3)) & 0x7) + 1 : 0;
        }
    }
    const __m256i eight = _mm256_set1_epi8(8);
    const __m256i bias  = _mm256_set1_epi8(16);
    for (int s = 0; s < 8; ++s) {
        for (int q = 0; q < 2; ++q) {
            __m256i v[4];
            for (int k = 0; k < 4; ++k) {
                const int r = 4 * q + k;
                const __m256i grid = mc_kq_grid4(iq1s_grid, gidx[s][r], gx);   // int8 -1/0/1
                const int32_t * d4 = dsh[s][r];
                const __m256i shift = _mm256_setr_epi32(d4[0], d4[0], d4[1], d4[1], d4[2], d4[2], d4[3], d4[3]);
                // 8*grid + shift + 16 (all bytes in 7..25)
                v[k] = _mm256_add_epi8(_mm256_add_epi8(_mm256_sign_epi8(eight, grid), shift), bias);
            }
            mc_transpose_store_quad_avx2(A->u + s * 8, q, v[0], v[1], v[2], v[3]);
        }
    }
    for (int s = 0; s < 16; ++s) {
        A->sc[s] = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i *) sc[s]));
    }
    A->d = _mm256_loadu_ps(dd);
}

static inline __m256 mc_kq_load_dst(const float * p, int n_rows, int first_k) {
    if (first_k) {
        return _mm256_setzero_ps();
    }
    if (n_rows == 8) {
        return _mm256_loadu_ps(p);
    }
    MC_ALIGN32 float t[8] = { 0 };
    for (int r = 0; r < n_rows; ++r) t[r] = p[r];
    return _mm256_loadu_ps(t);
}

static inline void mc_kq_store_dst(float * p, int n_rows, __m256 v) {
    if (n_rows == 8) {
        _mm256_storeu_ps(p, v);
        return;
    }
    MC_ALIGN32 float t[8];
    _mm256_storeu_ps(t, v);
    for (int r = 0; r < n_rows; ++r) p[r] = t[r];
}

// 1: q4_K/q5_K mins of 8 sub-blocks of 32, 2: q2_K mins of 16 sub-blocks of 16 (the codes have no bias)
static inline __attribute__((always_inline)) int mc_kq_mins(const int kind) {
    return kind == MC_KQ_Q4_K || kind == MC_KQ_Q5_K ? 1 : kind == MC_KQ_Q2_K ? 2 : 0;
}

// q3_K/q2_K: the dot of a 16 wide sub-block fits int16 (|q3_K| <= 16 * 4 * 128, q2_K <= 16 * 3 * 128), so the scale is
// applied by one vpdpwssd (dot in the low half of the lane, the scale in the low half of si, high half 0) into an int32
// sum of the super-block (< 2^23), converted once: 2 instructions per sub-block and column fewer than cvt + fma. The float
// path summed the same integers exactly (all below 2^24), so the results are bit-identical.
static inline __attribute__((always_inline)) int mc_kq_iscale(const int kind) {
    return kind == MC_KQ_Q3_K || kind == MC_KQ_Q2_K;
}

// d * dy * sum_s sc[s] * dot_s  (- dmin * dy * sum_s mins[s] * bsums[s] for q4_K/q5_K/q2_K)
static inline __m256 mc_kq_epilogue(const mc_kq_a8_t * GGML_RESTRICT A, const mc_kq_col_t * GGML_RESTRICT bc,
        __m256 acc, __m256 f, int mins) {
    const __m256 dy = _mm256_set1_ps(bc->d);
    f = _mm256_fmadd_ps(_mm256_mul_ps(A->d, dy), acc, f);
    if (mins) {
        __m256i m = _mm256_dpwssd_avx_epi32(_mm256_setzero_si256(), A->mn[0], _mm256_set1_epi32(bc->mp[0]));
        m = _mm256_dpwssd_avx_epi32(m, A->mn[1], _mm256_set1_epi32(bc->mp[1]));
        m = _mm256_dpwssd_avx_epi32(m, A->mn[2], _mm256_set1_epi32(bc->mp[2]));
        m = _mm256_dpwssd_avx_epi32(m, A->mn[3], _mm256_set1_epi32(bc->mp[3]));
        if (mins == 2) {
            m = _mm256_dpwssd_avx_epi32(m, A->mn[4], _mm256_set1_epi32(bc->mp[4]));
            m = _mm256_dpwssd_avx_epi32(m, A->mn[5], _mm256_set1_epi32(bc->mp[5]));
            m = _mm256_dpwssd_avx_epi32(m, A->mn[6], _mm256_set1_epi32(bc->mp[6]));
            m = _mm256_dpwssd_avx_epi32(m, A->mn[7], _mm256_set1_epi32(bc->mp[7]));
        }
        f = _mm256_fnmadd_ps(_mm256_mul_ps(A->dmin, dy), _mm256_cvtepi32_ps(m), f);
    }
    return f;
}

#define MC_KQ_DOT(i, p, g, ug) (i) = _mm256_dpbusd_avx_epi32((i), (ug), _mm256_set1_epi32(mc_load_i32_u((p) + 4 * (g))))

// one sub-block of 4 columns: 32 wide (dwords 0..7 of group s) or, for q6_K, 16 wide (dwords [g0, g1))
#define MC_KQ_SUB4(sb, g0, g1)                                                                  \
    do {                                                                                        \
        __m256i i0, i1, i2, i3;                                                                 \
        if (mins) {                                                                             \
            i0 = i1 = i2 = i3 = _mm256_setzero_si256();                                         \
        } else {                                                                                \
            i0 = _mm256_set1_epi32(bc[0].c[sb]); i1 = _mm256_set1_epi32(bc[1].c[sb]);           \
            i2 = _mm256_set1_epi32(bc[2].c[sb]); i3 = _mm256_set1_epi32(bc[3].c[sb]);           \
        }                                                                                       \
        for (int g = (g0); g < (g1); ++g) {                                                     \
            const __m256i ug = _mm256_loadu_si256(u + g);                                       \
            MC_KQ_DOT(i0, p0, g, ug); MC_KQ_DOT(i1, p1, g, ug);                                 \
            MC_KQ_DOT(i2, p2, g, ug); MC_KQ_DOT(i3, p3, g, ug);                                 \
        }                                                                                       \
        if (mc_kq_iscale(kind)) {                                                               \
            const __m256i si = A->si[sb];                                                       \
            ia0 = _mm256_dpwssd_avx_epi32(ia0, i0, si); ia1 = _mm256_dpwssd_avx_epi32(ia1, i1, si); \
            ia2 = _mm256_dpwssd_avx_epi32(ia2, i2, si); ia3 = _mm256_dpwssd_avx_epi32(ia3, i3, si); \
        } else {                                                                                \
            const __m256 sc = A->sc[sb];                                                        \
            a0 = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(i0), a0);                               \
            a1 = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(i1), a1);                               \
            a2 = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(i2), a2);                               \
            a3 = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(i3), a3);                               \
        }                                                                                       \
    } while (0)

static inline __attribute__((always_inline)) void mc_kq_run4(const mc_kq_a8_t * GGML_RESTRICT A,
        const mc_kq_col_t * GGML_RESTRICT bc, const int8_t * const * GGML_RESTRICT q8, float * const * GGML_RESTRICT dst,
        int64_t r0, int n_rows, int first_k, const int kind) {
    const int mins = mc_kq_mins(kind);
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    __m256i ia0 = _mm256_setzero_si256(), ia1 = ia0, ia2 = ia0, ia3 = ia0;
    for (int s = 0; s < 8; ++s) {
        const __m256i * u = A->u + 8 * s;
        const int8_t * p0 = q8[0] + 32 * s;
        const int8_t * p1 = q8[1] + 32 * s;
        const int8_t * p2 = q8[2] + 32 * s;
        const int8_t * p3 = q8[3] + 32 * s;
        if (mc_kq_is16(kind)) {
            MC_KQ_SUB4(2 * s + 0, 0, 4);
            MC_KQ_SUB4(2 * s + 1, 4, 8);
        } else {
            MC_KQ_SUB4(s, 0, 8);
        }
    }
    if (mc_kq_iscale(kind)) {
        a0 = _mm256_cvtepi32_ps(ia0); a1 = _mm256_cvtepi32_ps(ia1);
        a2 = _mm256_cvtepi32_ps(ia2); a3 = _mm256_cvtepi32_ps(ia3);
    }
    mc_kq_store_dst(dst[0] + r0, n_rows, mc_kq_epilogue(A, &bc[0], a0, mc_kq_load_dst(dst[0] + r0, n_rows, first_k), mins));
    mc_kq_store_dst(dst[1] + r0, n_rows, mc_kq_epilogue(A, &bc[1], a1, mc_kq_load_dst(dst[1] + r0, n_rows, first_k), mins));
    mc_kq_store_dst(dst[2] + r0, n_rows, mc_kq_epilogue(A, &bc[2], a2, mc_kq_load_dst(dst[2] + r0, n_rows, first_k), mins));
    mc_kq_store_dst(dst[3] + r0, n_rows, mc_kq_epilogue(A, &bc[3], a3, mc_kq_load_dst(dst[3] + r0, n_rows, first_k), mins));
}
#undef MC_KQ_SUB4

static inline __attribute__((always_inline)) void mc_kq_run1(const mc_kq_a8_t * GGML_RESTRICT A,
        const mc_kq_col_t * GGML_RESTRICT bc, const int8_t * GGML_RESTRICT q8, float * GGML_RESTRICT dst,
        int64_t r0, int n_rows, int first_k, const int kind) {
    const int mins = mc_kq_mins(kind);
    __m256 a0 = _mm256_setzero_ps();
    __m256i ia0 = _mm256_setzero_si256();
    for (int s = 0; s < 8; ++s) {
        const __m256i * u = A->u + 8 * s;
        const int8_t * p0 = q8 + 32 * s;
        if (mc_kq_is16(kind)) {
            __m256i i0 = _mm256_set1_epi32(bc->c[2 * s + 0]);
            __m256i i1 = _mm256_set1_epi32(bc->c[2 * s + 1]);
            MC_KQ_DOT(i0, p0, 0, _mm256_loadu_si256(u + 0)); MC_KQ_DOT(i1, p0, 4, _mm256_loadu_si256(u + 4));
            MC_KQ_DOT(i0, p0, 1, _mm256_loadu_si256(u + 1)); MC_KQ_DOT(i1, p0, 5, _mm256_loadu_si256(u + 5));
            MC_KQ_DOT(i0, p0, 2, _mm256_loadu_si256(u + 2)); MC_KQ_DOT(i1, p0, 6, _mm256_loadu_si256(u + 6));
            MC_KQ_DOT(i0, p0, 3, _mm256_loadu_si256(u + 3)); MC_KQ_DOT(i1, p0, 7, _mm256_loadu_si256(u + 7));
            if (mc_kq_iscale(kind)) {
                ia0 = _mm256_dpwssd_avx_epi32(ia0, i0, A->si[2 * s + 0]);
                ia0 = _mm256_dpwssd_avx_epi32(ia0, i1, A->si[2 * s + 1]);
            } else {
                a0 = _mm256_fmadd_ps(A->sc[2 * s + 0], _mm256_cvtepi32_ps(i0), a0);
                a0 = _mm256_fmadd_ps(A->sc[2 * s + 1], _mm256_cvtepi32_ps(i1), a0);
            }
        } else {
            __m256i i0 = mins ? _mm256_setzero_si256() : _mm256_set1_epi32(bc->c[s]);
            __m256i i1 = _mm256_setzero_si256();
            MC_KQ_DOT(i0, p0, 0, _mm256_loadu_si256(u + 0)); MC_KQ_DOT(i1, p0, 1, _mm256_loadu_si256(u + 1));
            MC_KQ_DOT(i0, p0, 2, _mm256_loadu_si256(u + 2)); MC_KQ_DOT(i1, p0, 3, _mm256_loadu_si256(u + 3));
            MC_KQ_DOT(i0, p0, 4, _mm256_loadu_si256(u + 4)); MC_KQ_DOT(i1, p0, 5, _mm256_loadu_si256(u + 5));
            MC_KQ_DOT(i0, p0, 6, _mm256_loadu_si256(u + 6)); MC_KQ_DOT(i1, p0, 7, _mm256_loadu_si256(u + 7));
            a0 = _mm256_fmadd_ps(A->sc[s], _mm256_cvtepi32_ps(_mm256_add_epi32(i0, i1)), a0);
        }
    }
    if (mc_kq_iscale(kind)) {
        a0 = _mm256_cvtepi32_ps(ia0);
    }
    mc_kq_store_dst(dst + r0, n_rows, mc_kq_epilogue(A, bc, a0, mc_kq_load_dst(dst + r0, n_rows, first_k), mins));
}
#undef MC_KQ_DOT

// modchip: 16-row variant of the K-quant panel (MODCHIP_PANEL16=0 keeps the 8x4 kernel; see mc_panel16_enabled).
// Two 8-row packs share every activation broadcast (16 rows x 3 columns per micro-kernel call: one broadcast per two
// vpdpbusd instead of one per vpdpbusd), and the per row scales/mins/d of a pack are extracted with vector ops for the
// 8 rows at once instead of a scalar loop per row and sub-block. Per output element the arithmetic is the one of
// mc_kq_run4/run1 (same integer sub-block dots, same fmadd order over the sub-blocks, same epilogue) and the packed
// data are the same, so the results are bit-identical to the 8x4 kernel. Single core: -9..-14% (P-core), -3..-5%
// (E-core) at 16 columns; 10 threads -6..-9% on the expert and dense shapes of qwen4exp.

#define MC16_DOT(i, ug, b) (i) = _mm256_dpbusd_avx_epi32((i), (ug), (b))

#define MC16_SUB3(sb, g0, g1)                                                                           \
    do {                                                                                                \
        __m256i x0, x1, x2, y0, y1, y2;                                                                 \
        if (mins) {                                                                                     \
            x0 = x1 = x2 = _mm256_setzero_si256();                                                      \
        } else {                                                                                        \
            x0 = _mm256_set1_epi32(bc[0].c[sb]); x1 = _mm256_set1_epi32(bc[1].c[sb]);                   \
            x2 = _mm256_set1_epi32(bc[2].c[sb]);                                                        \
        }                                                                                               \
        y0 = x0; y1 = x1; y2 = x2;                                                                      \
        for (int g = (g0); g < (g1); ++g) {                                                             \
            const __m256i ua = _mm256_loadu_si256(u0 + g);                                              \
            const __m256i ub = _mm256_loadu_si256(u1 + g);                                              \
            __m256i b;                                                                                  \
            b = _mm256_set1_epi32(mc_load_i32_u(p0 + 4 * g)); MC16_DOT(x0, ua, b); MC16_DOT(y0, ub, b); \
            b = _mm256_set1_epi32(mc_load_i32_u(p1 + 4 * g)); MC16_DOT(x1, ua, b); MC16_DOT(y1, ub, b); \
            b = _mm256_set1_epi32(mc_load_i32_u(p2 + 4 * g)); MC16_DOT(x2, ua, b); MC16_DOT(y2, ub, b); \
        }                                                                                               \
        if (mc_kq_iscale(kind)) {                                                                       \
            const __m256i s0 = A0->si[sb], s1 = A1->si[sb];                                             \
            ia00 = _mm256_dpwssd_avx_epi32(ia00, x0, s0); ia01 = _mm256_dpwssd_avx_epi32(ia01, x1, s0);   \
            ia02 = _mm256_dpwssd_avx_epi32(ia02, x2, s0);                                               \
            ia10 = _mm256_dpwssd_avx_epi32(ia10, y0, s1); ia11 = _mm256_dpwssd_avx_epi32(ia11, y1, s1);   \
            ia12 = _mm256_dpwssd_avx_epi32(ia12, y2, s1);                                               \
        } else {                                                                                        \
            a00 = _mm256_fmadd_ps(A0->sc[sb], _mm256_cvtepi32_ps(x0), a00);                             \
            a01 = _mm256_fmadd_ps(A0->sc[sb], _mm256_cvtepi32_ps(x1), a01);                             \
            a02 = _mm256_fmadd_ps(A0->sc[sb], _mm256_cvtepi32_ps(x2), a02);                             \
            a10 = _mm256_fmadd_ps(A1->sc[sb], _mm256_cvtepi32_ps(y0), a10);                             \
            a11 = _mm256_fmadd_ps(A1->sc[sb], _mm256_cvtepi32_ps(y1), a11);                             \
            a12 = _mm256_fmadd_ps(A1->sc[sb], _mm256_cvtepi32_ps(y2), a12);                             \
        }                                                                                               \
    } while (0)

static inline __attribute__((always_inline)) void mc_kq_run16x3(const mc_kq_a8_t * GGML_RESTRICT A0,
        const mc_kq_a8_t * GGML_RESTRICT A1, const mc_kq_col_t * GGML_RESTRICT bc, const int8_t * const * GGML_RESTRICT q8,
        float * const * GGML_RESTRICT dst, int64_t r0, int n_rows1, int first_k, const int kind) {
    const int mins = mc_kq_mins(kind);
    __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a10 = a00, a11 = a00, a12 = a00;
    __m256i ia00 = _mm256_setzero_si256(), ia01 = ia00, ia02 = ia00, ia10 = ia00, ia11 = ia00, ia12 = ia00;
    for (int s = 0; s < 8; ++s) {
        const __m256i * u0 = A0->u + 8 * s;
        const __m256i * u1 = A1->u + 8 * s;
        const int8_t * p0 = q8[0] + 32 * s;
        const int8_t * p1 = q8[1] + 32 * s;
        const int8_t * p2 = q8[2] + 32 * s;
        if (mc_kq_is16(kind)) {
            MC16_SUB3(2 * s + 0, 0, 4);
            MC16_SUB3(2 * s + 1, 4, 8);
        } else {
            MC16_SUB3(s, 0, 8);
        }
    }
    if (mc_kq_iscale(kind)) {
        a00 = _mm256_cvtepi32_ps(ia00); a01 = _mm256_cvtepi32_ps(ia01); a02 = _mm256_cvtepi32_ps(ia02);
        a10 = _mm256_cvtepi32_ps(ia10); a11 = _mm256_cvtepi32_ps(ia11); a12 = _mm256_cvtepi32_ps(ia12);
    }
    mc_kq_store_dst(dst[0] + r0, 8, mc_kq_epilogue(A0, &bc[0], a00, mc_kq_load_dst(dst[0] + r0, 8, first_k), mins));
    mc_kq_store_dst(dst[1] + r0, 8, mc_kq_epilogue(A0, &bc[1], a01, mc_kq_load_dst(dst[1] + r0, 8, first_k), mins));
    mc_kq_store_dst(dst[2] + r0, 8, mc_kq_epilogue(A0, &bc[2], a02, mc_kq_load_dst(dst[2] + r0, 8, first_k), mins));
    mc_kq_store_dst(dst[0] + r0 + 8, n_rows1, mc_kq_epilogue(A1, &bc[0], a10, mc_kq_load_dst(dst[0] + r0 + 8, n_rows1, first_k), mins));
    mc_kq_store_dst(dst[1] + r0 + 8, n_rows1, mc_kq_epilogue(A1, &bc[1], a11, mc_kq_load_dst(dst[1] + r0 + 8, n_rows1, first_k), mins));
    mc_kq_store_dst(dst[2] + r0 + 8, n_rows1, mc_kq_epilogue(A1, &bc[2], a12, mc_kq_load_dst(dst[2] + r0 + 8, n_rows1, first_k), mins));
}

#define MC16_SUB2(sb, g0, g1)                                                                           \
    do {                                                                                                \
        __m256i x0, x1, y0, y1;                                                                         \
        if (mins) {                                                                                     \
            x0 = x1 = _mm256_setzero_si256();                                                           \
        } else {                                                                                        \
            x0 = _mm256_set1_epi32(bc[0].c[sb]); x1 = _mm256_set1_epi32(bc[1].c[sb]);                   \
        }                                                                                               \
        y0 = x0; y1 = x1;                                                                               \
        for (int g = (g0); g < (g1); ++g) {                                                             \
            const __m256i ua = _mm256_loadu_si256(u0 + g);                                              \
            const __m256i ub = _mm256_loadu_si256(u1 + g);                                              \
            __m256i b;                                                                                  \
            b = _mm256_set1_epi32(mc_load_i32_u(p0 + 4 * g)); MC16_DOT(x0, ua, b); MC16_DOT(y0, ub, b); \
            b = _mm256_set1_epi32(mc_load_i32_u(p1 + 4 * g)); MC16_DOT(x1, ua, b); MC16_DOT(y1, ub, b); \
        }                                                                                               \
        if (mc_kq_iscale(kind)) {                                                                       \
            const __m256i s0 = A0->si[sb], s1 = A1->si[sb];                                             \
            ia00 = _mm256_dpwssd_avx_epi32(ia00, x0, s0); ia01 = _mm256_dpwssd_avx_epi32(ia01, x1, s0);   \
            ia10 = _mm256_dpwssd_avx_epi32(ia10, y0, s1); ia11 = _mm256_dpwssd_avx_epi32(ia11, y1, s1);   \
        } else {                                                                                        \
            a00 = _mm256_fmadd_ps(A0->sc[sb], _mm256_cvtepi32_ps(x0), a00);                             \
            a01 = _mm256_fmadd_ps(A0->sc[sb], _mm256_cvtepi32_ps(x1), a01);                             \
            a10 = _mm256_fmadd_ps(A1->sc[sb], _mm256_cvtepi32_ps(y0), a10);                             \
            a11 = _mm256_fmadd_ps(A1->sc[sb], _mm256_cvtepi32_ps(y1), a11);                             \
        }                                                                                               \
    } while (0)

static inline __attribute__((always_inline)) void mc_kq_run16x2(const mc_kq_a8_t * GGML_RESTRICT A0,
        const mc_kq_a8_t * GGML_RESTRICT A1, const mc_kq_col_t * GGML_RESTRICT bc, const int8_t * const * GGML_RESTRICT q8,
        float * const * GGML_RESTRICT dst, int64_t r0, int n_rows1, int first_k, const int kind) {
    const int mins = mc_kq_mins(kind);
    __m256 a00 = _mm256_setzero_ps(), a01 = a00, a10 = a00, a11 = a00;
    __m256i ia00 = _mm256_setzero_si256(), ia01 = ia00, ia10 = ia00, ia11 = ia00;
    for (int s = 0; s < 8; ++s) {
        const __m256i * u0 = A0->u + 8 * s;
        const __m256i * u1 = A1->u + 8 * s;
        const int8_t * p0 = q8[0] + 32 * s;
        const int8_t * p1 = q8[1] + 32 * s;
        if (mc_kq_is16(kind)) {
            MC16_SUB2(2 * s + 0, 0, 4);
            MC16_SUB2(2 * s + 1, 4, 8);
        } else {
            MC16_SUB2(s, 0, 8);
        }
    }
    if (mc_kq_iscale(kind)) {
        a00 = _mm256_cvtepi32_ps(ia00); a01 = _mm256_cvtepi32_ps(ia01);
        a10 = _mm256_cvtepi32_ps(ia10); a11 = _mm256_cvtepi32_ps(ia11);
    }
    mc_kq_store_dst(dst[0] + r0, 8, mc_kq_epilogue(A0, &bc[0], a00, mc_kq_load_dst(dst[0] + r0, 8, first_k), mins));
    mc_kq_store_dst(dst[1] + r0, 8, mc_kq_epilogue(A0, &bc[1], a01, mc_kq_load_dst(dst[1] + r0, 8, first_k), mins));
    mc_kq_store_dst(dst[0] + r0 + 8, n_rows1, mc_kq_epilogue(A1, &bc[0], a10, mc_kq_load_dst(dst[0] + r0 + 8, n_rows1, first_k), mins));
    mc_kq_store_dst(dst[1] + r0 + 8, n_rows1, mc_kq_epilogue(A1, &bc[1], a11, mc_kq_load_dst(dst[1] + r0 + 8, n_rows1, first_k), mins));
}

static inline __m256i mc_kq_row_mask(int n_rows) {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(n_rows), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

// 8 half values sitting in the low 16 bits of the 8 int32 lanes -> float (exact)
static inline __m256 mc_kq_half_lo16_to_ps(__m256i v) {
    const __m256i pick = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
                                          0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i p = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v, pick), 0x08); // qwords 0, 2
    return _mm256_cvtph_ps(_mm256_castsi256_si128(p));
}

static inline void mc_kq_pack_a8_iq4_xs_v(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const block_iq4_xs * x[8];
    for (int r = 0; r < 8; ++r) {
        x[r] = (const block_iq4_xs *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
    }
    // first 8 bytes of a block: d | scales_h << 16 | scales_l[0..3] << 32
    const __m256i X0 = _mm256_set_m128i(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) x[4]), _mm_loadl_epi64((const __m128i *) x[5])),
                                        _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) x[0]), _mm_loadl_epi64((const __m128i *) x[1])));
    const __m256i X1 = _mm256_set_m128i(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) x[6]), _mm_loadl_epi64((const __m128i *) x[7])),
                                        _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) x[2]), _mm_loadl_epi64((const __m128i *) x[3])));
    const __m256i DH = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(X0), _mm256_castsi256_ps(X1), 0x88)); // dwords 0,2
    const __m256i L  = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(X0), _mm256_castsi256_ps(X1), 0xdd)); // dwords 1,3
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i m4 = _mm256_set1_epi32(0xf), m2 = _mm256_set1_epi32(3), b32 = _mm256_set1_epi32(32);
    for (int s = 0; s < 8; ++s) {
        const __m256i lo = _mm256_and_si256(_mm256_srli_epi32(L, 8 * (s / 2) + 4 * (s % 2)), m4);
        const __m256i hi = _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(DH, 16 + 2 * s), m2), 4);
        const __m256i ls = _mm256_and_si256(_mm256_sub_epi32(_mm256_or_si256(lo, hi), b32), valid);
        A->sc[s] = _mm256_cvtepi32_ps(ls);
    }
    A->d = mc_kq_half_lo16_to_ps(DH);
    const __m128i lut = _mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80));
    const __m128i m4b = _mm_set1_epi8(0x0f);
    for (int s = 0; s < 8; ++s) {
        for (int q = 0; q < 2; ++q) {
            __m256i v[4];
            for (int k = 0; k < 4; ++k) {
                const __m128i b = _mm_loadu_si128((const __m128i *) (x[4 * q + k]->qs + 16 * s));
                v[k] = MM256_SET_M128I(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(b, 4), m4b)),
                                       _mm_shuffle_epi8(lut, _mm_and_si128(b, m4b)));
            }
            mc_transpose_store_quad_avx2(A->u + s * 8, q, v[0], v[1], v[2], v[3]);
        }
    }
}

static inline void mc_kq_pack_a8_q45_K_v(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, int is_q5, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * qs[8];
    const uint8_t * qh[8];
    const char * blk[8];
    for (int r = 0; r < 8; ++r) {
        const char * row = src0_base + (r0 + (r < n_rows ? r : 0)) * nb01;
        if (is_q5) {
            const block_q5_K * x = (const block_q5_K *) row + ib;
            qs[r] = x->qs; qh[r] = x->qh; blk[r] = (const char *) x;
        } else {
            const block_q4_K * x = (const block_q4_K *) row + ib;
            qs[r] = x->qs; qh[r] = NULL; blk[r] = (const char *) x;
        }
    }
    // first 16 bytes of a block: d | dmin << 16, utmp[0], utmp[1], utmp[2]; rows r and r+4 share a 256-bit register
    const __m256i R0 = _mm256_loadu2_m128i((const __m128i *) blk[4], (const __m128i *) blk[0]);
    const __m256i R1 = _mm256_loadu2_m128i((const __m128i *) blk[5], (const __m128i *) blk[1]);
    const __m256i R2 = _mm256_loadu2_m128i((const __m128i *) blk[6], (const __m128i *) blk[2]);
    const __m256i R3 = _mm256_loadu2_m128i((const __m128i *) blk[7], (const __m128i *) blk[3]);
    const __m256i t0 = _mm256_unpacklo_epi32(R0, R1), t1 = _mm256_unpackhi_epi32(R0, R1);
    const __m256i t2 = _mm256_unpacklo_epi32(R2, R3), t3 = _mm256_unpackhi_epi32(R2, R3);
    const __m256i DM = _mm256_unpacklo_epi64(t0, t2); // lane r: d | dmin << 16
    const __m256i U0 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i U1 = _mm256_unpacklo_epi64(t1, t3);
    const __m256i U2 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i km1 = _mm256_set1_epi32(0x3f3f3f3f), km2 = _mm256_set1_epi32(0x0f0f0f0f), km3 = _mm256_set1_epi32(0x03030303);
    const __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(U2, 4), km2), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(U1, 6), km3), 4));
    const __m256i ua = _mm256_and_si256(U1, km1);
    const __m256i u1 = _mm256_or_si256(_mm256_and_si256(U2, km2), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(U0, 6), km3), 4));
    const __m256i u0 = _mm256_and_si256(U0, km1);
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i mff = _mm256_set1_epi32(0xff);
    for (int s = 0; s < 4; ++s) {
        A->sc[s]     = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_and_si256(_mm256_srli_epi32(u0, 8 * s), mff), valid));
        A->sc[s + 4] = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_and_si256(_mm256_srli_epi32(u1, 8 * s), mff), valid));
    }
    // mins m8[0..3] = bytes of ua, m8[4..7] = bytes of u3; mp[k] = m8[2k] | m8[2k+1] << 16
    A->mn[0] = _mm256_and_si256(_mm256_or_si256(_mm256_and_si256(ua, mff), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(ua, 8), mff), 16)), valid);
    A->mn[1] = _mm256_and_si256(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(ua, 16), mff), _mm256_slli_epi32(_mm256_srli_epi32(ua, 24), 16)), valid);
    A->mn[2] = _mm256_and_si256(_mm256_or_si256(_mm256_and_si256(u3, mff), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(u3, 8), mff), 16)), valid);
    A->mn[3] = _mm256_and_si256(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(u3, 16), mff), _mm256_slli_epi32(_mm256_srli_epi32(u3, 24), 16)), valid);
    A->d    = mc_kq_half_lo16_to_ps(DM);
    A->dmin = mc_kq_half_lo16_to_ps(_mm256_srli_epi32(DM, 16));
    const __m256i m4  = _mm256_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi8(1);
    for (int q = 0; q < 2; ++q) {
        const int rb = 4 * q;
        __m256i h0 = _mm256_setzero_si256(), h1 = h0, h2 = h0, h3 = h0;
        if (is_q5) {
            h0 = _mm256_loadu_si256((const __m256i *) qh[rb + 0]);
            h1 = _mm256_loadu_si256((const __m256i *) qh[rb + 1]);
            h2 = _mm256_loadu_si256((const __m256i *) qh[rb + 2]);
            h3 = _mm256_loadu_si256((const __m256i *) qh[rb + 3]);
        }
        for (int j = 0; j < 4; ++j) {
            const __m256i b0 = _mm256_loadu_si256((const __m256i *) (qs[rb + 0] + 32 * j));
            const __m256i b1 = _mm256_loadu_si256((const __m256i *) (qs[rb + 1] + 32 * j));
            const __m256i b2 = _mm256_loadu_si256((const __m256i *) (qs[rb + 2] + 32 * j));
            const __m256i b3 = _mm256_loadu_si256((const __m256i *) (qs[rb + 3] + 32 * j));
            __m256i l0 = _mm256_and_si256(b0, m4), l1 = _mm256_and_si256(b1, m4);
            __m256i l2 = _mm256_and_si256(b2, m4), l3 = _mm256_and_si256(b3, m4);
            __m256i v0 = _mm256_and_si256(_mm256_srli_epi16(b0, 4), m4), v1 = _mm256_and_si256(_mm256_srli_epi16(b1, 4), m4);
            __m256i v2 = _mm256_and_si256(_mm256_srli_epi16(b2, 4), m4), v3 = _mm256_and_si256(_mm256_srli_epi16(b3, 4), m4);
            if (is_q5) {
                const __m128i sl = _mm_cvtsi32_si128(2 * j);
                const __m128i sh = _mm_cvtsi32_si128(2 * j + 1);
                l0 = _mm256_or_si256(l0, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h0, sl), one), 4));
                l1 = _mm256_or_si256(l1, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h1, sl), one), 4));
                l2 = _mm256_or_si256(l2, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h2, sl), one), 4));
                l3 = _mm256_or_si256(l3, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h3, sl), one), 4));
                v0 = _mm256_or_si256(v0, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h0, sh), one), 4));
                v1 = _mm256_or_si256(v1, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h1, sh), one), 4));
                v2 = _mm256_or_si256(v2, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h2, sh), one), 4));
                v3 = _mm256_or_si256(v3, _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(h3, sh), one), 4));
            }
            mc_transpose_store_quad_avx2(A->u + (2 * j + 0) * 8, q, l0, l1, l2, l3);
            mc_transpose_store_quad_avx2(A->u + (2 * j + 1) * 8, q, v0, v1, v2, v3);
        }
    }
}

// modchip: MODCHIP_KQ_PACK_T=0 keeps the packs above; unset or 1: the iq4_xs, q4_K and q5_K packs of the 16-row panel
// transpose the 4-bit codes first and expand them after, on hosts without AVX-512; 2: on every host. The packs above
// expand the nibbles of 4 rows to bytes, then transpose and store 128-bit halves (two passes for 8 rows). Here rows r
// and r+4 share a register, one 4x4 dword transpose gives the 8 rows of a dword group in lane order, and the nibble
// split (and the iq4_xs LUT) runs once per stored register. The packed bytes are the same, so results are bit-identical.
static int mc_kq_pack_t_state = -1;
static inline int mc_kq_pack_t_enabled(void) {
    int v = mc_kq_pack_t_state;
    if (v < 0) {
        const char * e = getenv("MODCHIP_KQ_PACK_T");
        const int ev = (e && e[0] != '\0') ? atoi(e) : 1;
        v = (ev == 2 || (ev == 1 && !ggml_cpu_has_avx512())) ? 1 : 0;
        mc_kq_pack_t_state = v;
    }
    return v;
}

// p[r] + off: 16 bytes of each of the 8 rows; g[i] lane r = dword i of row r
static inline __attribute__((always_inline)) void mc_kq_transpose8x4(const uint8_t * const * GGML_RESTRICT p, int off, __m256i * GGML_RESTRICT g) {
    const __m256i v0 = _mm256_loadu2_m128i((const __m128i *) (p[4] + off), (const __m128i *) (p[0] + off));
    const __m256i v1 = _mm256_loadu2_m128i((const __m128i *) (p[5] + off), (const __m128i *) (p[1] + off));
    const __m256i v2 = _mm256_loadu2_m128i((const __m128i *) (p[6] + off), (const __m128i *) (p[2] + off));
    const __m256i v3 = _mm256_loadu2_m128i((const __m128i *) (p[7] + off), (const __m128i *) (p[3] + off));
    const __m256i t0 = _mm256_unpacklo_epi32(v0, v1);
    const __m256i t1 = _mm256_unpackhi_epi32(v0, v1);
    const __m256i t2 = _mm256_unpacklo_epi32(v2, v3);
    const __m256i t3 = _mm256_unpackhi_epi32(v2, v3);
    g[0] = _mm256_unpacklo_epi64(t0, t2);
    g[1] = _mm256_unpackhi_epi64(t0, t2);
    g[2] = _mm256_unpacklo_epi64(t1, t3);
    g[3] = _mm256_unpackhi_epi64(t1, t3);
}

static inline void mc_kq_pack_a8_iq4_xs_t(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const block_iq4_xs * x[8];
    const uint8_t * qs[8];
    for (int r = 0; r < 8; ++r) {
        x[r]  = (const block_iq4_xs *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        qs[r] = x[r]->qs;
    }
    const __m256i X0 = _mm256_set_m128i(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) x[4]), _mm_loadl_epi64((const __m128i *) x[5])),
                                        _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) x[0]), _mm_loadl_epi64((const __m128i *) x[1])));
    const __m256i X1 = _mm256_set_m128i(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) x[6]), _mm_loadl_epi64((const __m128i *) x[7])),
                                        _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) x[2]), _mm_loadl_epi64((const __m128i *) x[3])));
    const __m256i DH = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(X0), _mm256_castsi256_ps(X1), 0x88));
    const __m256i L  = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(X0), _mm256_castsi256_ps(X1), 0xdd));
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i m4 = _mm256_set1_epi32(0xf), m2 = _mm256_set1_epi32(3), b32 = _mm256_set1_epi32(32);
    for (int s = 0; s < 8; ++s) {
        const __m256i lo = _mm256_and_si256(_mm256_srli_epi32(L, 8 * (s / 2) + 4 * (s % 2)), m4);
        const __m256i hi = _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(DH, 16 + 2 * s), m2), 4);
        const __m256i ls = _mm256_and_si256(_mm256_sub_epi32(_mm256_or_si256(lo, hi), b32), valid);
        A->sc[s] = _mm256_cvtepi32_ps(ls);
    }
    A->d = mc_kq_half_lo16_to_ps(DH);
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80)));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    for (int s = 0; s < 8; ++s) {
        __m256i g[4];
        mc_kq_transpose8x4(qs, 16 * s, g);
        __m256i * u = A->u + 8 * s;
        for (int i = 0; i < 4; ++i) {
            // codes 4i..4i+3 are the low nibbles of dword i, codes 16+4i.. the high nibbles
            _mm256_storeu_si256(u + i,     _mm256_shuffle_epi8(lut, _mm256_and_si256(g[i], m4b)));
            _mm256_storeu_si256(u + 4 + i, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(g[i], 4), m4b)));
        }
    }
}

static inline void mc_kq_pack_a8_q45_K_t(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, int is_q5, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * qs[8];
    const uint8_t * qh[8];
    const char * blk[8];
    for (int r = 0; r < 8; ++r) {
        const char * row = src0_base + (r0 + (r < n_rows ? r : 0)) * nb01;
        if (is_q5) {
            const block_q5_K * x = (const block_q5_K *) row + ib;
            qs[r] = x->qs; qh[r] = x->qh; blk[r] = (const char *) x;
        } else {
            const block_q4_K * x = (const block_q4_K *) row + ib;
            qs[r] = x->qs; qh[r] = x->qs; blk[r] = (const char *) x;
        }
    }
    const __m256i R0 = _mm256_loadu2_m128i((const __m128i *) blk[4], (const __m128i *) blk[0]);
    const __m256i R1 = _mm256_loadu2_m128i((const __m128i *) blk[5], (const __m128i *) blk[1]);
    const __m256i R2 = _mm256_loadu2_m128i((const __m128i *) blk[6], (const __m128i *) blk[2]);
    const __m256i R3 = _mm256_loadu2_m128i((const __m128i *) blk[7], (const __m128i *) blk[3]);
    const __m256i t0 = _mm256_unpacklo_epi32(R0, R1), t1 = _mm256_unpackhi_epi32(R0, R1);
    const __m256i t2 = _mm256_unpacklo_epi32(R2, R3), t3 = _mm256_unpackhi_epi32(R2, R3);
    const __m256i DM = _mm256_unpacklo_epi64(t0, t2);
    const __m256i U0 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i U1 = _mm256_unpacklo_epi64(t1, t3);
    const __m256i U2 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i km1 = _mm256_set1_epi32(0x3f3f3f3f), km2 = _mm256_set1_epi32(0x0f0f0f0f), km3 = _mm256_set1_epi32(0x03030303);
    const __m256i u3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(U2, 4), km2), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(U1, 6), km3), 4));
    const __m256i ua = _mm256_and_si256(U1, km1);
    const __m256i u1 = _mm256_or_si256(_mm256_and_si256(U2, km2), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(U0, 6), km3), 4));
    const __m256i u0 = _mm256_and_si256(U0, km1);
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i mff = _mm256_set1_epi32(0xff);
    for (int s = 0; s < 4; ++s) {
        A->sc[s]     = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_and_si256(_mm256_srli_epi32(u0, 8 * s), mff), valid));
        A->sc[s + 4] = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_and_si256(_mm256_srli_epi32(u1, 8 * s), mff), valid));
    }
    A->mn[0] = _mm256_and_si256(_mm256_or_si256(_mm256_and_si256(ua, mff), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(ua, 8), mff), 16)), valid);
    A->mn[1] = _mm256_and_si256(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(ua, 16), mff), _mm256_slli_epi32(_mm256_srli_epi32(ua, 24), 16)), valid);
    A->mn[2] = _mm256_and_si256(_mm256_or_si256(_mm256_and_si256(u3, mff), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(u3, 8), mff), 16)), valid);
    A->mn[3] = _mm256_and_si256(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(u3, 16), mff), _mm256_slli_epi32(_mm256_srli_epi32(u3, 24), 16)), valid);
    A->d    = mc_kq_half_lo16_to_ps(DM);
    A->dmin = mc_kq_half_lo16_to_ps(_mm256_srli_epi32(DM, 16));
    const __m256i m4  = _mm256_set1_epi8(0x0f);
    const __m256i b4  = _mm256_set1_epi8(0x10);
    // h[i] lane r = dword i of the qh of row r
    __m256i h[8];
    if (is_q5) {
        mc_kq_transpose8x4(qh, 0,  h);
        mc_kq_transpose8x4(qh, 16, h + 4);
    }
    for (int j = 0; j < 4; ++j) {
        __m256i g[8];
        mc_kq_transpose8x4(qs, 32 * j,      g);
        mc_kq_transpose8x4(qs, 32 * j + 16, g + 4);
        __m256i * ul = A->u + (2 * j + 0) * 8;
        __m256i * uh = A->u + (2 * j + 1) * 8;
        for (int i = 0; i < 8; ++i) {
            __m256i l = _mm256_and_si256(g[i], m4);
            __m256i v = _mm256_and_si256(_mm256_srli_epi16(g[i], 4), m4);
            if (is_q5) {
                // bit 2j of a qh byte is bit 4 of the low code, bit 2j+1 of the high code
                const __m256i hl = j <= 2 ? _mm256_slli_epi16(h[i], 4 - 2 * j) : _mm256_srli_epi16(h[i], 2 * j - 4);
                const __m256i hh = j <= 1 ? _mm256_slli_epi16(h[i], 3 - 2 * j) : _mm256_srli_epi16(h[i], 2 * j - 3);
                l = _mm256_or_si256(l, _mm256_and_si256(hl, b4));
                v = _mm256_or_si256(v, _mm256_and_si256(hh, b4));
            }
            _mm256_storeu_si256(ul + i, l);
            _mm256_storeu_si256(uh + i, v);
        }
    }
}

// modchip: iq4_ks packs (ik_llama.cpp's format; nb01 is the row size, with the 4 bytes of the f32 row scale in front of
// the blocks). The codes go through the iq4_xs LUT, biased by 128; the sub-blocks whose scale byte has bit 0 set use the
// second value table, the first + 4 (at most 245 with the bias): 4 is added to their bytes. The sub-block scale is
// (byte & 254) - 127, -127..127, and d is the row scale, so scale * dot can pass 2^24 and its float is rounded (iq4_xs
// stays under it): the result is still the same for a given path. The first 8 bytes of a block are its 8 scale bytes.
// x[r]: block ib of row r (its first 8 bytes are the 8 scale bytes); blk_size: the size of a block; shift: what the second
// value table adds (iq4_ks 4, iq5_ks 2). Returns 1 when the 8 rows pick the same value table in each of the 8 sub-blocks
// (files quantized with MODCHIP_KS_ROWGROUP=8): *bits0 then has bit 8s set when sub-block s uses the second table, and sh
// is not written (the caller picks the table of a sub-block for all rows instead of adding the shift to its bytes).
// want_sh 0: sh is never written. dks: the scales of rows r0.. read ahead by the driver, or NULL (the scale of a row is
// at its start, a cache line the blocks after the first would touch for nothing else).
static inline __attribute__((always_inline)) int mc_kq_ks_head(const char * GGML_RESTRICT src0_base, size_t nb01,
        int64_t r0, int n_rows, int ib, size_t blk_size, int shift, int want_sh, const float * GGML_RESTRICT dks,
        const uint8_t ** GGML_RESTRICT x, mc_kq_a8_t * GGML_RESTRICT A, __m256i * GGML_RESTRICT sh, uint64_t * GGML_RESTRICT bits0) {
    MC_ALIGN32 float dd[8];
    for (int r = 0; r < 8; ++r) {
        const char * row = src0_base + (r0 + (r < n_rows ? r : 0)) * nb01;
        if (dks) {
            dd[r] = dks[r < n_rows ? r : 0];
        } else {
            memcpy(&dd[r], row, sizeof(float));
        }
        x[r] = (const uint8_t *) row + sizeof(float) + (size_t) ib * blk_size;
    }
    const __m256i X0 = _mm256_set_m128i(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) x[4]), _mm_loadl_epi64((const __m128i *) x[5])),
                                        _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) x[0]), _mm_loadl_epi64((const __m128i *) x[1])));
    const __m256i X1 = _mm256_set_m128i(_mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) x[6]), _mm_loadl_epi64((const __m128i *) x[7])),
                                        _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *) x[2]), _mm_loadl_epi64((const __m128i *) x[3])));
    // lane r: scale bytes 0..3 (SL) and 4..7 (SH) of row r
    const __m256i SL = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(X0), _mm256_castsi256_ps(X1), 0x88));
    const __m256i SH = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(X0), _mm256_castsi256_ps(X1), 0xdd));
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i m254 = _mm256_set1_epi32(254), one = _mm256_set1_epi32(1), b127 = _mm256_set1_epi32(127);
    const __m256i four = _mm256_set1_epi8((char) shift);
    const __m256i bit0 = _mm256_set1_epi8(1);
    const __m256i P0 = _mm256_and_si256(X0, bit0), P1 = _mm256_and_si256(X1, bit0);
    const __m256i PB = _mm256_broadcastq_epi64(_mm256_castsi256_si128(P0));
    const __m256i df = _mm256_or_si256(_mm256_xor_si256(P0, PB), _mm256_xor_si256(P1, PB));
    const int uniform = _mm256_testz_si256(df, df);
    *bits0 = (uint64_t) _mm_cvtsi128_si64(_mm256_castsi256_si128(P0));
    const int need_sh = want_sh && !uniform;
    for (int s = 0; s < 8; ++s) {
        const __m256i b = _mm256_srli_epi32(s < 4 ? SL : SH, 8 * (s & 3));
        A->sc[s] = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_sub_epi32(_mm256_and_si256(b, m254), b127), valid));
        if (need_sh) {
            sh[s] = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(b, one), one), four);
        }
    }
    A->d = _mm256_loadu_ps(dd);
    return uniform;
}

static inline void mc_kq_pack_a8_iq4_ks(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, const float * GGML_RESTRICT dks, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * xb[8];
    const block_iq4_ks * x[8];
    uint64_t bits0;
    (void) mc_kq_ks_head(src0_base, nb01, r0, n_rows, ib, sizeof(block_iq4_ks), 4, 0, dks, xb, A, NULL, &bits0);
    for (int r = 0; r < 8; ++r) {
        x[r] = (const block_iq4_ks *) xb[r];
    }
    __m128i lut[2];
    lut[0] = _mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80));
    lut[1] = _mm_add_epi8(lut[0], _mm_set1_epi8(4));
    const __m128i m4b = _mm_set1_epi8(0x0f);
    for (int s = 0; s < 8; ++s) {
        for (int q = 0; q < 2; ++q) {
            __m256i v[4];
            for (int k = 0; k < 4; ++k) {
                const __m128i l = lut[x[4 * q + k]->scales[s] & 1];
                const __m128i b = _mm_loadu_si128((const __m128i *) (x[4 * q + k]->qs + 16 * s));
                v[k] = MM256_SET_M128I(_mm_shuffle_epi8(l, _mm_and_si128(_mm_srli_epi16(b, 4), m4b)),
                                       _mm_shuffle_epi8(l, _mm_and_si128(b, m4b)));
            }
            mc_transpose_store_quad_avx2(A->u + s * 8, q, v[0], v[1], v[2], v[3]);
        }
    }
}

// the transposed pack (see mc_kq_pack_a8_iq4_xs_t): lane r of a stored register is 4 codes of row r, so the 4 of the
// second table is one byte add with the row's lanes set
static inline void mc_kq_pack_a8_iq4_ks_t(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, const float * GGML_RESTRICT dks, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * xb[8];
    const uint8_t * qs[8];
    __m256i sh[8];
    uint64_t bits0;
    const int uniform = mc_kq_ks_head(src0_base, nb01, r0, n_rows, ib, sizeof(block_iq4_ks), 4, 1, dks, xb, A, sh, &bits0);
    for (int r = 0; r < 8; ++r) {
        qs[r] = xb[r] + offsetof(block_iq4_ks, qs);
    }
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80)));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    if (uniform) {
        // the 8 rows agree on the table of every sub-block: the table is picked, nothing is added
        MC_ALIGN32 __m256i luts[2];
        luts[0] = lut;
        luts[1] = _mm256_add_epi8(lut, _mm256_set1_epi8(4));
        for (int s = 0; s < 8; ++s) {
            const __m256i L = luts[(bits0 >> (8 * s)) & 1];
            __m256i g[4];
            mc_kq_transpose8x4(qs, 16 * s, g);
            __m256i * u = A->u + 8 * s;
            for (int i = 0; i < 4; ++i) {
                _mm256_storeu_si256(u + i,     _mm256_shuffle_epi8(L, _mm256_and_si256(g[i], m4b)));
                _mm256_storeu_si256(u + 4 + i, _mm256_shuffle_epi8(L, _mm256_and_si256(_mm256_srli_epi16(g[i], 4), m4b)));
            }
        }
        return;
    }
    for (int s = 0; s < 8; ++s) {
        __m256i g[4];
        mc_kq_transpose8x4(qs, 16 * s, g);
        __m256i * u = A->u + 8 * s;
        for (int i = 0; i < 4; ++i) {
            _mm256_storeu_si256(u + i,     _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(g[i], m4b)), sh[s]));
            _mm256_storeu_si256(u + 4 + i, _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(g[i], 4), m4b)), sh[s]));
        }
    }
}

// iq5_ks: the head of iq4_ks (second table = first + 2) and the code layout of q5_K, read transposed (lane r of a
// register = 4 codes of row r, see mc_kq_pack_a8_q45_K_t). A code goes through two 16-entry tables biased by 128, picked
// by its 5th bit (mc_ik_lut5, no vpblendvb). At most 123 + 2 + 128 = 253.
static inline void mc_kq_pack_a8_iq5_ks(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, const float * GGML_RESTRICT dks, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * xb[8];
    const uint8_t * qs[8];
    const uint8_t * qh[8];
    __m256i sh[8];
    uint64_t bits0;
    const int uniform = mc_kq_ks_head(src0_base, nb01, r0, n_rows, ib, sizeof(block_iq5_ks), 2, 1, dks, xb, A, sh, &bits0);
    for (int r = 0; r < 8; ++r) {
        qs[r] = xb[r] + offsetof(block_iq5_ks, qs);
        qh[r] = xb[r] + offsetof(block_iq5_ks, qh);
    }
    const __m128i b128 = _mm_set1_epi8((char) 0x80);
    MC_ALIGN32 __m256i T0[2], T1[2];
    T0[0] = _mm256_broadcastsi128_si256(_mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq5nl), b128));
    T1[0] = _mm256_broadcastsi128_si256(_mm_xor_si128(_mm_loadu_si128((const __m128i *) (kvalues_iq5nl + 16)), b128));
    T0[1] = _mm256_add_epi8(T0[0], _mm256_set1_epi8(2));
    T1[1] = _mm256_add_epi8(T1[0], _mm256_set1_epi8(2));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i zero = _mm256_setzero_si256();
    // h[i] lane r = dword i of the qh of row r
    __m256i h[8];
    mc_kq_transpose8x4(qh, 0,  h);
    mc_kq_transpose8x4(qh, 16, h + 4);
    for (int j = 0; j < 4; ++j) {
        __m256i g[8];
        mc_kq_transpose8x4(qs, 32 * j,      g);
        mc_kq_transpose8x4(qs, 32 * j + 16, g + 4);
        __m256i * ul = A->u + (2 * j + 0) * 8;
        __m256i * uh = A->u + (2 * j + 1) * 8;
        // rows that agree on the tables of the block: the tables are picked and nothing is added
        const int tl = uniform ? (int) ((bits0 >> (16 * j)) & 1) : 0, tu = uniform ? (int) ((bits0 >> (16 * j + 8)) & 1) : 0;
        const __m256i sl = uniform ? zero : sh[2 * j], su = uniform ? zero : sh[2 * j + 1];
        for (int i = 0; i < 8; ++i) {
            const __m256i l = _mm256_and_si256(g[i], m4b);
            const __m256i v = _mm256_and_si256(_mm256_srli_epi16(g[i], 4), m4b);
            // bit 2j of a qh byte is the 5th bit of the low code, bit 2j+1 of the high code
            __m256i cl = mc_ik_lut5(T0[tl], T1[tl], l, _mm256_slli_epi16(h[i], 7 - 2 * j));
            __m256i cu = mc_ik_lut5(T0[tu], T1[tu], v, _mm256_slli_epi16(h[i], 6 - 2 * j));
            if (!uniform) {
                cl = _mm256_add_epi8(cl, sl);
                cu = _mm256_add_epi8(cu, su);
            }
            _mm256_storeu_si256(ul + i, cl);
            _mm256_storeu_si256(uh + i, cu);
        }
    }
}

// iq4_k: the codes of iq4_ks; 16 sub-blocks of 16 weights (registers 0..3 and 4..7 of a 32-group), each with a 6-bit
// scale and a bit of extra for the value table. sh[t]: 4 in the bytes of the rows whose sub-block t uses the second table
static inline __attribute__((always_inline)) void mc_kq_iq4_k_head(const char * GGML_RESTRICT src0_base, size_t nb01,
        int64_t r0, int n_rows, int ib, const block_iq4_k ** GGML_RESTRICT x, mc_kq_a8_t * GGML_RESTRICT A,
        __m256i * GGML_RESTRICT sh) {
    MC_ALIGN32 float dd[8];
    int32_t ex[8], hh[8], l0[8], l1[8];
    for (int r = 0; r < 8; ++r) {
        x[r] = (const block_iq4_k *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        dd[r] = GGML_CPU_FP16_TO_FP32(x[r]->d);
        ex[r] = x[r]->extra;
        memcpy(&hh[r], x[r]->scales_h, 4);
        memcpy(&l0[r], x[r]->scales_l, 4);
        memcpy(&l1[r], x[r]->scales_l + 4, 4);
    }
    const __m256i E  = _mm256_loadu_si256((const __m256i *) ex);
    const __m256i H  = _mm256_loadu_si256((const __m256i *) hh);
    const __m256i L0 = _mm256_loadu_si256((const __m256i *) l0);
    const __m256i L1 = _mm256_loadu_si256((const __m256i *) l1);
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i m15 = _mm256_set1_epi32(15), m48 = _mm256_set1_epi32(48), b32 = _mm256_set1_epi32(32), one = _mm256_set1_epi32(1);
    const __m256i four = _mm256_set1_epi8(4);
    for (int t = 0; t < 16; ++t) {
        const __m256i lo = _mm256_and_si256(_mm256_srli_epi32(t < 8 ? L0 : L1, 4 * (t & 7)), m15);
        const __m256i hi = _mm256_and_si256(_mm256_slli_epi32(_mm256_srli_epi32(H, 2 * t), 4), m48);
        A->sc[t] = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_sub_epi32(_mm256_or_si256(lo, hi), b32), valid));
        sh[t]    = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_srli_epi32(E, t), one), one), four);
    }
    A->d = _mm256_loadu_ps(dd);
}

static inline void mc_kq_pack_a8_iq4_k(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const block_iq4_k * x[8];
    __m256i sh[16];
    mc_kq_iq4_k_head(src0_base, nb01, r0, n_rows, ib, x, A, sh);
    __m128i lut[2];
    lut[0] = _mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80));
    lut[1] = _mm_add_epi8(lut[0], _mm_set1_epi8(4));
    const __m128i m4b = _mm_set1_epi8(0x0f);
    for (int s = 0; s < 8; ++s) {
        for (int q = 0; q < 2; ++q) {
            __m256i v[4];
            for (int k = 0; k < 4; ++k) {
                const uint32_t e = (uint32_t) x[4 * q + k]->extra >> (2 * s);
                const __m128i b = _mm_loadu_si128((const __m128i *) (x[4 * q + k]->qs + 16 * s));
                v[k] = MM256_SET_M128I(_mm_shuffle_epi8(lut[(e >> 1) & 1], _mm_and_si128(_mm_srli_epi16(b, 4), m4b)),
                                       _mm_shuffle_epi8(lut[e & 1], _mm_and_si128(b, m4b)));
            }
            mc_transpose_store_quad_avx2(A->u + s * 8, q, v[0], v[1], v[2], v[3]);
        }
    }
}

static inline void mc_kq_pack_a8_iq4_k_t(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const block_iq4_k * x[8];
    const uint8_t * qs[8];
    __m256i sh[16];
    mc_kq_iq4_k_head(src0_base, nb01, r0, n_rows, ib, x, A, sh);
    for (int r = 0; r < 8; ++r) {
        qs[r] = x[r]->qs;
    }
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq4nl), _mm_set1_epi8((char) 0x80)));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    for (int s = 0; s < 8; ++s) {
        __m256i g[4];
        mc_kq_transpose8x4(qs, 16 * s, g);
        __m256i * u = A->u + 8 * s;
        for (int i = 0; i < 4; ++i) {
            _mm256_storeu_si256(u + i,     _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(g[i], m4b)), sh[2 * s]));
            _mm256_storeu_si256(u + 4 + i, _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(g[i], 4), m4b)), sh[2 * s + 1]));
        }
    }
}

// iq5_k: the head of iq4_k (16 sub-blocks of 16 weights, 6-bit scales, a bit of extra for the value table) and the codes
// of iq5_ks, read transposed. Rows that have the same extra (the same tables in the 16 sub-blocks): the tables are
// picked and nothing is added; otherwise 2 is added to the bytes of the rows and sub-blocks with the second table.
static inline void mc_kq_pack_a8_iq5_k(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * qs[8];
    const uint8_t * qh[8];
    __m256i sh[16];
    MC_ALIGN32 float dd[8];
    int32_t ex[8], hh[8], l0[8], l1[8];
    for (int r = 0; r < 8; ++r) {
        const block_iq5_k * x = (const block_iq5_k *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        dd[r] = GGML_CPU_FP16_TO_FP32(x->d);
        ex[r] = x->extra;
        memcpy(&hh[r], x->scales_h, 4);
        memcpy(&l0[r], x->scales_l, 4);
        memcpy(&l1[r], x->scales_l + 4, 4);
        qs[r] = x->qs;
        qh[r] = x->qh;
    }
    const __m256i E  = _mm256_loadu_si256((const __m256i *) ex);
    const __m256i H  = _mm256_loadu_si256((const __m256i *) hh);
    const __m256i L0 = _mm256_loadu_si256((const __m256i *) l0);
    const __m256i L1 = _mm256_loadu_si256((const __m256i *) l1);
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i m15 = _mm256_set1_epi32(15), m48 = _mm256_set1_epi32(48), b32 = _mm256_set1_epi32(32), one = _mm256_set1_epi32(1);
    const __m256i two = _mm256_set1_epi8(2);
    const int uniform = _mm256_movemask_epi8(_mm256_cmpeq_epi32(E, _mm256_broadcastd_epi32(_mm256_castsi256_si128(E)))) == -1;
    for (int t = 0; t < 16; ++t) {
        const __m256i lo = _mm256_and_si256(_mm256_srli_epi32(t < 8 ? L0 : L1, 4 * (t & 7)), m15);
        const __m256i hi = _mm256_and_si256(_mm256_slli_epi32(_mm256_srli_epi32(H, 2 * t), 4), m48);
        A->sc[t] = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_sub_epi32(_mm256_or_si256(lo, hi), b32), valid));
        sh[t]    = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_srli_epi32(E, t), one), one), two);
    }
    A->d = _mm256_loadu_ps(dd);
    const __m128i b128 = _mm_set1_epi8((char) 0x80);
    MC_ALIGN32 __m256i T0[2], T1[2];
    T0[0] = _mm256_broadcastsi128_si256(_mm_xor_si128(_mm_loadu_si128((const __m128i *) kvalues_iq5nl), b128));
    T1[0] = _mm256_broadcastsi128_si256(_mm_xor_si128(_mm_loadu_si128((const __m128i *) (kvalues_iq5nl + 16)), b128));
    T0[1] = _mm256_add_epi8(T0[0], two);
    T1[1] = _mm256_add_epi8(T1[0], two);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const uint32_t e0 = (uint32_t) ex[0];
    __m256i h[8];
    mc_kq_transpose8x4(qh, 0,  h);
    mc_kq_transpose8x4(qh, 16, h + 4);
    for (int j = 0; j < 4; ++j) {
        __m256i g[8];
        mc_kq_transpose8x4(qs, 32 * j,      g);
        mc_kq_transpose8x4(qs, 32 * j + 16, g + 4);
        __m256i * ul = A->u + (2 * j + 0) * 8;
        __m256i * uh = A->u + (2 * j + 1) * 8;
        for (int i = 0; i < 8; ++i) {
            const int tl = 4 * j + (i >> 2), tu = tl + 2;
            const int pl = uniform ? (int) ((e0 >> tl) & 1) : 0, pu = uniform ? (int) ((e0 >> tu) & 1) : 0;
            const __m256i l = _mm256_and_si256(g[i], m4b);
            const __m256i v = _mm256_and_si256(_mm256_srli_epi16(g[i], 4), m4b);
            __m256i cl = mc_ik_lut5(T0[pl], T1[pl], l, _mm256_slli_epi16(h[i], 7 - 2 * j));
            __m256i cu = mc_ik_lut5(T0[pu], T1[pu], v, _mm256_slli_epi16(h[i], 6 - 2 * j));
            if (!uniform) {
                cl = _mm256_add_epi8(cl, sh[tl]);
                cu = _mm256_add_epi8(cu, sh[tu]);
            }
            _mm256_storeu_si256(ul + i, cl);
            _mm256_storeu_si256(uh + i, cu);
        }
    }
}

// iq6_k: 16 sub-blocks of 16 weights with an int8 scale; 6-bit codes (a nibble of qs and two bits of qh) through four
// 16-entry tables (mc_ik_lut6), read transposed; bytes value + 128 (1 .. 250). Rows that have the same extra: the tables
// of the sub-block are picked and nothing is added; otherwise 1 is added to the bytes of the rows and sub-blocks with the
// second table.
static inline void mc_kq_pack_a8_iq6_k(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * qs[8];
    const uint8_t * qh[8];
    const uint8_t * sp[8];
    __m256i sh[16];
    MC_ALIGN32 float dd[8];
    int32_t ex[8];
    for (int r = 0; r < 8; ++r) {
        const block_iq6_k * x = (const block_iq6_k *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        dd[r] = GGML_CPU_FP16_TO_FP32(x->d);
        ex[r] = x->extra;
        sp[r] = (const uint8_t *) x->scales;
        qs[r] = x->qs;
        qh[r] = x->qh;
    }
    const __m256i E = _mm256_loadu_si256((const __m256i *) ex);
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i one32 = _mm256_set1_epi32(1), one = _mm256_set1_epi8(1);
    const int uniform = _mm256_movemask_epi8(_mm256_cmpeq_epi32(E, _mm256_broadcastd_epi32(_mm256_castsi256_si128(E)))) == -1;
    __m256i st[4];
    mc_kq_transpose8x4(sp, 0, st);
    for (int t = 0; t < 16; ++t) {
        // byte t % 4 of the lanes of st[t / 4], sign extended
        A->sc[t] = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srai_epi32(_mm256_slli_epi32(st[t >> 2], 24 - 8 * (t & 3)), 24), valid));
        sh[t]    = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_srli_epi32(E, t), one32), one32), one);
    }
    A->d = _mm256_loadu_ps(dd);
    const __m128i b128 = _mm_set1_epi8((char) 0x80);
    MC_ALIGN32 __m256i T[2][4];
    for (int k = 0; k < 4; ++k) {
        T[0][k] = _mm256_broadcastsi128_si256(_mm_xor_si128(_mm_loadu_si128((const __m128i *) (kvalues_iq6nl + 16 * k)), b128));
        T[1][k] = _mm256_add_epi8(T[0][k], one);
    }
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const uint32_t e0 = (uint32_t) ex[0];
    __m256i h[8];
    for (int j = 0; j < 4; ++j) {
        if ((j & 1) == 0) {
            mc_kq_transpose8x4(qh, 16 * j,      h);
            mc_kq_transpose8x4(qh, 16 * j + 16, h + 4);
        }
        const int sf = 4 * (j & 1);
        __m256i g[8];
        mc_kq_transpose8x4(qs, 32 * j,      g);
        mc_kq_transpose8x4(qs, 32 * j + 16, g + 4);
        __m256i * ul = A->u + (2 * j + 0) * 8;
        __m256i * uh = A->u + (2 * j + 1) * 8;
        for (int i = 0; i < 8; ++i) {
            const int tl = 4 * j + (i >> 2), tu = tl + 2;
            const int pl = uniform ? (int) ((e0 >> tl) & 1) : 0, pu = uniform ? (int) ((e0 >> tu) & 1) : 0;
            const __m256i l = _mm256_and_si256(g[i], m4b);
            const __m256i v = _mm256_and_si256(_mm256_srli_epi16(g[i], 4), m4b);
            __m256i cl = mc_ik_lut6(T[pl], l, _mm256_slli_epi16(h[i], 7 - sf), _mm256_slli_epi16(h[i], 6 - sf));
            __m256i cu = mc_ik_lut6(T[pu], v, _mm256_slli_epi16(h[i], 5 - sf), _mm256_slli_epi16(h[i], 4 - sf));
            if (!uniform) {
                cl = _mm256_add_epi8(cl, sh[tl]);
                cu = _mm256_add_epi8(cu, sh[tu]);
            }
            _mm256_storeu_si256(ul + i, cl);
            _mm256_storeu_si256(uh + i, cu);
        }
    }
}

// iq2_ks / iq2_k codes, read transposed (lane r of a register = 4 codes of row r). The two value tables of ik_llama.cpp
// (the values and the values + 5) are the 8 low bytes of one vpshufb register: the bit of the table is bit 2 of the
// index, so a row or a sub-block with the second table costs nothing more. Biased by 64: 33..86.
// tb[t]: 4 in the bytes of the rows whose sub-block t uses the second table; is16: t = 2s + (register >= 4), else t = s
static inline __attribute__((always_inline)) void mc_kq_iq2k_codes(const uint8_t * const * GGML_RESTRICT qs,
        const __m256i * GGML_RESTRICT tb, const int is16, mc_kq_a8_t * GGML_RESTRICT A) {
    const __m256i T  = _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_loadl_epi64((const __m128i *) kvalues_iq2nl), _mm_set1_epi8(64)));
    const __m256i m3 = _mm256_set1_epi8(3);
    for (int p = 0; p < 2; ++p) {
        __m256i g[8];
        mc_kq_transpose8x4(qs, 32 * p,      g);
        mc_kq_transpose8x4(qs, 32 * p + 16, g + 4);
        for (int f = 0; f < 4; ++f) {
            const int s = 4 * p + f;
            __m256i * u = A->u + 8 * s;
            for (int i = 0; i < 8; ++i) {
                const __m256i c = _mm256_and_si256(_mm256_srli_epi16(g[i], 2 * f), m3);
                const __m256i t = is16 ? tb[2 * s + (i >> 2)] : tb[s];
                _mm256_storeu_si256(u + i, _mm256_shuffle_epi8(T, _mm256_or_si256(c, t)));
            }
        }
    }
}

// iq2_ks: nb01 is the row size, with the 2 bytes of the f16 row scale in front of the blocks. dks: the scales of rows
// r0.. read ahead by the driver, or NULL
static inline void mc_kq_pack_a8_iq2_ks(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, const float * GGML_RESTRICT dks, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * qs[8];
    __m256i tb[8];
    MC_ALIGN32 float dd[8];
    int32_t ex[8], sl[8];
    for (int r = 0; r < 8; ++r) {
        const char * row = src0_base + (r0 + (r < n_rows ? r : 0)) * nb01;
        if (dks) {
            dd[r] = dks[r < n_rows ? r : 0];
        } else {
            ggml_half dh;
            memcpy(&dh, row, sizeof(dh));
            dd[r] = GGML_CPU_FP16_TO_FP32(dh);
        }
        const uint8_t * x = (const uint8_t *) row + sizeof(ggml_half) + (size_t) ib * sizeof(block_iq2_ks);
        uint16_t e;
        memcpy(&e, x + offsetof(block_iq2_ks, extra), sizeof(e));
        ex[r] = e;
        memcpy(&sl[r], x + offsetof(block_iq2_ks, scales), 4);
        qs[r] = x + offsetof(block_iq2_ks, qs);
    }
    const __m256i E = _mm256_loadu_si256((const __m256i *) ex);
    const __m256i S = _mm256_loadu_si256((const __m256i *) sl);
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i m15 = _mm256_set1_epi32(15), m16 = _mm256_set1_epi32(16), one = _mm256_set1_epi32(1);
    const __m256i four = _mm256_set1_epi8(4);
    for (int s = 0; s < 8; ++s) {
        const __m256i lo = _mm256_and_si256(_mm256_srli_epi32(S, 4 * s), m15);
        const __m256i hi = _mm256_and_si256(_mm256_slli_epi32(_mm256_srli_epi32(E, 8 + s), 4), m16);
        A->sc[s] = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_sub_epi32(_mm256_or_si256(lo, hi), m16), valid));
        tb[s]    = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_srli_epi32(E, s), one), one), four);
    }
    A->d = _mm256_loadu_ps(dd);
    mc_kq_iq2k_codes(qs, tb, 0, A);
}

// iq2_k: 16 sub-blocks of 16 weights (registers 0..3 and 4..7 of a 32-group), scale = nibble - 8
static inline void mc_kq_pack_a8_iq2_k(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * qs[8];
    __m256i tb[16];
    MC_ALIGN32 float dd[8];
    int32_t ex[8], l0[8], l1[8];
    for (int r = 0; r < 8; ++r) {
        const block_iq2_k * x = (const block_iq2_k *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        dd[r] = GGML_CPU_FP16_TO_FP32(x->d);
        ex[r] = x->extra;
        memcpy(&l0[r], x->scales, 4);
        memcpy(&l1[r], x->scales + 4, 4);
        qs[r] = x->qs;
    }
    const __m256i E  = _mm256_loadu_si256((const __m256i *) ex);
    const __m256i L0 = _mm256_loadu_si256((const __m256i *) l0);
    const __m256i L1 = _mm256_loadu_si256((const __m256i *) l1);
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i m15 = _mm256_set1_epi32(15), m8 = _mm256_set1_epi32(8), one = _mm256_set1_epi32(1);
    const __m256i four = _mm256_set1_epi8(4);
    for (int t = 0; t < 16; ++t) {
        const __m256i lo = _mm256_and_si256(_mm256_srli_epi32(t < 8 ? L0 : L1, 4 * (t & 7)), m15);
        A->sc[t] = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_sub_epi32(lo, m8), valid));
        tb[t]    = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_srli_epi32(E, t), one), one), four);
    }
    A->d = _mm256_loadu_ps(dd);
    mc_kq_iq2k_codes(qs, tb, 1, A);
}

// iq2_kl: 8 sub-blocks of 32 weights, a 5-bit code per pair of weights. Read transposed: a register of codes has 4
// pairs of each row; the first and the second value of the pairs come from two 5-bit lookups (mc_ik_lut5, bytes
// value + 64: 1 .. 111) and are interleaved into the two registers of the 8 weights. nb01 is the row size, with the 2
// bytes of the f16 row scale in front of the blocks. dks: the scales of rows r0.. read ahead by the driver, or NULL
static inline void mc_kq_pack_a8_iq2_kl(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, const float * GGML_RESTRICT dks, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * qs[8];
    const uint8_t * qh[8];
    MC_ALIGN32 float dd[8];
    int32_t hh[8], sl[8];
    for (int r = 0; r < 8; ++r) {
        const char * row = src0_base + (r0 + (r < n_rows ? r : 0)) * nb01;
        if (dks) {
            dd[r] = dks[r < n_rows ? r : 0];
        } else {
            ggml_half dh;
            memcpy(&dh, row, sizeof(dh));
            dd[r] = GGML_CPU_FP16_TO_FP32(dh);
        }
        const uint8_t * x = (const uint8_t *) row + sizeof(ggml_half) + (size_t) ib * sizeof(block_iq2_kl);
        uint16_t e;
        memcpy(&e, x + offsetof(block_iq2_kl, scales_h), sizeof(e));
        hh[r] = e;
        memcpy(&sl[r], x + offsetof(block_iq2_kl, scales_l), 4);
        qs[r] = x + offsetof(block_iq2_kl, qs);
        qh[r] = x + offsetof(block_iq2_kl, qh);
    }
    const __m256i H = _mm256_loadu_si256((const __m256i *) hh);
    const __m256i S = _mm256_loadu_si256((const __m256i *) sl);
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i m15 = _mm256_set1_epi32(15), m48 = _mm256_set1_epi32(48), b32 = _mm256_set1_epi32(32);
    for (int s = 0; s < 8; ++s) {
        const __m256i lo = _mm256_and_si256(_mm256_srli_epi32(S, 8 * (s & 3) + 4 * (s >> 2)), m15);
        const __m256i hi = _mm256_and_si256(_mm256_slli_epi32(_mm256_srli_epi32(H, 2 * s), 4), m48);
        A->sc[s] = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_sub_epi32(_mm256_or_si256(lo, hi), b32), valid));
    }
    A->d = _mm256_loadu_ps(dd);
    const __m128i b64 = _mm_set1_epi8(64);
    const __m256i F0 = _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_iq2kl), b64));
    const __m256i F1 = _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_loadu_si128((const __m128i *) (kvalues_iq2kl + 16)), b64));
    const __m256i S0 = _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_loadu_si128((const __m128i *) (kvalues_iq2kl + 32)), b64));
    const __m256i S1 = _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_loadu_si128((const __m128i *) (kvalues_iq2kl + 48)), b64));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    __m256i h[4];
    mc_kq_transpose8x4(qh, 0, h);
    for (int m = 0; m < 4; ++m) {
        __m256i g[4];
        mc_kq_transpose8x4(qs, 16 * m, g);
        for (int nib = 0; nib < 2; ++nib) {
            const int s = 2 * m + nib;
            __m256i * u = A->u + 8 * s;
            for (int i = 0; i < 4; ++i) {
                // the pairs 4i .. 4i + 3 of sub-block s: weights 8i .. 8i + 7, registers 2i and 2i + 1
                const __m256i n5 = _mm256_and_si256(nib ? _mm256_srli_epi16(g[i], 4) : g[i], m4b);
                const __m256i hb = _mm256_slli_epi16(h[i], 7 - s);
                const __m256i vF = mc_ik_lut5(F0, F1, n5, hb);
                const __m256i vS = mc_ik_lut5(S0, S1, n5, hb);
                const __m256 lo = _mm256_castsi256_ps(_mm256_unpacklo_epi8(vF, vS));   // rows 0, 1 (4, 5): 8 weights each
                const __m256 hi = _mm256_castsi256_ps(_mm256_unpackhi_epi8(vF, vS));   // rows 2, 3 (6, 7)
                _mm256_storeu_si256(u + 2 * i,     _mm256_castps_si256(_mm256_shuffle_ps(lo, hi, 0x88)));
                _mm256_storeu_si256(u + 2 * i + 1, _mm256_castps_si256(_mm256_shuffle_ps(lo, hi, 0xdd)));
            }
        }
    }
}

// the size of the row scale in front of the blocks of a row: 4 (f32), 2 (f16) or 0
static inline __attribute__((always_inline)) int mc_kq_row_scale_size(const int kind) {
    return kind == MC_KQ_IQ4_KS || kind == MC_KQ_IQ5_KS ? 4 : kind == MC_KQ_IQ3_KS || kind == MC_KQ_IQ2_KS || kind == MC_KQ_IQ2_KL ? 2 : 0;
}

// iq3_ks / iq3_k codes, read transposed (lane r of a register = 4 codes of row r). The value table of ik_llama.cpp has
// its two halves (the values and the values + 4) in one 16-byte register: the bit of the table is bit 3 of the index,
// so a row or a sub-block with the second table costs nothing more (no add, no second lookup). Biased by 64: 1..115.
// tb[t]: 8 in the bytes of the rows whose sub-block t uses the second table; is16: t = 2s + (register >= 4), else t = s
static inline __attribute__((always_inline)) void mc_kq_iq3k_codes(const uint8_t * const * GGML_RESTRICT qs,
        const uint8_t * const * GGML_RESTRICT qh, const __m256i * GGML_RESTRICT tb, const int is16, mc_kq_a8_t * GGML_RESTRICT A) {
    const __m256i T  = _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_loadu_si128((const __m128i *) kvalues_iq3nl), _mm_set1_epi8(64)));
    const __m256i m3 = _mm256_set1_epi8(3), m4 = _mm256_set1_epi8(4);
    __m256i h[8];
    mc_kq_transpose8x4(qh, 0,  h);
    mc_kq_transpose8x4(qh, 16, h + 4);
    for (int p = 0; p < 2; ++p) {
        __m256i g[8];
        mc_kq_transpose8x4(qs, 32 * p,      g);
        mc_kq_transpose8x4(qs, 32 * p + 16, g + 4);
        for (int f = 0; f < 4; ++f) {
            const int s = 4 * p + f;
            __m256i * u = A->u + 8 * s;
            for (int i = 0; i < 8; ++i) {
                const __m256i c  = _mm256_and_si256(_mm256_srli_epi16(g[i], 2 * f), m3);
                const __m256i hb = _mm256_and_si256(s >= 2 ? _mm256_srli_epi16(h[i], s - 2) : _mm256_slli_epi16(h[i], 2 - s), m4);
                const __m256i t  = is16 ? tb[2 * s + (i >> 2)] : tb[s];
                _mm256_storeu_si256(u + i, _mm256_shuffle_epi8(T, _mm256_or_si256(_mm256_or_si256(c, hb), t)));
            }
        }
    }
}

// iq3_ks: nb01 is the row size, with the 2 bytes of the f16 row scale in front of the blocks. dks: the scales of rows
// r0.. read ahead by the driver, or NULL
static inline void mc_kq_pack_a8_iq3_ks(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, const float * GGML_RESTRICT dks, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * qs[8];
    const uint8_t * qh[8];
    __m256i tb[8];
    MC_ALIGN32 float dd[8];
    int32_t ex[8], sl[8];
    for (int r = 0; r < 8; ++r) {
        const char * row = src0_base + (r0 + (r < n_rows ? r : 0)) * nb01;
        if (dks) {
            dd[r] = dks[r < n_rows ? r : 0];
        } else {
            ggml_half dh;
            memcpy(&dh, row, sizeof(dh));
            dd[r] = GGML_CPU_FP16_TO_FP32(dh);
        }
        const uint8_t * x = (const uint8_t *) row + sizeof(ggml_half) + (size_t) ib * sizeof(block_iq3_ks);
        uint16_t e;
        memcpy(&e, x + offsetof(block_iq3_ks, extra), sizeof(e));
        ex[r] = e;
        memcpy(&sl[r], x + offsetof(block_iq3_ks, scales), 4);
        qs[r] = x + offsetof(block_iq3_ks, qs);
        qh[r] = x + offsetof(block_iq3_ks, qh);
    }
    const __m256i E = _mm256_loadu_si256((const __m256i *) ex);
    const __m256i S = _mm256_loadu_si256((const __m256i *) sl);
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i m15 = _mm256_set1_epi32(15), m16 = _mm256_set1_epi32(16), one = _mm256_set1_epi32(1);
    const __m256i eight = _mm256_set1_epi8(8);
    for (int s = 0; s < 8; ++s) {
        const __m256i lo = _mm256_and_si256(_mm256_srli_epi32(S, 8 * (s & 3) + 4 * (s >> 2)), m15);
        const __m256i hi = _mm256_and_si256(_mm256_slli_epi32(_mm256_srli_epi32(E, s), 4), m16);
        A->sc[s] = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_sub_epi32(_mm256_or_si256(lo, hi), m16), valid));
        tb[s]    = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_srli_epi32(E, 8 + s), one), one), eight);
    }
    A->d = _mm256_loadu_ps(dd);
    mc_kq_iq3k_codes(qs, qh, tb, 0, A);
}

// iq3_k: 16 sub-blocks of 16 weights (registers 0..3 and 4..7 of a 32-group), scale +-(2 * nibble + 1)
static inline void mc_kq_pack_a8_iq3_k(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * qs[8];
    const uint8_t * qh[8];
    __m256i tb[16];
    MC_ALIGN32 float dd[8];
    int32_t ex[8], hh[8], l0[8], l1[8];
    for (int r = 0; r < 8; ++r) {
        const block_iq3_k * x = (const block_iq3_k *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        dd[r] = GGML_CPU_FP16_TO_FP32(x->d);
        ex[r] = x->extra;
        hh[r] = x->scales_h;
        memcpy(&l0[r], x->scales_l, 4);
        memcpy(&l1[r], x->scales_l + 4, 4);
        qs[r] = x->qs;
        qh[r] = x->qh;
    }
    const __m256i E  = _mm256_loadu_si256((const __m256i *) ex);
    const __m256i H  = _mm256_loadu_si256((const __m256i *) hh);
    const __m256i L0 = _mm256_loadu_si256((const __m256i *) l0);
    const __m256i L1 = _mm256_loadu_si256((const __m256i *) l1);
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i m15 = _mm256_set1_epi32(15), one = _mm256_set1_epi32(1);
    const __m256i eight = _mm256_set1_epi8(8);
    for (int t = 0; t < 16; ++t) {
        const __m256i lo  = _mm256_and_si256(_mm256_srli_epi32(t < 8 ? L0 : L1, 4 * (t & 7)), m15);
        const __m256i mag = _mm256_add_epi32(_mm256_slli_epi32(lo, 1), one);
        const __m256i neg = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_srli_epi32(H, t), one), one);
        A->sc[t] = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_sub_epi32(_mm256_xor_si256(mag, neg), neg), valid));
        tb[t]    = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_srli_epi32(E, t), one), one), eight);
    }
    A->d = _mm256_loadu_ps(dd);
    mc_kq_iq3k_codes(qs, qh, tb, 1, A);
}

// q3_K: 32 wide group s takes its low 2 bits from bits 2(s & 3) of qs[32(s >> 2) ..] and its high bit from bit s of
// hmask; codes q3l + 4 * hbit (0..7, value + 4); 16 signed scales of 16 wide sub-blocks
static inline void mc_kq_pack_a8_q3_K(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    static const uint32_t kmask1 = 0x03030303;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    const block_q3_K * x[8];
    MC_ALIGN32 int32_t sc[16][8];
    MC_ALIGN32 float   dd[8];
    for (int r = 0; r < 8; ++r) {
        x[r] = (const block_q3_K *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        uint32_t aux[4];
        memcpy(aux, x[r]->scales, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const uint8_t * s8 = (const uint8_t *) aux;
        for (int s = 0; s < 16; ++s) {
            sc[s][r] = r < n_rows ? (int32_t) s8[s] - 32 : 0;
        }
        dd[r] = GGML_CPU_FP16_TO_FP32(x[r]->d);
    }
    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i one = _mm256_set1_epi8(1);
    for (int q = 0; q < 2; ++q) {
        __m256i hm[4];
        for (int k = 0; k < 4; ++k) {
            hm[k] = _mm256_loadu_si256((const __m256i *) x[4 * q + k]->hmask);
        }
        for (int j = 0; j < 2; ++j) {
            __m256i b[4];
            for (int k = 0; k < 4; ++k) {
                b[k] = _mm256_loadu_si256((const __m256i *) (x[4 * q + k]->qs + 32 * j));
            }
            for (int l = 0; l < 4; ++l) {
                const int s = 4 * j + l;
                __m256i v[4];
                for (int k = 0; k < 4; ++k) {
                    const __m256i lo = _mm256_and_si256(_mm256_srli_epi16(b[k], 2 * l), m3);
                    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(hm[k], s), one);
                    v[k] = _mm256_or_si256(lo, _mm256_slli_epi16(hi, 2));
                }
                mc_transpose_store_quad_avx2(A->u + s * 8, q, v[0], v[1], v[2], v[3]);
            }
        }
    }
    for (int s = 0; s < 16; ++s) {
        A->si[s] = _mm256_and_si256(_mm256_loadu_si256((const __m256i *) sc[s]), _mm256_set1_epi32(0xffff));
    }
    A->d = _mm256_loadu_ps(dd);
}

// q2_K: 32 wide group s = bits 2(s & 3) of qs[32(s >> 2) ..], codes 0..3; scales[t]: scale (low nibble) and min
// (high nibble) of 16 wide sub-block t
static inline void mc_kq_pack_a8_q2_K(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const block_q2_K * x[8];
    MC_ALIGN32 int32_t sc[16][8];
    MC_ALIGN32 int32_t mp[8][8];
    MC_ALIGN32 float   dd[8];
    MC_ALIGN32 float   dm[8];
    for (int r = 0; r < 8; ++r) {
        x[r] = (const block_q2_K *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        const uint8_t * sm = x[r]->scales;
        for (int s = 0; s < 16; ++s) {
            sc[s][r] = r < n_rows ? (int32_t) (sm[s] & 0xf) : 0;
        }
        for (int k = 0; k < 8; ++k) {
            mp[k][r] = r < n_rows ? (int32_t) ((uint32_t) (sm[2 * k] >> 4) | ((uint32_t) (sm[2 * k + 1] >> 4) << 16)) : 0;
        }
        dd[r] = GGML_CPU_FP16_TO_FP32(x[r]->d);
        dm[r] = GGML_CPU_FP16_TO_FP32(x[r]->dmin);
    }
    const __m256i m3 = _mm256_set1_epi8(3);
    for (int q = 0; q < 2; ++q) {
        for (int j = 0; j < 2; ++j) {
            __m256i b[4];
            for (int k = 0; k < 4; ++k) {
                b[k] = _mm256_loadu_si256((const __m256i *) (x[4 * q + k]->qs + 32 * j));
            }
            for (int l = 0; l < 4; ++l) {
                mc_transpose_store_quad_avx2(A->u + (4 * j + l) * 8, q,
                        _mm256_and_si256(_mm256_srli_epi16(b[0], 2 * l), m3), _mm256_and_si256(_mm256_srli_epi16(b[1], 2 * l), m3),
                        _mm256_and_si256(_mm256_srli_epi16(b[2], 2 * l), m3), _mm256_and_si256(_mm256_srli_epi16(b[3], 2 * l), m3));
            }
        }
    }
    for (int s = 0; s < 16; ++s) {
        A->si[s] = _mm256_loadu_si256((const __m256i *) sc[s]);
    }
    for (int k = 0; k < 8; ++k) {
        A->mn[k] = _mm256_loadu_si256((const __m256i *) mp[k]);
    }
    A->d    = _mm256_loadu_ps(dd);
    A->dmin = _mm256_loadu_ps(dm);
}

// Transposed q3_K / q2_K packs (MODCHIP_KQ_PACK_T, see above): the dwords of the 8 rows are transposed first (lane r =
// row r), then each stored register is one shift and mask of them: group s = 4j + l takes dword g of qs[32j..] >> 2l
// and, for q3_K, bit s of dword g of hmask moved to bit 2. The packed bytes, scales and mins are the same as the packs
// above, so results are bit-identical.
static inline void mc_kq_pack_a8_q3_K_t(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * hm[8];
    const uint8_t * qs[8];
    const uint8_t * tl[8];
    const block_q3_K * x[8];
    for (int r = 0; r < 8; ++r) {
        x[r]  = (const block_q3_K *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        hm[r] = x[r]->hmask;
        qs[r] = x[r]->qs;
        tl[r] = x[r]->qs + 60; // qs[60..63], scales[0..11]: the last 16 bytes before d
    }
    __m256i T[4];
    mc_kq_transpose8x4(tl, 0, T);
    const __m256i km1 = _mm256_set1_epi32(0x03030303), km2 = _mm256_set1_epi32(0x0f0f0f0f);
    const __m256i a0 = T[1], a1 = T[2], a2 = T[3];
    __m256i sw[4];
    sw[0] = _mm256_or_si256(_mm256_and_si256(a0, km2), _mm256_slli_epi32(_mm256_and_si256(a2, km1), 4));
    sw[1] = _mm256_or_si256(_mm256_and_si256(a1, km2), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(a2, 2), km1), 4));
    sw[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(a0, 4), km2), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(a2, 4), km1), 4));
    sw[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(a1, 4), km2), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(a2, 6), km1), 4));
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i mff = _mm256_set1_epi32(0xff), m32 = _mm256_set1_epi32(32);
    for (int t = 0; t < 16; ++t) {
        const __m256i v = _mm256_sub_epi32(_mm256_and_si256(_mm256_srli_epi32(sw[t >> 2], 8 * (t & 3)), mff), m32);
        A->si[t] = _mm256_and_si256(_mm256_and_si256(v, valid), _mm256_set1_epi32(0xffff));
    }
    const __m128i ph = _mm_set_epi16(
        (int16_t) x[7]->d, (int16_t) x[6]->d, (int16_t) x[5]->d, (int16_t) x[4]->d,
        (int16_t) x[3]->d, (int16_t) x[2]->d, (int16_t) x[1]->d, (int16_t) x[0]->d);
    A->d = _mm256_cvtph_ps(ph);
    __m256i H[8];
    mc_kq_transpose8x4(hm, 0,  H);
    mc_kq_transpose8x4(hm, 16, H + 4);
    const __m256i m3 = _mm256_set1_epi8(3), m4 = _mm256_set1_epi8(4);
    for (int j = 0; j < 2; ++j) {
        __m256i G[8];
        mc_kq_transpose8x4(qs, 32 * j,      G);
        mc_kq_transpose8x4(qs, 32 * j + 16, G + 4);
        for (int l = 0; l < 4; ++l) {
            const int s = 4 * j + l;
            __m256i * u = A->u + s * 8;
            for (int g = 0; g < 8; ++g) {
                const __m256i lo = _mm256_and_si256(_mm256_srli_epi32(G[g], 2 * l), m3);
                const __m256i hb = s >= 2 ? _mm256_srli_epi32(H[g], s - 2) : _mm256_slli_epi32(H[g], 2 - s);
                _mm256_storeu_si256(u + g, _mm256_or_si256(lo, _mm256_and_si256(hb, m4)));
            }
        }
    }
}

static inline void mc_kq_pack_a8_q2_K_t(const char * GGML_RESTRICT src0_base, size_t nb01, int64_t r0, int n_rows,
        int ib, mc_kq_a8_t * GGML_RESTRICT A) {
    const uint8_t * sm[8];
    const uint8_t * qs[8];
    const uint8_t * tl[8];
    for (int r = 0; r < 8; ++r) {
        const block_q2_K * x = (const block_q2_K *) (src0_base + (r0 + (r < n_rows ? r : 0)) * nb01) + ib;
        sm[r] = x->scales;
        qs[r] = x->qs;
        tl[r] = x->qs + 52; // qs[52..63], d, dmin: the last 16 bytes of the block
    }
    __m256i S[4], T[4];
    mc_kq_transpose8x4(sm, 0, S);
    mc_kq_transpose8x4(tl, 0, T);
    const __m256i valid = mc_kq_row_mask(n_rows);
    const __m256i m15 = _mm256_set1_epi32(0x0f), mff = _mm256_set1_epi32(0xff), mff16 = _mm256_set1_epi32(0x00ff0000);
    const __m256i k4 = _mm256_set1_epi32(0x0f0f0f0f);
    for (int t = 0; t < 16; ++t) {
        A->si[t] = _mm256_and_si256(_mm256_and_si256(_mm256_srli_epi32(S[t >> 2], 8 * (t & 3)), m15), valid);
    }
    for (int m = 0; m < 4; ++m) {
        // bytes: the 4 mins of sub-blocks 4m..4m+3
        const __m256i mi = _mm256_and_si256(_mm256_srli_epi32(S[m], 4), k4);
        A->mn[2 * m]     = _mm256_and_si256(_mm256_or_si256(_mm256_and_si256(mi, mff), _mm256_and_si256(_mm256_slli_epi32(mi, 8), mff16)), valid);
        A->mn[2 * m + 1] = _mm256_and_si256(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(mi, 16), mff), _mm256_and_si256(_mm256_srli_epi32(mi, 8), mff16)), valid);
    }
    A->d    = mc_kq_half_lo16_to_ps(T[3]);
    A->dmin = mc_kq_half_lo16_to_ps(_mm256_srli_epi32(T[3], 16));
    const __m256i m3 = _mm256_set1_epi8(3);
    for (int j = 0; j < 2; ++j) {
        __m256i G[8];
        mc_kq_transpose8x4(qs, 32 * j,      G);
        mc_kq_transpose8x4(qs, 32 * j + 16, G + 4);
        for (int l = 0; l < 4; ++l) {
            __m256i * u = A->u + (4 * j + l) * 8;
            for (int g = 0; g < 8; ++g) {
                _mm256_storeu_si256(u + g, _mm256_and_si256(_mm256_srli_epi32(G[g], 2 * l), m3));
            }
        }
    }
}

static inline __attribute__((always_inline)) void mc_kq_pack_a8_v(const int kind, const char * GGML_RESTRICT src0_base,
        size_t nb01, int64_t r0, int n_rows, int ib, const float * GGML_RESTRICT dks, mc_kq_a8_t * GGML_RESTRICT A) {
    if (mc_kq_pack_t_enabled() && (kind == MC_KQ_IQ4_XS || kind == MC_KQ_Q4_K || kind == MC_KQ_Q5_K)) {
        if (kind == MC_KQ_IQ4_XS) {
            mc_kq_pack_a8_iq4_xs_t(src0_base, nb01, r0, n_rows, ib, A);
        } else {
            mc_kq_pack_a8_q45_K_t(src0_base, nb01, r0, n_rows, ib, kind == MC_KQ_Q5_K, A);
        }
        return;
    }
    if (kind == MC_KQ_IQ5_KS) {
        mc_kq_pack_a8_iq5_ks(src0_base, nb01, r0, n_rows, ib, dks, A);
        return;
    }
    if (kind == MC_KQ_IQ5_K) {
        mc_kq_pack_a8_iq5_k(src0_base, nb01, r0, n_rows, ib, A);
        return;
    }
    if (kind == MC_KQ_IQ6_K) {
        mc_kq_pack_a8_iq6_k(src0_base, nb01, r0, n_rows, ib, A);
        return;
    }
    if (kind == MC_KQ_IQ2_KS) {
        mc_kq_pack_a8_iq2_ks(src0_base, nb01, r0, n_rows, ib, dks, A);
        return;
    }
    if (kind == MC_KQ_IQ2_K) {
        mc_kq_pack_a8_iq2_k(src0_base, nb01, r0, n_rows, ib, A);
        return;
    }
    if (kind == MC_KQ_IQ2_KL) {
        mc_kq_pack_a8_iq2_kl(src0_base, nb01, r0, n_rows, ib, dks, A);
        return;
    }
    if (kind == MC_KQ_IQ3_KS) {
        mc_kq_pack_a8_iq3_ks(src0_base, nb01, r0, n_rows, ib, dks, A);
        return;
    }
    if (kind == MC_KQ_IQ3_K) {
        mc_kq_pack_a8_iq3_k(src0_base, nb01, r0, n_rows, ib, A);
        return;
    }
    if (kind == MC_KQ_Q3_K) {
        if (mc_kq_pack_t_enabled()) {
            mc_kq_pack_a8_q3_K_t(src0_base, nb01, r0, n_rows, ib, A);
        } else {
            mc_kq_pack_a8_q3_K(src0_base, nb01, r0, n_rows, ib, A);
        }
        return;
    }
    if (kind == MC_KQ_Q2_K) {
        if (mc_kq_pack_t_enabled()) {
            mc_kq_pack_a8_q2_K_t(src0_base, nb01, r0, n_rows, ib, A);
        } else {
            mc_kq_pack_a8_q2_K(src0_base, nb01, r0, n_rows, ib, A);
        }
        return;
    }
    if (kind == MC_KQ_IQ4_K) {
        if (mc_kq_pack_t_enabled()) {
            mc_kq_pack_a8_iq4_k_t(src0_base, nb01, r0, n_rows, ib, A);
        } else {
            mc_kq_pack_a8_iq4_k(src0_base, nb01, r0, n_rows, ib, A);
        }
        return;
    }
    if (kind == MC_KQ_IQ4_KS) {
        if (mc_kq_pack_t_enabled()) {
            mc_kq_pack_a8_iq4_ks_t(src0_base, nb01, r0, n_rows, ib, dks, A);
        } else {
            mc_kq_pack_a8_iq4_ks(src0_base, nb01, r0, n_rows, ib, dks, A);
        }
        return;
    }
    if (kind == MC_KQ_IQ4_XS) {
        mc_kq_pack_a8_iq4_xs_v(src0_base, nb01, r0, n_rows, ib, A);
    } else if (kind == MC_KQ_IQ3_S) {
        mc_kq_pack_a8_iq3_s(src0_base, nb01, r0, n_rows, ib, A);
    } else if (kind == MC_KQ_IQ3_XXS) {
        mc_kq_pack_a8_iq3_xxs(src0_base, nb01, r0, n_rows, ib, A);
    } else if (kind == MC_KQ_IQ2_XXS) {
        mc_kq_pack_a8_iq2_xxs(src0_base, nb01, r0, n_rows, ib, A);
    } else if (kind == MC_KQ_IQ2_XS || kind == MC_KQ_IQ2_S) {
        mc_kq_pack_a8_iq2_xs_s(src0_base, nb01, r0, n_rows, ib, kind == MC_KQ_IQ2_S, A);
    } else if (kind == MC_KQ_IQ1_M) {
        mc_kq_pack_a8_iq1_m(src0_base, nb01, r0, n_rows, ib, A);
    } else if (kind == MC_KQ_Q6_K) {
        mc_kq_pack_a8_q6_K(src0_base, nb01, r0, n_rows, ib, A);
    } else {
        mc_kq_pack_a8_q45_K_v(src0_base, nb01, r0, n_rows, ib, kind == MC_KQ_Q5_K, A);
    }
}

// pairs of 8-row packs; a last group of 1-8 rows runs the 8x4 kernel on one pack
static inline __attribute__((always_inline)) void mc_gemm_panel_kq16(const int kind,
        int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    const int nb = n / QK_K;
    enum { JB = 64 };
    MC_ALIGN32 mc_kq_a8_t A0;
    MC_ALIGN32 mc_kq_a8_t A1;
    // row-scale formats: the scales of the rows of this call, read once
    enum { MC_KS_DMAX = 512 };
    float dks_buf[MC_KS_DMAX];
    const float * dks0 = NULL;
    if (mc_kq_row_scale_size(kind) != 0 && ir0_end - ir0_start <= MC_KS_DMAX) {
        for (int64_t r = ir0_start; r < ir0_end; ++r) {
            if (mc_kq_row_scale_size(kind) == 2) {
                ggml_half dh;
                memcpy(&dh, src0_base + r * nb01, sizeof(dh));
                dks_buf[r - ir0_start] = GGML_CPU_FP16_TO_FP32(dh);
            } else {
                memcpy(&dks_buf[r - ir0_start], src0_base + r * nb01, sizeof(float));
            }
        }
        dks0 = dks_buf;
    }
#define MC_KS_D(r) (dks0 ? dks0 + ((r) - ir0_start) : NULL)
    mc_kq_col_t    bc[JB];
    const int8_t * q8[JB];
    for (int j0 = 0; j0 < n_cols; j0 += JB) {
        const int j_cnt = (j0 + JB <= n_cols) ? JB : (n_cols - j0);
        for (int ib = 0; ib < nb; ++ib) {
            const int first_k = ib == 0;
            mc_kq_pack_cols(vy + j0, j_cnt, ib, kind, bc, q8);
            int64_t r0 = ir0_start;
            for (; ir0_end - r0 > 8; r0 += 16) {
                const int n1 = (r0 + 16 <= ir0_end) ? 8 : (int) (ir0_end - r0 - 8);
                mc_kq_pack_a8_v(kind, src0_base, nb01, r0, 8, ib, MC_KS_D(r0), &A0);
                mc_kq_pack_a8_v(kind, src0_base, nb01, r0 + 8, n1, ib, MC_KS_D(r0 + 8), &A1);
                int j = 0;
                for (; j + 2 < j_cnt; j += 3) {
                    mc_kq_run16x3(&A0, &A1, bc + j, q8 + j, dst_cols + j0 + j, r0, n1, first_k, kind);
                }
                for (; j + 1 < j_cnt; j += 2) {
                    mc_kq_run16x2(&A0, &A1, bc + j, q8 + j, dst_cols + j0 + j, r0, n1, first_k, kind);
                }
                for (; j < j_cnt; ++j) {
                    mc_kq_run1(&A0, bc + j, q8[j], dst_cols[j0 + j], r0, 8, first_k, kind);
                    mc_kq_run1(&A1, bc + j, q8[j], dst_cols[j0 + j], r0 + 8, n1, first_k, kind);
                }
            }
            if (r0 < ir0_end) {
                const int n_rows = (int) (ir0_end - r0);
                mc_kq_pack_a8_v(kind, src0_base, nb01, r0, n_rows, ib, MC_KS_D(r0), &A0);
                int j = 0;
                for (; j + 3 < j_cnt; j += 4) {
                    mc_kq_run4(&A0, bc + j, q8 + j, dst_cols + j0 + j, r0, n_rows, first_k, kind);
                }
                for (; j < j_cnt; ++j) {
                    mc_kq_run1(&A0, bc + j, q8[j], dst_cols[j0 + j], r0, n_rows, first_k, kind);
                }
            }
        }
    }
}
#undef MC_KS_D
#undef MC16_DOT
#undef MC16_SUB3
#undef MC16_SUB2

static inline __attribute__((always_inline)) void mc_gemm_panel_kq(const int kind,
        int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    if (ir0_start >= ir0_end || n_cols <= 0 || n <= 0) return;
    assert(n % QK_K == 0);
    if (mc_panel16_enabled()) {
        mc_gemm_panel_kq16(kind, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
        return;
    }
    const int nb = n / QK_K;
    enum { JB = 64 };
    MC_ALIGN32 mc_kq_a8_t A;
    mc_kq_col_t    bc[JB];
    const int8_t * q8[JB];
    for (int j0 = 0; j0 < n_cols; j0 += JB) {
        const int j_cnt = (j0 + JB <= n_cols) ? JB : (n_cols - j0);
        for (int ib = 0; ib < nb; ++ib) {
            const int first_k = ib == 0;
            mc_kq_pack_cols(vy + j0, j_cnt, ib, kind, bc, q8);
            for (int64_t r0 = ir0_start; r0 < ir0_end; r0 += 8) {
                const int n_rows = (r0 + 8 <= ir0_end) ? 8 : (int) (ir0_end - r0);
                if (kind == MC_KQ_IQ3_KS) {
                    mc_kq_pack_a8_iq3_ks(src0_base, nb01, r0, n_rows, ib, NULL, &A);
                } else if (kind == MC_KQ_IQ3_K) {
                    mc_kq_pack_a8_iq3_k(src0_base, nb01, r0, n_rows, ib, &A);
                } else if (kind == MC_KQ_Q3_K) {
                    if (mc_kq_pack_t_enabled()) {
                        mc_kq_pack_a8_q3_K_t(src0_base, nb01, r0, n_rows, ib, &A);
                    } else {
                        mc_kq_pack_a8_q3_K(src0_base, nb01, r0, n_rows, ib, &A);
                    }
                } else if (kind == MC_KQ_Q2_K) {
                    if (mc_kq_pack_t_enabled()) {
                        mc_kq_pack_a8_q2_K_t(src0_base, nb01, r0, n_rows, ib, &A);
                    } else {
                        mc_kq_pack_a8_q2_K(src0_base, nb01, r0, n_rows, ib, &A);
                    }
                } else if (kind == MC_KQ_IQ5_K) {
                    mc_kq_pack_a8_iq5_k(src0_base, nb01, r0, n_rows, ib, &A);
                } else if (kind == MC_KQ_IQ6_K) {
                    mc_kq_pack_a8_iq6_k(src0_base, nb01, r0, n_rows, ib, &A);
                } else if (kind == MC_KQ_IQ2_KS) {
                    mc_kq_pack_a8_iq2_ks(src0_base, nb01, r0, n_rows, ib, NULL, &A);
                } else if (kind == MC_KQ_IQ2_K) {
                    mc_kq_pack_a8_iq2_k(src0_base, nb01, r0, n_rows, ib, &A);
                } else if (kind == MC_KQ_IQ2_KL) {
                    mc_kq_pack_a8_iq2_kl(src0_base, nb01, r0, n_rows, ib, NULL, &A);
                } else if (kind == MC_KQ_IQ4_KS) {
                    mc_kq_pack_a8_iq4_ks(src0_base, nb01, r0, n_rows, ib, NULL, &A);
                } else if (kind == MC_KQ_IQ4_K) {
                    mc_kq_pack_a8_iq4_k(src0_base, nb01, r0, n_rows, ib, &A);
                } else if (kind == MC_KQ_IQ5_KS) {
                    mc_kq_pack_a8_iq5_ks(src0_base, nb01, r0, n_rows, ib, NULL, &A);
                } else if (kind == MC_KQ_IQ4_XS) {
                    mc_kq_pack_a8_iq4_xs(src0_base, nb01, r0, n_rows, ib, &A);
                } else if (kind == MC_KQ_IQ3_S) {
                    mc_kq_pack_a8_iq3_s(src0_base, nb01, r0, n_rows, ib, &A);
                } else if (kind == MC_KQ_IQ3_XXS) {
                    mc_kq_pack_a8_iq3_xxs(src0_base, nb01, r0, n_rows, ib, &A);
                } else if (kind == MC_KQ_IQ2_XXS) {
                    mc_kq_pack_a8_iq2_xxs(src0_base, nb01, r0, n_rows, ib, &A);
                } else if (kind == MC_KQ_IQ2_XS || kind == MC_KQ_IQ2_S) {
                    mc_kq_pack_a8_iq2_xs_s(src0_base, nb01, r0, n_rows, ib, kind == MC_KQ_IQ2_S, &A);
                } else if (kind == MC_KQ_IQ1_M) {
                    mc_kq_pack_a8_iq1_m(src0_base, nb01, r0, n_rows, ib, &A);
                } else if (kind == MC_KQ_Q6_K) {
                    mc_kq_pack_a8_q6_K(src0_base, nb01, r0, n_rows, ib, &A);
                } else {
                    mc_kq_pack_a8_q45_K(src0_base, nb01, r0, n_rows, ib, kind == MC_KQ_Q5_K, &A);
                }
                int j = 0;
                for (; j + 3 < j_cnt; j += 4) {
                    mc_kq_run4(&A, bc + j, q8 + j, dst_cols + j0 + j, r0, n_rows, first_k, kind);
                }
                for (; j < j_cnt; ++j) {
                    mc_kq_run1(&A, bc + j, q8[j], dst_cols[j0 + j], r0, n_rows, first_k, kind);
                }
            }
        }
    }
}

void ggml_gemm_panel_q3_K_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_Q3_K, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_q2_K_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_Q2_K, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_q4_K_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_Q4_K, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_q5_K_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_Q5_K, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq4_xs_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ4_XS, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq4_ks_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ4_KS, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq4_k_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ4_K, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq5_ks_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ5_KS, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq3_k_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ3_K, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq3_ks_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ3_KS, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq5_k_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ5_K, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq6_k_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ6_K, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq2_ks_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ2_KS, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq2_k_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ2_K, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq2_kl_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ2_KL, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_q6_K_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_Q6_K, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq3_s_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ3_S, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq3_xxs_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ3_XXS, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq2_xxs_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ2_XXS, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq2_xs_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ2_XS, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq2_s_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ2_S, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
void ggml_gemm_panel_iq1_m_q8_K(int n, int64_t ir0_start, int64_t ir0_end, const char * GGML_RESTRICT src0_base, size_t nb01,
        const void * const * GGML_RESTRICT vy, float * const * GGML_RESTRICT dst_cols, int n_cols) {
    mc_gemm_panel_kq(MC_KQ_IQ1_M, n, ir0_start, ir0_end, src0_base, nb01, vy, dst_cols, n_cols);
}
#endif // !__AVX512F__

#undef MC_ALIGN32

#elif defined(__AVX2__)
void ggml_vec_dot_iq4_nl_q8_0_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { ggml_vec_dot_iq4_nl_q8_0_1xK_avx2(n, s, vx, vy, 8); }
void ggml_vec_dot_iq4_nl_q8_0_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { ggml_vec_dot_iq4_nl_q8_0_1xK_avx2(n, s, vx, vy, 4); }
void ggml_vec_dot_iq4_nl_q8_0_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { ggml_vec_dot_iq4_nl_q8_0_1xK_avx2(n, s, vx, vy, 3); }
void ggml_vec_dot_iq4_nl_q8_0_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { ggml_vec_dot_iq4_nl_q8_0_1xK_avx2(n, s, vx, vy, 2); }
#else
void ggml_vec_dot_iq4_nl_q8_0_1x8(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { for (int k = 0; k < 8; ++k) ggml_vec_dot_iq4_nl_q8_0(n, &s[k], 0, vx, 0, vy[k], 0, 1); }
void ggml_vec_dot_iq4_nl_q8_0_1x4(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { for (int k = 0; k < 4; ++k) ggml_vec_dot_iq4_nl_q8_0(n, &s[k], 0, vx, 0, vy[k], 0, 1); }
void ggml_vec_dot_iq4_nl_q8_0_1x3(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { for (int k = 0; k < 3; ++k) ggml_vec_dot_iq4_nl_q8_0(n, &s[k], 0, vx, 0, vy[k], 0, 1); }
void ggml_vec_dot_iq4_nl_q8_0_1x2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * GGML_RESTRICT vy) { for (int k = 0; k < 2; ++k) ggml_vec_dot_iq4_nl_q8_0(n, &s[k], 0, vx, 0, vy[k], 0, 1); }
#endif
#endif
