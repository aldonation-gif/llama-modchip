#pragma once

// Overflow-proof, NaN-safe, strict-aliasing-clean symmetric 8-bit block codec (Q8_64: 66 bytes per 64 floats)
// for llama-modchip pairwise RPC AllReduce.
//
// Properties:
//  - 3.88x wire reduction vs F32 (66 bytes per 64 floats: IEEE FP16 scale + 64 symmetric int8 values).
//  - Symmetric rounding: both ranks overwrite their local vector with the decoded wire representation
//    before adding the peer's decoded wire representation -> bit-identical results across both ranks.
//  - Safe on all IEEE-754 corner cases: amax > FP16_MAX * 127 (caps scale at 65504.0f, never produces
//    0 * Inf = NaN), +/-Inf, NaN, -0.0f, and subnormals.
//  - Cross-OS deterministic rounding (clamped in float before std::lround and in long before int8_t).
//  - Zero reinterpret_cast type punning on uint8_t buffers (uses std::memcpy).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace modchip_rpc_wire {

static constexpr int64_t Q8_BLOCK_SIZE  = 64;
static constexpr size_t  Q8_BLOCK_BYTES = 2 + 64; // FP16 scale (2B) + 64 x int8_t
static constexpr float   Q8_MAX_FP16_SCALE = 65504.0f;

// Standalone IEEE-754 binary32 <-> binary16 converters (round-to-nearest-even, no external table init required)
inline uint16_t f32_to_f16_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7fffffffu;

    if (abs_bits >= 0x47800000u) {
        // Inf or NaN or overflow -> clamp finite overflow to max finite FP16 (0x7bff = 65504.0)
        if (abs_bits > 0x7f800000u) {
            return static_cast<uint16_t>(sign | 0x7e00u); // quiet NaN
        }
        return static_cast<uint16_t>(sign | 0x7bffu);
    }
    if (abs_bits < 0x38800000u) {
        // Subnormal or underflow to zero
        if (abs_bits < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const int shift = 126 - static_cast<int>(abs_bits >> 23);
        const uint32_t mant = (abs_bits & 0x007fffffu) | 0x00800000u;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t sticky_mask = round_bit - 1u;
        uint32_t frac = mant >> shift;
        if ((mant & round_bit) && ((mant & sticky_mask) || (frac & 1u))) {
            ++frac;
        }
        return static_cast<uint16_t>(sign | frac);
    }

    const uint32_t exp = ((abs_bits >> 23) - 112u) << 10;
    const uint32_t mant = abs_bits & 0x007fffffu;
    uint32_t frac = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (frac & 1u))) {
        ++frac;
        if (frac == 0x0400u) {
            frac = 0;
            if ((exp + 0x0400u) >= 0x7c00u) {
                return static_cast<uint16_t>(sign | 0x7bffu);
            }
            return static_cast<uint16_t>(sign | (exp + 0x0400u));
        }
    }
    return static_cast<uint16_t>(sign | exp | frac);
}

inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t out_bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            out_bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            out_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out_bits = sign | 0x7f800000u | (mant << 13);
    } else {
        out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &out_bits, sizeof(out));
    return out;
}

inline size_t q8_64_wire_bytes(int64_t ne) {
    if (ne <= 0) return 0;
    const size_t n_blocks = static_cast<size_t>((ne + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE);
    return n_blocks * Q8_BLOCK_BYTES;
}

// Packs `vals[0..ne)` into `out` (size >= q8_64_wire_bytes(ne)) and overwrites `vals` in place
// with the exact decoded wire values so both peers hold bit-identical rounded local vectors.
inline void q8_64_pack_inplace_round(float * vals, int64_t ne, uint8_t * out) {
    if (ne <= 0) return;
    const int64_t n_blocks = (ne + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t base = b * Q8_BLOCK_SIZE;
        const int64_t cnt  = std::min<int64_t>(Q8_BLOCK_SIZE, ne - base);

        float amax = 0.0f;
        bool has_pos_inf = false;
        bool has_neg_inf = false;
        for (int64_t i = 0; i < cnt; ++i) {
            const float v = vals[base + i];
            if (std::isfinite(v)) {
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            } else if (std::isinf(v)) {
                if (v > 0.0f) has_pos_inf = true;
                else has_neg_inf = true;
            }
        }
        if (has_pos_inf || has_neg_inf) {
            amax = Q8_MAX_FP16_SCALE * 127.0f;
        }

        // Cap scale strictly <= 65504.0f so FP16 scale NEVER overflows to +Inf (preventing 0 * Inf = NaN!)
        const float d_raw = std::min(amax / 127.0f, Q8_MAX_FP16_SCALE);
        const uint16_t d_f16 = f32_to_f16_bits(d_raw);
        float d = f16_bits_to_f32(d_f16);
        if (!std::isfinite(d) || d < 0.0f) {
            d = 0.0f;
        }
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;

        uint8_t * blk = out + static_cast<size_t>(b) * Q8_BLOCK_BYTES;
        std::memcpy(blk, &d_f16, sizeof(d_f16));

        for (int64_t i = 0; i < cnt; ++i) {
            const float v = vals[base + i];
            int8_t q = 0;
            if (std::isnan(v)) {
                q = 0;
            } else if (std::isinf(v)) {
                q = (v > 0.0f) ? static_cast<int8_t>(127) : static_cast<int8_t>(-127);
            } else if (inv_d > 0.0f) {
                float scaled = v * inv_d;
                if (!std::isfinite(scaled)) {
                    scaled = (v > 0.0f) ? 127.0f : -127.0f;
                }
                scaled = std::max(-127.0f, std::min(127.0f, scaled));
                long ql = std::lround(scaled);
                ql = std::max(-127L, std::min(127L, ql));
                q = static_cast<int8_t>(ql);
            }
            const uint8_t qb = static_cast<uint8_t>(q);
            blk[2 + static_cast<size_t>(i)] = qb;
            vals[base + i] = static_cast<float>(q) * d;
        }
        for (int64_t i = cnt; i < Q8_BLOCK_SIZE; ++i) {
            blk[2 + static_cast<size_t>(i)] = 0;
        }
    }
}

inline void q8_64_unpack_add(const uint8_t * in, float * dst, int64_t ne) {
    if (ne <= 0) return;
    const int64_t n_blocks = (ne + Q8_BLOCK_SIZE - 1) / Q8_BLOCK_SIZE;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t base = b * Q8_BLOCK_SIZE;
        const int64_t cnt  = std::min<int64_t>(Q8_BLOCK_SIZE, ne - base);
        const uint8_t * blk = in + static_cast<size_t>(b) * Q8_BLOCK_BYTES;

        uint16_t d_f16 = 0;
        std::memcpy(&d_f16, blk, sizeof(d_f16));
        float d = f16_bits_to_f32(d_f16);
        if (!std::isfinite(d)) {
            d = 0.0f;
        }

        for (int64_t i = 0; i < cnt; ++i) {
            const int8_t q = static_cast<int8_t>(blk[2 + static_cast<size_t>(i)]);
            dst[base + i] += static_cast<float>(q) * d;
        }
    }
}

} // namespace modchip_rpc_wire
