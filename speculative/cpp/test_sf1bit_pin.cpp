// Standalone C++17 regression test for SF1BIT EOS/special-token pinning codec,
// vocab special-cluster collector (Nemotron/Qwen/GLM/Llama/DeepSeek/NONE),
// and Stage-2 candidate deduplication invariants.

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t kPinVer       = 0x51u;
constexpr int32_t  kMaxPinIds    = 8;
constexpr int32_t  kMaxPinLo     = 256;
constexpr int32_t  kMaxPinRange  = 256;
constexpr int32_t  kMaxPinTotal  = kMaxPinIds + kMaxPinLo + kMaxPinRange;
constexpr int32_t  kTokenNull    = -1;

struct MockVocab {
    bool                 has_vocab = true;
    int32_t              n_tok     = 0;
    int32_t              eos       = kTokenNull;
    int32_t              eot       = kTokenNull;
    int32_t              eom       = kTokenNull;
    std::vector<uint8_t> flags; // bit0=eog, bit1=control, bit2=user_defined, bit3=unused

    void init(int32_t n, int32_t eos_id, int32_t eot_id = kTokenNull, int32_t eom_id = kTokenNull) {
        has_vocab = true;
        n_tok = n;
        eos = eos_id;
        eot = eot_id;
        eom = eom_id;
        flags.assign((size_t) n, 0u);
        if (eos >= 0 && eos < n) flags[eos] |= 3u;
        if (eot >= 0 && eot < n) flags[eot] |= 3u;
        if (eom >= 0 && eom < n) flags[eom] |= 3u;
    }
    void mark_eog(int32_t id)     { if (id >= 0 && id < n_tok) flags[id] |= 1u; }
    void mark_ctrl(int32_t id)    { if (id >= 0 && id < n_tok) flags[id] |= 2u; }
    void mark_user(int32_t id)    { if (id >= 0 && id < n_tok) flags[id] |= 4u; }
    void mark_unused(int32_t id)  { if (id >= 0 && id < n_tok) flags[id] |= 8u; }

    bool is_eog(int32_t id) const          { return (flags[id] & 1u) != 0u; }
    bool is_control(int32_t id) const      { return (flags[id] & 2u) != 0u; }
    bool is_user_defined(int32_t id) const { return (flags[id] & 4u) != 0u; }
    bool is_unused(int32_t id) const       { return (flags[id] & 8u) != 0u; }
};

struct PinDecoded {
    int32_t lo_cnt  = 0;
    int32_t rng_beg = 0;
    int32_t rng_end = 0;
    int32_t n_ids   = 0;
    int32_t ids[kMaxPinIds] = { 0 };
};

// Mirrors src/llama-graph.cpp SF1BIT vocab-pinning collector exactly.
void build_pin_op_params(const MockVocab & vocab, int64_t w_ne1, int32_t op_params[16]) {
    std::memset(op_params, 0, 16 * sizeof(int32_t));
    const int32_t w_vocab = (int32_t) std::min<int64_t>(w_ne1, INT32_MAX);
    const bool has_vocab  = (vocab.has_vocab && vocab.n_tok > 0);
    const int32_t n_vocab = has_vocab ? std::min<int32_t>(vocab.n_tok, w_vocab) : w_vocab;

    int32_t lo_cnt  = std::min<int32_t>(has_vocab ? 64 : 256, n_vocab);
    int32_t rng_beg = 0;
    int32_t rng_len = 0;
    int32_t n_ids   = 0;
    int32_t pin_op[10] = { 0 };

    if (has_vocab) {
        std::vector<int32_t> eog_ids;
        auto push_unique = [](std::vector<int32_t> & v, int32_t id, int32_t lim) {
            if (id >= 0 && id < lim && std::find(v.begin(), v.end(), id) == v.end()) {
                v.push_back(id);
            }
        };
        push_unique(eog_ids, vocab.eos, n_vocab);
        push_unique(eog_ids, vocab.eot, n_vocab);
        push_unique(eog_ids, vocab.eom, n_vocab);

        std::vector<int32_t> hi_special;
        for (int32_t id = 0; id < n_vocab; ++id) {
            const bool is_eog = vocab.is_eog(id);
            if (is_eog) {
                push_unique(eog_ids, id, n_vocab);
            }
            const bool is_spec = is_eog ||
                ((vocab.is_control(id) || vocab.is_user_defined(id)) && !vocab.is_unused(id));
            if (!is_spec) {
                continue;
            }
            if (id < 256) {
                if (id + 1 > lo_cnt) {
                    lo_cnt = id + 1;
                }
            } else {
                hi_special.push_back(id);
            }
        }

        if (!hi_special.empty()) {
            int32_t anchor = -1;
            for (int32_t id : eog_ids) {
                if (id >= lo_cnt) {
                    anchor = id;
                    break;
                }
            }
            size_t best_i = 0;
            size_t best_cnt = 0;
            bool   best_has_anchor = false;
            size_t j = 0;
            for (size_t i = 0; i < hi_special.size(); ++i) {
                while (j < hi_special.size() && hi_special[j] - hi_special[i] < 256) {
                    ++j;
                }
                const size_t cnt = j - i;
                const bool has_anchor = (anchor >= 0 && hi_special[i] <= anchor && hi_special[j - 1] >= anchor);
                if ((has_anchor && !best_has_anchor) ||
                    (has_anchor == best_has_anchor && cnt > best_cnt)) {
                    best_has_anchor = has_anchor;
                    best_cnt = cnt;
                    best_i = i;
                }
            }
            if (best_cnt > 0) {
                const int32_t win_beg = hi_special[best_i];
                const int32_t win_end = hi_special[best_i + best_cnt - 1] + 1;
                rng_beg = win_beg;
                rng_len = std::min<int32_t>(256, win_end - win_beg);
            }
        }

        auto in_ranges = [&](int32_t id) {
            return id < lo_cnt || (rng_len > 0 && id >= rng_beg && id < rng_beg + rng_len);
        };
        for (int32_t id : eog_ids) {
            if (n_ids < 8 && !in_ranges(id)) {
                pin_op[n_ids++] = id;
            }
        }
        for (int32_t id : hi_special) {
            if (n_ids >= 8) break;
            if (!in_ranges(id)) {
                bool dup = false;
                for (int32_t k = 0; k < n_ids; ++k) {
                    if (pin_op[k] == id) { dup = true; break; }
                }
                if (!dup) {
                    pin_op[n_ids++] = id;
                }
            }
        }
    }

    pin_op[8] = rng_beg;
    pin_op[9] = (int32_t) ((kPinVer << 24) |
                           (((uint32_t) lo_cnt  & 0x3FFu) << 14) |
                           (((uint32_t) rng_len & 0x3FFu) << 4)  |
                           ((uint32_t)  n_ids   & 0xFu));
    for (int k = 0; k < 10; ++k) {
        op_params[4 + k] = pin_op[k];
    }
}

// Mirrors ggml/src/ggml-cpu/sf1bit_lmhead.h sf1bit_decode_pins() exactly.
PinDecoded decode_pin_op_params(const int32_t op_params[16], int64_t V) {
    PinDecoded out;
    if (V <= 0) return out;
    const uint32_t hdr = (uint32_t) op_params[13];
    const uint32_t ver = (hdr >> 24) & 0xFFu;
    if (ver != kPinVer) {
        out.lo_cnt = (V < kMaxPinLo) ? (int32_t) V : kMaxPinLo;
        return out;
    }
    int32_t n_ids   = (int32_t) (hdr & 0xFu);
    int32_t rng_len = (int32_t) ((hdr >> 4) & 0x3FFu);
    int32_t lo_cnt  = (int32_t) ((hdr >> 14) & 0x3FFu);
    if (n_ids > kMaxPinIds)      n_ids   = kMaxPinIds;
    if (rng_len > kMaxPinRange)  rng_len = kMaxPinRange;
    if (lo_cnt > kMaxPinLo)      lo_cnt  = kMaxPinLo;
    if ((int64_t) lo_cnt > V)    lo_cnt  = (int32_t) V;
    out.lo_cnt = lo_cnt;

    if (rng_len > 0) {
        int32_t rb = op_params[12];
        if (rb >= 0 && (int64_t) rb < V) {
            int64_t re = (int64_t) rb + (int64_t) rng_len;
            if (re > V) re = V;
            if (rb < lo_cnt) rb = lo_cnt;
            if ((int64_t) rb < re) {
                out.rng_beg = rb;
                out.rng_end = (int32_t) re;
            }
        }
    }
    for (int32_t k = 0; k < n_ids; ++k) {
        const int32_t id = op_params[4 + k];
        if (id < 0 || (int64_t) id >= V) continue;
        if (id < out.lo_cnt || (id >= out.rng_beg && id < out.rng_end)) continue;
        bool dup = false;
        for (int32_t j = 0; j < out.n_ids; ++j) {
            if (out.ids[j] == id) { dup = true; break; }
        }
        if (!dup) out.ids[out.n_ids++] = id;
    }
    return out;
}

bool is_pinned(const PinDecoded & p, int32_t id) {
    if (id < p.lo_cnt) return true;
    if (id >= p.rng_beg && id < p.rng_end) return true;
    for (int32_t k = 0; k < p.n_ids; ++k) {
        if (p.ids[k] == id) return true;
    }
    return false;
}

struct PinCacheKey {
    const MockVocab * vocab   = nullptr;
    int32_t           n_vocab = 0;
    int32_t           eos     = kTokenNull;
    int32_t           eot     = kTokenNull;
    int32_t           eom     = kTokenNull;
    int32_t           bos     = kTokenNull;
    bool operator==(const PinCacheKey & o) const {
        return vocab == o.vocab && n_vocab == o.n_vocab &&
               eos == o.eos && eot == o.eot && eom == o.eom && bos == o.bos;
    }
};

// Verify Step-3 dedup merge produces strictly unique Stage-2 IDs and preserves all top-K + pinned IDs.
std::vector<int32_t> merge_stage2(const std::vector<int32_t> & topk, const PinDecoded & pin) {
    std::vector<int32_t> out = topk;
    const int32_t rng_len = pin.rng_end - pin.rng_beg;
    const int32_t n_pin_total = pin.lo_cnt + rng_len + pin.n_ids;
    if (n_pin_total > 0) {
        uint64_t pin_seen[(kMaxPinTotal + 63) / 64] = { 0 };
        for (int32_t id : topk) {
            int32_t pidx = -1;
            if (id >= 0 && id < pin.lo_cnt) pidx = id;
            else if (id >= pin.rng_beg && id < pin.rng_end) pidx = pin.lo_cnt + (id - pin.rng_beg);
            else {
                for (int32_t k = 0; k < pin.n_ids; ++k) {
                    if (id == pin.ids[k]) { pidx = pin.lo_cnt + rng_len + k; break; }
                }
            }
            if (pidx >= 0) pin_seen[pidx >> 6] |= (1ULL << (pidx & 63));
        }
        for (int32_t v = 0; v < pin.lo_cnt; ++v) {
            if ((pin_seen[v >> 6] & (1ULL << (v & 63))) == 0ULL) out.push_back(v);
        }
        for (int32_t u = 0; u < rng_len; ++u) {
            const int32_t pidx = pin.lo_cnt + u;
            if ((pin_seen[pidx >> 6] & (1ULL << (pidx & 63))) == 0ULL) out.push_back(pin.rng_beg + u);
        }
        for (int32_t k = 0; k < pin.n_ids; ++k) {
            const int32_t pidx = pin.lo_cnt + rng_len + k;
            if ((pin_seen[pidx >> 6] & (1ULL << (pidx & 63))) == 0ULL) out.push_back(pin.ids[k]);
        }
    }
    std::vector<int32_t> sorted = out;
    std::sort(sorted.begin(), sorted.end());
    assert(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
    return out;
}

} // namespace

int main() {
    int32_t op[16];

    // 1. Nemotron-3.5-Super-VL-120B (131072 vocab, eos=11 <|im_end|>, <think>=12, </think>=13, VL specials 131000..131015)
    {
        MockVocab v;
        v.init(131072, 11, 2);
        for (int32_t id = 0; id < 24; ++id) v.mark_ctrl(id);
        for (int32_t id = 131000; id < 131016; ++id) v.mark_user(id);
        build_pin_op_params(v, 131072, op);
        PinDecoded p = decode_pin_op_params(op, 131072);
        assert(is_pinned(p, 11));
        assert(is_pinned(p, 2));
        assert(is_pinned(p, 12));
        assert(is_pinned(p, 13));
        assert(is_pinned(p, 131000));
        assert(is_pinned(p, 131015));
        assert(p.lo_cnt == 64);
        assert(p.rng_beg == 131000 && p.rng_end == 131016);
        auto merged = merge_stage2({11, 500, 1000, 131005}, p);
        assert(merged.size() == (size_t) (4 + (64 - 1) + (16 - 1)));
    }

    // 2. Qwen4-248K (248320 vocab, <|endoftext|>=248044, <|im_end|>=248046, <think>=248067, </think>=248068)
    {
        MockVocab v;
        v.init(248320, 248046, 248044);
        for (int32_t id = 248044; id <= 248080; ++id) v.mark_ctrl(id);
        build_pin_op_params(v, 248320, op);
        PinDecoded p = decode_pin_op_params(op, 248320);
        assert(is_pinned(p, 248044));
        assert(is_pinned(p, 248046));
        assert(is_pinned(p, 248067));
        assert(is_pinned(p, 248068));
        assert(p.rng_beg == 248044 && p.rng_end == 248081);
        assert(p.n_ids == 0);
        merge_stage2({248046, 100, 200}, p);
    }

    // 3. GLM-5.3-154K (154880 vocab, EOGs at 151329, 151336, 151338 + scattered EOG at 154820)
    {
        MockVocab v;
        v.init(154880, 151329, 151336, 151338);
        for (int32_t id = 151329; id <= 151360; ++id) v.mark_ctrl(id);
        v.mark_eog(154820);
        build_pin_op_params(v, 154880, op);
        PinDecoded p = decode_pin_op_params(op, 154880);
        assert(is_pinned(p, 151329));
        assert(is_pinned(p, 151336));
        assert(is_pinned(p, 151338));
        assert(is_pinned(p, 154820)); // scattered EOG rescued via op_params[4..11]!
        merge_stage2({154820, 151330, 5}, p);
    }

    // 4. Llama-3-128K (128256 vocab, specials 128000..128255 = full 256-token block)
    {
        MockVocab v;
        v.init(128256, 128001, 128009, 128008);
        for (int32_t id = 128000; id < 128256; ++id) v.mark_ctrl(id);
        build_pin_op_params(v, 128256, op);
        PinDecoded p = decode_pin_op_params(op, 128256);
        assert(p.rng_beg == 128000 && p.rng_end == 128256);
        assert(is_pinned(p, 128001) && is_pinned(p, 128009) && is_pinned(p, 128255));
        merge_stage2({128009, 42}, p);
    }

    // 5. DeepSeek-V4-129K (low 0..3 + high cluster 128798..128815 + unused filler ignored)
    {
        MockVocab v;
        v.init(129280, 1, 128801);
        for (int32_t id = 128798; id <= 128815; ++id) v.mark_ctrl(id);
        for (int32_t id = 128900; id < 129280; ++id) { v.mark_ctrl(id); v.mark_unused(id); }
        build_pin_op_params(v, 129280, op);
        PinDecoded p = decode_pin_op_params(op, 129280);
        assert(is_pinned(p, 1));
        assert(is_pinned(p, 128801));
        assert(p.rng_beg == 128798 && p.rng_end == 128816); // unused filler NOT pinned!
        merge_stage2({1, 128801}, p);
    }

    // 6. Synthetic LLAMA_VOCAB_TYPE_NONE model (must NOT crash, falls back cleanly to lo_cnt=256)
    {
        MockVocab v;
        v.has_vocab = false;
        v.n_tok = 0;
        build_pin_op_params(v, 131072, op);
        PinDecoded p = decode_pin_op_params(op, 131072);
        assert(p.lo_cnt == 256 && p.rng_beg == 0 && p.rng_end == 0 && p.n_ids == 0);
        assert(is_pinned(p, 11));
        merge_stage2({11, 5000}, p);
    }

    // 7. Legacy caller (op_params[13] == 0): must auto-pin [0, 256)
    {
        std::memset(op, 0, sizeof(op));
        PinDecoded p = decode_pin_op_params(op, 131072);
        assert(p.lo_cnt == 256 && is_pinned(p, 11) && !is_pinned(p, 256));
    }

    // 8. Negative top-k candidate guard (id < 0 must NOT underflow pin_seen bitmask under ASan/UBSan)
    //    and eom cache-key sensitivity (same vocab ptr/n_vocab/eos/eot/bos, different eom must miss cache).
    {
        MockVocab v;
        v.init(131072, 11, 2, 70000);
        build_pin_op_params(v, 131072, op);
        PinDecoded p = decode_pin_op_params(op, 131072);
        assert(is_pinned(p, 70000));
        auto merged = merge_stage2({-1, 11, 500}, p);
        assert(!merged.empty() && merged[0] == -1);

        PinCacheKey k1{&v, v.n_tok, v.eos, v.eot, 70000, 1};
        PinCacheKey k2{&v, v.n_tok, v.eos, v.eot, 70001, 1};
        assert(!(k1 == k2));
    }

    std::printf("test_sf1bit_pin: ALL 8 TOKENIZER, CACHE-KEY & STAGE-2 DEDUP TESTS PASSED!\n");
    return 0;
}
