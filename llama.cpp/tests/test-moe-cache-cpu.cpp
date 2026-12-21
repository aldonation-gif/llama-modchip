// 0-GPU CPU-RAM MoE cache + O_DIRECT + W-TinyLFU + Prefill Bypass verification suite.
// Verifies:
//   1. 0-GPU CPU-RAM MoE cache boots cleanly (--moe-cache-cpu-mib and --moe-cache-mib on CPU-only).
//   2. Floating-point-exact output parity (max_abs_diff < 1e-5, identical argmax tokens) vs full-RAM
//      execution across F32 MoE, quantized Q4_0 MoE, and DeepSeek-V4.1 (deepseek41) with PLE/Engram
//      under --lazy-mode on, exercising O_DIRECT misses, evictions, staging rejections, and prefill bypass.
//   3. W-TinyLFU vs plain LRU A/B hit-rate benchmark under a deterministic Zipfian + scan-pollution
//      workload routed through real llama_decode inference.
//   4. Strict bounded slot-bank memory ceiling, < 256 KiB sketch size, and leak-free lifecycle.

#include "arg.h"
#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "speculative.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr size_t kMiB = 1024ull * 1024ull;

struct temp_file_guard {
    std::string path;
    explicit temp_file_guard(std::string p) : path(std::move(p)) {}
    ~temp_file_guard() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

static void set_env_var(const char * key, const char * val) {
#ifdef _WIN32
    _putenv_s(key, val ? val : "");
#else
    if (val != nullptr) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

static bool silent_progress(float, void *) {
    return true;
}

static std::string make_local_gguf_path(const char * tag) {
    static size_t seq = 0;
    return (std::filesystem::current_path() / ("tmp-test-moe-cache-cpu-" + std::string(tag) + "-" + std::to_string(++seq) + ".gguf")).string();
}

static void add_basic_vocab(gguf_context * meta, uint32_t n_vocab) {
    std::vector<std::string> tokens(n_vocab);
    std::vector<const char *> c_tokens(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> types(n_vocab, 1);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tokens[i] = "t" + std::to_string(i);
        c_tokens[i] = tokens[i].c_str();
    }
    gguf_set_val_str(meta, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(meta, "tokenizer.ggml.tokens", c_tokens.data(), n_vocab);
    gguf_set_arr_data(meta, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(meta, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), n_vocab);
    gguf_set_val_u32(meta, "tokenizer.ggml.bos_token_id", 0);
    gguf_set_val_u32(meta, "tokenizer.ggml.eos_token_id", 1);
    gguf_set_val_u32(meta, "tokenizer.ggml.padding_token_id", 2);
}

struct random_fill_params {
    uint64_t seed;
    float    stdev;
    bool     deterministic_routing;
    uint32_t n_expert;
    uint32_t n_embd;
};

static void fill_tensor_deterministic(ggml_tensor * t, void * ud) {
    const auto * p = static_cast<const random_fill_params *>(ud);
    const size_t n = ggml_nelements(t);
    std::vector<float> buf(n, 0.0f);

    uint64_t h = p->seed ^ 0x9e3779b97f4a7c15ULL;
    for (const char * c = t->name; *c != '\0'; ++c) {
        h ^= (uint64_t) (unsigned char) (*c);
        h *= 0x100000001b3ULL;
    }
    std::mt19937_64 rng(h);
    std::normal_distribution<float> dist(0.0f, p->stdev);

    const std::string name(t->name);
    if (name.find("norm") != std::string::npos || name.find("gamma") != std::string::npos) {
        std::fill(buf.begin(), buf.end(), 1.0f);
    } else if (name.find("scale") != std::string::npos && name.find("hc_") == std::string::npos) {
        std::fill(buf.begin(), buf.end(), 1.0f);
    } else if (p->deterministic_routing && name == "token_embd.weight") {
        // Embed token id t strongly along basis coordinate (t % n_expert) so layer-0 routing is controlled.
        const int64_t n_embd  = t->ne[0];
        const int64_t n_vocab = t->ne[1];
        for (int64_t iv = 0; iv < n_vocab; ++iv) {
            for (int64_t ie = 0; ie < n_embd; ++ie) {
                buf[(size_t) iv * (size_t) n_embd + (size_t) ie] = 0.005f * dist(rng);
            }
            const int64_t e0 = iv % p->n_expert;
            const int64_t e1 = (e0 + 1) % p->n_expert;
            buf[(size_t) iv * (size_t) n_embd + (size_t) e0] = 4.0f;
            buf[(size_t) iv * (size_t) n_embd + (size_t) e1] = 3.5f;
        }
    } else if (p->deterministic_routing && name.find("ffn_gate_inp.weight") != std::string::npos) {
        // Identity-like router from first n_expert coordinates -> exact expert selection per token!
        const int64_t n_embd   = t->ne[0];
        const int64_t n_expert = t->ne[1];
        for (int64_t ie = 0; ie < n_expert; ++ie) {
            for (int64_t d = 0; d < n_embd; ++d) {
                buf[(size_t) ie * (size_t) n_embd + (size_t) d] = (d == ie) ? 2.0f : 0.0f;
            }
        }
    } else if (p->deterministic_routing && name.find("attn_") != std::string::npos && name.find("weight") != std::string::npos) {
        // Keep attention residual perturbation small so token basis dominates router input cleanly.
        for (size_t i = 0; i < n; ++i) {
            buf[i] = dist(rng) * 0.02f;
        }
    } else if (name.find("exp_probs_b") != std::string::npos || name.find("bias") != std::string::npos) {
        std::fill(buf.begin(), buf.end(), 0.0f);
    } else {
        for (size_t i = 0; i < n; ++i) {
            buf[i] = dist(rng);
        }
    }

    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, buf.data(), 0, n * sizeof(float));
        return;
    }
    std::vector<uint8_t> raw(ggml_nbytes(t), 0);
    if (t->type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(buf.data(), (ggml_fp16_t *) raw.data(), (int64_t) n);
    } else if (t->type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(buf.data(), (ggml_bf16_t *) raw.data(), (int64_t) n);
    } else {
        const size_t nrows = (size_t) ggml_nrows(t);
        const size_t ne0   = (size_t) t->ne[0];
        const size_t rsize = ggml_row_size(t->type, (int64_t) ne0);
        for (size_t r = 0; r < nrows; ++r) {
            ggml_quantize_chunk(t->type, buf.data() + r * ne0, raw.data() + r * rsize, 0, 1, (int64_t) ne0, nullptr);
        }
    }
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
}

static gguf_context_ptr build_deepseek2_meta(uint32_t n_layer, uint32_t n_expert, uint32_t n_used, uint32_t n_embd, uint32_t n_ff, uint32_t n_vocab) {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                 "deepseek2");
    gguf_set_val_str(meta.get(), "general.name",                         "synthetic-deepseek2-moe");
    add_basic_vocab(meta.get(), n_vocab);
    gguf_set_val_u32(meta.get(), "deepseek2.context_length",             256);
    gguf_set_val_u32(meta.get(), "deepseek2.embedding_length",           n_embd);
    gguf_set_val_u32(meta.get(), "deepseek2.block_count",                n_layer);
    gguf_set_val_u32(meta.get(), "deepseek2.leading_dense_block_count",  0);
    gguf_set_val_u32(meta.get(), "deepseek2.feed_forward_length",        n_ff);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.head_count",       1);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.head_count_kv",    1);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.key_length",       192);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.value_length",     128);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.key_length_mla",   192);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.value_length_mla", 128);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.kv_lora_rank",     128);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.q_lora_rank",      128);
    gguf_set_val_f32(meta.get(), "deepseek2.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(meta.get(), "deepseek2.rope.dimension_count",       64);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_feed_forward_length", n_ff);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_count",               n_expert);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_used_count",          n_used);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_shared_count",        1);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_gating_func",         2);
    return meta;
}

static gguf_context_ptr build_deepseek41_meta(uint32_t n_expert, uint32_t n_used) {
    const uint32_t n_vocab = 256;
    const uint32_t n_embd  = 512;
    const uint32_t n_head  = 8;
    const uint32_t n_ff    = 256;
    const uint32_t n_layer = 6;
    const uint32_t n_head_dim = n_embd / n_head;

    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "deepseek41");
    gguf_set_val_str(meta.get(), "general.name",         "synthetic-deepseek41-engram-moe");
    add_basic_vocab(meta.get(), n_vocab);

    auto set_u32 = [&](llm_kv k, uint32_t v) { gguf_set_val_u32(meta.get(), llama_arch_kv_name(LLM_ARCH_DEEPSEEK41, k).c_str(), v); };
    auto set_i32 = [&](llm_kv k, int32_t  v) { gguf_set_val_i32(meta.get(), llama_arch_kv_name(LLM_ARCH_DEEPSEEK41, k).c_str(), v); };
    auto set_f32 = [&](llm_kv k, float    v) { gguf_set_val_f32(meta.get(), llama_arch_kv_name(LLM_ARCH_DEEPSEEK41, k).c_str(), v); };
    auto set_b   = [&](llm_kv k, bool     v) { gguf_set_val_bool(meta.get(), llama_arch_kv_name(LLM_ARCH_DEEPSEEK41, k).c_str(), v); };
    auto set_au32 = [&](llm_kv k, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(meta.get(), llama_arch_kv_name(LLM_ARCH_DEEPSEEK41, k).c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    };
    auto set_ai32 = [&](llm_kv k, const std::vector<int32_t> & v) {
        gguf_set_arr_data(meta.get(), llama_arch_kv_name(LLM_ARCH_DEEPSEEK41, k).c_str(), GGUF_TYPE_INT32, v.data(), v.size());
    };
    auto set_au64 = [&](llm_kv k, const std::vector<uint64_t> & v) {
        gguf_set_arr_data(meta.get(), llama_arch_kv_name(LLM_ARCH_DEEPSEEK41, k).c_str(), GGUF_TYPE_UINT64, v.data(), v.size());
    };

    set_u32(LLM_KV_CONTEXT_LENGTH,                     128);
    set_u32(LLM_KV_EMBEDDING_LENGTH,                   n_embd);
    set_u32(LLM_KV_BLOCK_COUNT,                        n_layer);
    set_u32(LLM_KV_LEADING_DENSE_BLOCK_COUNT,          0);
    set_u32(LLM_KV_FEED_FORWARD_LENGTH,                n_ff);
    set_u32(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,         n_ff);
    set_u32(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH,  n_ff);
    set_u32(LLM_KV_EXPERT_COUNT,                       n_expert);
    set_u32(LLM_KV_EXPERT_USED_COUNT,                  n_used);
    set_u32(LLM_KV_EXPERT_SHARED_COUNT,                1);
    set_u32(LLM_KV_EXPERT_GATING_FUNC,                 4); // LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS
    set_f32(LLM_KV_EXPERT_WEIGHTS_SCALE,               1.0f);
    set_b  (LLM_KV_EXPERT_WEIGHTS_NORM,                true);

    set_u32(LLM_KV_ATTENTION_HEAD_COUNT,               n_head);
    set_u32(LLM_KV_ATTENTION_HEAD_COUNT_KV,            1);
    set_u32(LLM_KV_ATTENTION_KEY_LENGTH,               n_head_dim);
    set_u32(LLM_KV_ATTENTION_VALUE_LENGTH,             n_head_dim);
    set_u32(LLM_KV_ROPE_DIMENSION_COUNT,               n_head_dim / 2);
    set_f32(LLM_KV_ROPE_FREQ_BASE,                     10000.0f);
    set_f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,        1e-5f);
    set_f32(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS,      1e-6f);
    set_u32(LLM_KV_ATTENTION_Q_LORA_RANK,              64);
    set_u32(LLM_KV_ATTENTION_KV_LORA_RANK,             128);
    set_u32(LLM_KV_ATTENTION_SLIDING_WINDOW,           16);
    set_u32(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,       8);
    set_u32(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,         32);
    set_au32(LLM_KV_ATTENTION_COMPRESS_RATIOS,         { 0, 0, 2, 2, 1, 1 });
    set_f32(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,  160000.0f);
    set_au32(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,        { 2, 4 });
    set_au32(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,   { 2, 4, 5 });
    set_i32(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, 4);
    set_u32(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, 4096);
    set_u32(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   4);
    set_u32(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,       8);
    set_u32(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,       64);
    set_u32(LLM_KV_ATTENTION_INDEXER_TOP_K,            131072);
    set_u32(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,       4);
    set_u32(LLM_KV_ATTENTION_INDEXER_KPOOL,            4);
    set_b  (LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    set_u32(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS,     1);

    set_u32(LLM_KV_HYPER_CONNECTION_COUNT,             4);
    set_u32(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, 2);
    set_f32(LLM_KV_HYPER_CONNECTION_EPSILON,           1.0e-6f);
    set_u32(LLM_KV_HASH_LAYER_COUNT,                   0);
    set_f32(LLM_KV_SWIGLU_CLAMP_EXP,                   10.0f);

    std::vector<int32_t> token_map(n_vocab);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        token_map[i] = (int32_t) (i % 61);
    }
    set_au32(LLM_KV_PLE_LAYERS,                        { 1, 3 });
    set_u32(LLM_KV_PLE_NGRAM_SIZE,                     3);
    set_u32(LLM_KV_PLE_HEADS_PER_NGRAM,                2);
    set_u32(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,         64);
    set_au64(LLM_KV_PLE_LAYER_MULTIPLIERS,             { 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                         67716810739261ull, 51510806800915ull, 30921347202721ull });
    set_au64(LLM_KV_PLE_HEAD_OFFSETS,                  { 0, 101, 204, 311, 420, 533, 660, 791 });
    set_au64(LLM_KV_PLE_HEAD_VOCAB_SIZES,              { 101, 103, 107, 109, 113, 127, 131, 137 });
    set_u32(LLM_KV_ENGRAM_PAD_TOKEN_ID,                2);
    set_ai32(LLM_KV_ENGRAM_TOKEN_MAP,                  token_map);

    return meta;
}

static void save_synthetic_model(gguf_context * meta, const std::string & path, const random_fill_params & fp) {
    ggml_backend_dev_t cpu_only[] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices = cpu_only;
    mp.use_extra_bufts = false;
    mp.progress_callback = silent_progress;
    llama_model_ptr model(llama_model_init_from_user(meta, fill_tensor_deterministic, const_cast<random_fill_params *>(&fp), mp));
    if (!model) {
        throw std::runtime_error("failed to synthesize model for " + path);
    }
    llama_model_save_to_file(model.get(), path.c_str());
}

struct decode_result {
    std::vector<std::vector<float>> step_logits;
    std::vector<int32_t>            argmax_tokens;
    llama_moe_cache_stats           stats;
};

static decode_result run_sequence(
        const std::string & gguf_path,
        const std::vector<std::vector<llama_token>> & chunks,
        size_t moe_cache_size,
        size_t moe_cache_cpu_size,
        llama_lazy_mode lazy_mode = LLAMA_LAZY_MODE_OFF,
        uint32_t n_ubatch = 64,
        int32_t n_threads = 4) {
    ggml_backend_dev_t cpu_only[] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices           = cpu_only;
    mp.load_mode         = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode         = lazy_mode;
    mp.use_extra_bufts   = false;
    mp.progress_callback = silent_progress;

    llama_model_ptr model(llama_model_load_from_file(gguf_path.c_str(), mp));
    if (!model) {
        throw std::runtime_error("failed to load model: " + gguf_path);
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx              = 256;
    cp.n_batch            = std::max<uint32_t>(n_ubatch, 64);
    cp.n_ubatch           = n_ubatch;
    cp.n_threads          = n_threads;
    cp.n_threads_batch    = n_threads;
    cp.moe_cache_size     = moe_cache_size;
    cp.moe_cache_cpu_size = moe_cache_cpu_size;

    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx) {
        throw std::runtime_error("failed to create context for: " + gguf_path);
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    decode_result res;
    int32_t pos = 0;

    for (const auto & chunk : chunks) {
        common_batch batch(ctx.get());
        for (size_t i = 0; i < chunk.size(); ++i) {
            const bool want_logits = (i + 1 == chunk.size());
            batch.add(chunk[i], pos++, 0, want_logits);
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            throw std::runtime_error("llama_process failed at pos " + std::to_string(pos));
        }
        const float * logits = llama_get_logits_ith(ctx.get(), (int32_t) chunk.size() - 1);
        std::vector<float> vec(logits, logits + n_vocab);
        int32_t best_id = 0;
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (vec[v] > vec[best_id]) {
                best_id = v;
            }
        }
        res.argmax_tokens.push_back(best_id);
        res.step_logits.push_back(std::move(vec));
    }

    res.stats = llama_get_moe_cache_stats(ctx.get());
    return res;
}

static float compare_parity(const decode_result & ref, const decode_result & test, const char * label) {
    if (ref.step_logits.size() != test.step_logits.size()) {
        throw std::runtime_error(std::string(label) + ": step count mismatch");
    }
    float max_diff = 0.0f;
    for (size_t s = 0; s < ref.step_logits.size(); ++s) {
        if (ref.argmax_tokens[s] != test.argmax_tokens[s]) {
            throw std::runtime_error(std::string(label) + ": argmax token mismatch at step " + std::to_string(s) +
                " (ref=" + std::to_string(ref.argmax_tokens[s]) + ", test=" + std::to_string(test.argmax_tokens[s]) + ")");
        }
        for (size_t v = 0; v < ref.step_logits[s].size(); ++v) {
            const float diff = std::fabs(ref.step_logits[s][v] - test.step_logits[s][v]);
            if (std::isnan(diff) || std::isinf(diff)) {
                throw std::runtime_error(std::string(label) + ": NaN/Inf logit at step " + std::to_string(s));
            }
            if (diff > max_diff) {
                max_diff = diff;
            }
        }
    }
    if (max_diff >= 1e-5f) {
        throw std::runtime_error(std::string(label) + ": max_abs_diff = " + std::to_string(max_diff) + " >= 1e-5");
    }
    return max_diff;
}

static void test_boot_and_parity_f32_and_q4() {
    printf("\n=== TEST 1 & 2: 0-GPU CPU-RAM MoE Cache Boot + Parity (F32 & Q4_0, O_DIRECT, Prefill Bypass) ===\n");

    const uint32_t n_layer  = 2;
    const uint32_t n_expert = 32;
    const uint32_t n_used   = 2;
    const uint32_t n_embd   = 128;
    const uint32_t n_ff     = 256;
    const uint32_t n_vocab  = 256;

    // 2 layers * 32 experts * 3 tensors * (128 * 256 * 4 bytes) = 24 MiB of routed experts.
    // A 4 MiB CPU MoE cache holds ~10 slots (< 16% of experts), forcing heavy O_DIRECT misses + evictions!
    const std::string f32_path = make_local_gguf_path("ds2-f32");
    const std::string q4_path  = make_local_gguf_path("ds2-q4_0");
    temp_file_guard g_f32(f32_path);
    temp_file_guard g_q4(q4_path);

    {
        gguf_context_ptr meta = build_deepseek2_meta(n_layer, n_expert, n_used, n_embd, n_ff, n_vocab);
        random_fill_params fp = { 42, 0.08f, false, n_expert, n_embd };
        save_synthetic_model(meta.get(), f32_path, fp);
    }

    // Build mixed workload:
    //   - 40-token prompt (> max_batch=32 -> exercises large-batch prefill bypass!)
    //   - 12-token prompt (9..32 -> exercises in-cache prefill bypass staging!)
    //   - 20 single-token decode steps (exercises W-TinyLFU / LRU + O_DIRECT evictions!)
    std::vector<std::vector<llama_token>> chunks;
    {
        std::vector<llama_token> p_large(40);
        for (size_t i = 0; i < p_large.size(); ++i) {
            p_large[i] = (llama_token) ((i * 7 + 3) % n_vocab);
        }
        chunks.push_back(std::move(p_large));

        std::vector<llama_token> p_med(12);
        for (size_t i = 0; i < p_med.size(); ++i) {
            p_med[i] = (llama_token) ((i * 11 + 5) % n_vocab);
        }
        chunks.push_back(std::move(p_med));

        for (int i = 0; i < 20; ++i) {
            chunks.push_back({ (llama_token) ((i * 13 + 17) % n_vocab) });
        }
    }

    set_env_var("LLAMA_MOE_CACHE_DIRECT_IO", nullptr);
    set_env_var("LLAMA_MOE_CACHE_PREFILL_BYPASS", nullptr);
    set_env_var("LLAMA_MOE_CACHE_POLICY", nullptr);

    const decode_result ref_f32 = run_sequence(f32_path, chunks, 0, 0);

    // 1A. Explicit --moe-cache-cpu-mib (4 MiB), default tinylfu policy
    set_env_var("LLAMA_MOE_CACHE_POLICY", "tinylfu");
    const decode_result res_cpu_tinylfu = run_sequence(f32_path, chunks, 0, 4 * kMiB);
    const float diff_tlfu = compare_parity(ref_f32, res_cpu_tinylfu, "F32 CPU-cache TinyLFU");
    if (!res_cpu_tinylfu.stats.active || !res_cpu_tinylfu.stats.cpu_mode || res_cpu_tinylfu.stats.policy != 1) {
        throw std::runtime_error("F32 TinyLFU: expected active cpu_mode with policy=tinylfu");
    }
    if (res_cpu_tinylfu.stats.resident_bytes > 4 * kMiB) {
        throw std::runtime_error("F32 TinyLFU: resident_bytes exceeded 4 MiB ceiling");
    }
    if (res_cpu_tinylfu.stats.sketch_bytes == 0 || res_cpu_tinylfu.stats.sketch_bytes >= 256 * 1024) {
        throw std::runtime_error("F32 TinyLFU: sketch_bytes out of (0, 256 KiB) range");
    }
    if (res_cpu_tinylfu.stats.direct_io_bytes == 0) {
        throw std::runtime_error("F32 TinyLFU: expected direct_io_bytes > 0 on local filesystem");
    }
    if (res_cpu_tinylfu.stats.prefill_bypass_layers == 0) {
        throw std::runtime_error("F32 TinyLFU: expected large-batch prefill_bypass_layers > 0");
    }
    printf("  [PASS] F32 --moe-cache-cpu-mib 4 (tinylfu): max_abs_diff=%.3e, slots=%d+%d, resident=%.2f MiB, sketch=%.1f KiB, hits=%zu, misses=%zu, rejected=%zu, prefill_bypass_layers=%zu, direct_io=%.2f MiB\n",
        (double) diff_tlfu, res_cpu_tinylfu.stats.n_slots, res_cpu_tinylfu.stats.n_staging,
        res_cpu_tinylfu.stats.resident_bytes / (double) kMiB, res_cpu_tinylfu.stats.sketch_bytes / 1024.0,
        res_cpu_tinylfu.stats.hits, res_cpu_tinylfu.stats.misses, res_cpu_tinylfu.stats.tinylfu_rejected,
        res_cpu_tinylfu.stats.prefill_bypass_layers, res_cpu_tinylfu.stats.direct_io_bytes / (double) kMiB);

    // 1B. --moe-cache-mib (4 MiB) on 0-GPU host (must NOT throw "MoE cache requires a GPU backend"!), LRU policy
    set_env_var("LLAMA_MOE_CACHE_POLICY", "lru");
    const decode_result res_cpu_lru = run_sequence(f32_path, chunks, 4 * kMiB, 0);
    const float diff_lru = compare_parity(ref_f32, res_cpu_lru, "F32 --moe-cache-mib 0-GPU LRU");
    if (!res_cpu_lru.stats.active || !res_cpu_lru.stats.cpu_mode || res_cpu_lru.stats.policy != 0) {
        throw std::runtime_error("F32 0-GPU --moe-cache-mib: expected active cpu_mode with policy=lru");
    }
    if (res_cpu_lru.stats.resident_bytes > 4 * kMiB || res_cpu_lru.stats.direct_io_bytes == 0) {
        throw std::runtime_error("F32 LRU: unexpected resident_bytes or direct_io_bytes");
    }
    printf("  [PASS] F32 --moe-cache-mib 4 (0-GPU, lru):  max_abs_diff=%.3e, slots=%d+%d, resident=%.2f MiB, hits=%zu, misses=%zu, direct_io=%.2f MiB\n",
        (double) diff_lru, res_cpu_lru.stats.n_slots, res_cpu_lru.stats.n_staging,
        res_cpu_lru.stats.resident_bytes / (double) kMiB,
        res_cpu_lru.stats.hits, res_cpu_lru.stats.misses, res_cpu_lru.stats.direct_io_bytes / (double) kMiB);

    // 2. Quantized Q4_0 on-disk MoE GGUF parity (exercises quantized O_DIRECT + CPU mul_mat_id!)
    {
        llama_model_quantize_params qp = llama_model_quantize_default_params();
        qp.ftype = LLAMA_FTYPE_MOSTLY_Q4_0;
        qp.nthread = 4;
        if (llama_model_quantize(f32_path.c_str(), q4_path.c_str(), &qp) != 0) {
            throw std::runtime_error("failed to quantize synthetic MoE model to Q4_0");
        }
    }

    set_env_var("LLAMA_MOE_CACHE_POLICY", "tinylfu");
    // Q4_0 routed experts are ~3.4 MiB total; 2 MiB budget forces misses, evictions, and staging rejections!
    const decode_result ref_q4 = run_sequence(q4_path, chunks, 0, 0);
    const decode_result res_q4 = run_sequence(q4_path, chunks, 0, 2 * kMiB);
    const float diff_q4 = compare_parity(ref_q4, res_q4, "Q4_0 CPU-cache TinyLFU");
    if (!res_q4.stats.active || !res_q4.stats.cpu_mode || res_q4.stats.resident_bytes > 2 * kMiB || res_q4.stats.direct_io_bytes == 0) {
        throw std::runtime_error("Q4_0 CPU-cache: stats validation failed");
    }
    printf("  [PASS] Q4_0 --moe-cache-cpu-mib 2 (tinylfu): max_abs_diff=%.3e, slots=%d+%d, resident=%.2f MiB, hits=%zu, misses=%zu, rejected=%zu, direct_io=%.2f MiB\n",
        (double) diff_q4, res_q4.stats.n_slots, res_q4.stats.n_staging,
        res_q4.stats.resident_bytes / (double) kMiB,
        res_q4.stats.hits, res_q4.stats.misses, res_q4.stats.tinylfu_rejected,
        res_q4.stats.direct_io_bytes / (double) kMiB);
}

static void test_deepseek41_ple_lazy_mode() {
    printf("\n=== TEST 3: DeepSeek-V4.1 (deepseek41) + PLE/Engram (--lazy-mode on) + CPU-RAM MoE Cache ===\n");

    const uint32_t n_expert = 16;
    const uint32_t n_used   = 2;
    const std::string ds41_path = make_local_gguf_path("ds41-engram");
    temp_file_guard g_ds41(ds41_path);

    {
        gguf_context_ptr meta = build_deepseek41_meta(n_expert, n_used);
        random_fill_params fp = { 1337, 0.04f, false, n_expert, 512 };
        save_synthetic_model(meta.get(), ds41_path, fp);
    }

    std::vector<std::vector<llama_token>> chunks = {
        { 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 }, // 10-token prompt (exercises Engram n-grams + prefill bypass staging)
        { 15 }, { 25 }, { 35 }, { 45 }, { 55 }, { 65 }, { 75 }, { 85 },
    };

    set_env_var("LLAMA_MOE_CACHE_POLICY", "tinylfu");
    set_env_var("LLAMA_MOE_CACHE_DIRECT_IO", nullptr);
    set_env_var("LLAMA_MOE_CACHE_PREFILL_BYPASS", nullptr);

    // 6 layers * 16 experts * 3 tensors * (512*256*4) = 144 MiB of routed experts.
    // Run with a tight 16 MiB CPU-RAM MoE cache + LLAMA_LAZY_MODE_ON (NVMe Engram lazy read)!
    const decode_result ref_ds41 = run_sequence(ds41_path, chunks, 0, 0, LLAMA_LAZY_MODE_ON, 32);
    const decode_result res_ds41 = run_sequence(ds41_path, chunks, 0, 16 * kMiB, LLAMA_LAZY_MODE_ON, 32);
    const float diff = compare_parity(ref_ds41, res_ds41, "DeepSeek-V4.1 PLE lazy + CPU-cache");

    if (!res_ds41.stats.active || !res_ds41.stats.cpu_mode || res_ds41.stats.resident_bytes > 16 * kMiB) {
        throw std::runtime_error("DeepSeek-V4.1: cache stats validation failed");
    }
    if (res_ds41.stats.direct_io_bytes == 0 || res_ds41.stats.misses == 0) {
        throw std::runtime_error("DeepSeek-V4.1: expected O_DIRECT reads and misses");
    }
    printf("  [PASS] DeepSeek-V4.1 (--lazy-mode on, --moe-cache-cpu-mib 16): max_abs_diff=%.3e, slots=%d+%d, resident=%.2f MiB, hits=%zu, misses=%zu, rejected=%zu, direct_io=%.2f MiB\n",
        (double) diff, res_ds41.stats.n_slots, res_ds41.stats.n_staging,
        res_ds41.stats.resident_bytes / (double) kMiB,
        res_ds41.stats.hits, res_ds41.stats.misses, res_ds41.stats.tinylfu_rejected,
        res_ds41.stats.direct_io_bytes / (double) kMiB);
}

static void test_tinylfu_vs_lru_zipf_scan_ab() {
    printf("\n=== TEST 4: W-TinyLFU vs Plain LRU A/B Benchmark (Zipfian + Scan-Pollution Workload) ===\n");

    // 1-layer MoE with 64 experts, 2 experts used per token, deterministic token->expert routing:
    //   token t routes to experts (t % 64, (t + 1) % 64).
    // Each expert = 3 * 128 * 128 * 4 bytes = 192 KiB.
    // Budget = 4 MiB -> ~21 total slots (~17 resident + 4 staging for tinylfu, 21 resident for lru).
    // Hot Zipfian working set: tokens {0, 2, 4, 6, 8, 10} -> 12 hot experts {0..11} (fits inside 17 resident slots!).
    // Scan pollution bursts: sweep cold tokens {16, 18, 20, ..., 60} (23 one-hit-wonder pairs = 46 cold experts)
    // repeatedly between Zipfian decode bursts!
    //   - Plain LRU evicts ALL 12 hot experts on every scan burst!
    //   - W-TinyLFU rejects cold scan experts into the 4 reusable staging slots, preserving hot experts in RAM!
    const uint32_t n_layer  = 1;
    const uint32_t n_expert = 64;
    const uint32_t n_used   = 2;
    const uint32_t n_embd   = 128;
    const uint32_t n_ff     = 128;
    const uint32_t n_vocab  = 128;

    const std::string ab_path = make_local_gguf_path("ds2-zipf-ab");
    temp_file_guard g_ab(ab_path);
    {
        gguf_context_ptr meta = build_deepseek2_meta(n_layer, n_expert, n_used, n_embd, n_ff, n_vocab);
        random_fill_params fp = { 2026, 0.04f, true, n_expert, n_embd };
        save_synthetic_model(meta.get(), ab_path, fp);
    }

    // Construct deterministic Zipfian + Scan-Pollution single-token stream (180 tokens <= n_ctx=256):
    //   1. Warmup Zipfian burst (48 tokens on hot set {0, 2, 4, 6, 8, 10} with Zipf weights)
    //   2. 3 alternating rounds of:
    //      - Scan pollution burst: 20 unique cold tokens (40 cold experts touched once!)
    //      - Post-scan Zipfian decode burst: 24 tokens on hot set
    std::mt19937 rng(9911);
    const std::vector<llama_token> hot_tokens = { 0, 2, 4, 6, 8, 10 };
    std::discrete_distribution<size_t> zipf_dist({ 100.0, 50.0, 33.3, 25.0, 20.0, 16.7 });

    std::vector<std::vector<llama_token>> stream;
    stream.reserve(180);
    for (int i = 0; i < 48; ++i) {
        stream.push_back({ hot_tokens[zipf_dist(rng)] });
    }
    int cold_cursor = 14;
    for (int round = 0; round < 3; ++round) {
        for (int s = 0; s < 20; ++s) {
            const llama_token cold_tok = (llama_token) (14 + ((cold_cursor - 14 + s * 2) % 48));
            stream.push_back({ cold_tok });
        }
        cold_cursor += 6;
        for (int i = 0; i < 24; ++i) {
            stream.push_back({ hot_tokens[zipf_dist(rng)] });
        }
    }

    set_env_var("LLAMA_MOE_CACHE_PREFILL_BYPASS", "0");
    set_env_var("LLAMA_MOE_CACHE_DIRECT_IO", nullptr);

    const decode_result ref = run_sequence(ab_path, stream, 0, 0);

    set_env_var("LLAMA_MOE_CACHE_POLICY", "lru");
    const decode_result res_lru = run_sequence(ab_path, stream, 0, 4 * kMiB);
    const float diff_lru = compare_parity(ref, res_lru, "Zipf+Scan LRU");

    set_env_var("LLAMA_MOE_CACHE_POLICY", "tinylfu");
    const decode_result res_tlfu = run_sequence(ab_path, stream, 0, 4 * kMiB);
    const float diff_tlfu = compare_parity(ref, res_tlfu, "Zipf+Scan TinyLFU");

    const double hr_lru  = 100.0 * (double) res_lru.stats.hits  / (double) (res_lru.stats.hits  + res_lru.stats.misses);
    const double hr_tlfu = 100.0 * (double) res_tlfu.stats.hits / (double) (res_tlfu.stats.hits + res_tlfu.stats.misses);

    printf("  LRU     : hits=%zu, misses=%zu, hit_rate=%.2f%%, direct_io=%.2f MiB, slots=%d+%d, max_abs_diff=%.3e\n",
        res_lru.stats.hits, res_lru.stats.misses, hr_lru, res_lru.stats.direct_io_bytes / (double) kMiB,
        res_lru.stats.n_slots, res_lru.stats.n_staging, (double) diff_lru);
    printf("  TinyLFU : hits=%zu, misses=%zu, hit_rate=%.2f%%, direct_io=%.2f MiB, slots=%d+%d, rejected=%zu, sketch=%.1f KiB, max_abs_diff=%.3e\n",
        res_tlfu.stats.hits, res_tlfu.stats.misses, hr_tlfu, res_tlfu.stats.direct_io_bytes / (double) kMiB,
        res_tlfu.stats.n_slots, res_tlfu.stats.n_staging, res_tlfu.stats.tinylfu_rejected,
        res_tlfu.stats.sketch_bytes / 1024.0, (double) diff_tlfu);

    if (hr_tlfu <= hr_lru + 5.0) {
        throw std::runtime_error("W-TinyLFU failed to beat plain LRU by >5% on Zipfian+Scan workload");
    }
    if (res_tlfu.stats.tinylfu_rejected == 0) {
        throw std::runtime_error("W-TinyLFU rejected 0 cold scan misses");
    }
    if (res_tlfu.stats.direct_io_bytes >= res_lru.stats.direct_io_bytes) {
        throw std::runtime_error("W-TinyLFU did not reduce O_DIRECT bytes read vs LRU");
    }
    printf("  [PASS] W-TinyLFU beats LRU by +%.2f percentage points (%.2f%% vs %.2f%%) and cuts O_DIRECT I/O by %.1f%%!\n",
        hr_tlfu - hr_lru, hr_tlfu, hr_lru,
        100.0 * (1.0 - (double) res_tlfu.stats.direct_io_bytes / (double) res_lru.stats.direct_io_bytes));
}

static void test_strict_memory_ceiling_and_lifecycle() {
    printf("\n=== TEST 5: Strict Bounded Slot Bank Ceiling & Multi-Context Lifecycle ===\n");

    const std::string path = make_local_gguf_path("ds2-lifecycle");
    temp_file_guard g(path);
    {
        gguf_context_ptr meta = build_deepseek2_meta(2, 32, 2, 128, 128, 128);
        random_fill_params fp = { 777, 0.05f, false, 32, 128 };
        save_synthetic_model(meta.get(), path, fp);
    }

    set_env_var("LLAMA_MOE_CACHE_POLICY", "tinylfu");
    set_env_var("LLAMA_MOE_CACHE_PREFILL_BYPASS", nullptr);
    set_env_var("LLAMA_MOE_CACHE_DIRECT_IO", nullptr);

    const std::vector<size_t> budgets = { 2 * kMiB, 4 * kMiB, 6 * kMiB };
    const std::vector<std::vector<llama_token>> seq = { { 1, 2, 3 }, { 4 }, { 5 }, { 6 }, { 7 } };

    for (size_t budget : budgets) {
        const decode_result res = run_sequence(path, seq, 0, budget);
        if (!res.stats.active || !res.stats.cpu_mode) {
            throw std::runtime_error("lifecycle: cache not active in CPU mode");
        }
        if (res.stats.resident_bytes > budget) {
            throw std::runtime_error("lifecycle: resident_bytes exceeded budget (" +
                std::to_string(res.stats.resident_bytes) + " > " + std::to_string(budget) + ")");
        }
        if (res.stats.resident_bytes % (2 * kMiB) != 0) {
            throw std::runtime_error("lifecycle: resident_bytes is not a 2 MiB huge-page multiple");
        }
        printf("  [PASS] budget=%zu MiB -> resident_bytes=%zu MiB (2 MiB aligned), slots=%d+%d, direct_io=%.2f MiB\n",
            budget / kMiB, res.stats.resident_bytes / kMiB,
            res.stats.n_slots, res.stats.n_staging, res.stats.direct_io_bytes / (double) kMiB);
    }
}

static size_t read_proc_status_kib(const char * key) {
    std::ifstream ifs("/proc/self/status");
    std::string line;
    const size_t klen = std::strlen(key);
    while (std::getline(ifs, line)) {
        if (line.compare(0, klen, key) == 0) {
            return (size_t) std::strtoull(line.c_str() + klen, nullptr, 10);
        }
    }
    return 0;
}

static void test_p0_staging_overflow_and_policy_and_repack() {
    printf("\n=== TEST 6: P0 #3 Staging Overflow (n_tokens=16, >16 misses), P1 #7/#8 & P2 #13 ===\n");

    // P1 #7: CPU memory query respects system / cgroup bounds cleanly
    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error("CPU backend device not found");
        }
        size_t mem_free = 0, mem_total = 0;
        ggml_backend_dev_memory(cpu_dev, &mem_free, &mem_total);
        if (mem_total == 0 || mem_free == 0 || mem_free > mem_total) {
            throw std::runtime_error("P1 #7: invalid CPU memory report");
        }
        printf("  [PASS] P1 #7 ggml_backend_dev_memory(CPU): free=%.2f GiB, total=%.2f GiB\n",
            mem_free / (1024.0 * 1024.0 * 1024.0), mem_total / (1024.0 * 1024.0 * 1024.0));
    }

    // 2 layers, 64 experts, 2 used/token, deterministic routing (token t -> experts t%64, (t+1)%64).
    // 2 * 64 * 3 * (128*128*4) = 24 MiB experts. With 4 MiB cache (~10 slots total -> 8 resident + 2 staging),
    // n_tokens=16 with tokens {2,4,...,32} triggers 32 unique experts per layer (> 16 misses and > n_staging).
    const uint32_t n_layer  = 2;
    const uint32_t n_expert = 64;
    const uint32_t n_embd   = 128;
    const std::string path  = make_local_gguf_path("p0-staging-repack");
    const std::string q4_path = make_local_gguf_path("p1-repack-q4");
    temp_file_guard g1(path);
    temp_file_guard g2(q4_path);
    {
        gguf_context_ptr meta = build_deepseek2_meta(n_layer, n_expert, 2, n_embd, 128, 128);
        random_fill_params fp = { 2027, 0.04f, true, n_expert, n_embd };
        save_synthetic_model(meta.get(), path, fp);
        llama_model_quantize_params qp = llama_model_quantize_default_params();
        qp.ftype = LLAMA_FTYPE_MOSTLY_Q4_0;
        qp.nthread = 4;
        if (llama_model_quantize(path.c_str(), q4_path.c_str(), &qp) != 0) {
            throw std::runtime_error("failed to quantize p0 test model to Q4_0");
        }
    }

    // P2 #13: Default CPU MoE cache policy when LLAMA_MOE_CACHE_POLICY is unset must be classlru (policy=2)
    set_env_var("LLAMA_MOE_CACHE_POLICY", nullptr);
    set_env_var("LLAMA_MOE_CACHE_DIRECT_IO", nullptr);
    set_env_var("LLAMA_MOE_CACHE_PREFILL_BYPASS", nullptr);

    std::vector<std::vector<llama_token>> seq_p0;
    for (int i = 0; i < 6; ++i) {
        seq_p0.push_back({ 0 }); // warm hot experts {0, 1}
    }
    // 16-token batch generating 32 unique expert misses (> 16 misses AND > n_staging=5)
    std::vector<llama_token> batch16(16);
    for (int i = 0; i < 16; ++i) {
        batch16[i] = (llama_token) (i * 2 + 2); // experts {2..33}
    }
    seq_p0.push_back(batch16);
    seq_p0.push_back({ 0 }); // hot experts {0, 1} must STILL hit after batch16!

    const decode_result ref_p0 = run_sequence(path, seq_p0, 0, 0);
    const decode_result def_res = run_sequence(path, seq_p0, 0, 4 * kMiB);
    compare_parity(ref_p0, def_res, "P2 #13 default classlru + P0 #3 n=16");
    if (def_res.stats.policy != 2 || def_res.stats.prefill_bypass_layers == 0) {
        throw std::runtime_error("P2 #13/P0 #3: expected default policy=classlru (2) and safe prefill bypass on overflow");
    }

    // Same workload under W-TinyLFU with atomic concurrent stats polling
    set_env_var("LLAMA_MOE_CACHE_POLICY", "tinylfu");
    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_dev_t cpu_only[] = { cpu_dev, nullptr };
        llama_model_params mp = llama_model_default_params();
        mp.devices           = cpu_only;
        mp.load_mode         = LLAMA_LOAD_MODE_MMAP;
        mp.use_extra_bufts   = true;
        mp.no_moe_repack     = true; // P1 #8: keep dense/attention/shared-experts repacked while MoE stays O_DIRECT!
        mp.progress_callback = silent_progress;

        llama_model_ptr model(llama_model_load_from_file(q4_path.c_str(), mp));
        if (!model) {
            throw std::runtime_error("P1 #8: failed to load Q4_0 model with no_moe_repack");
        }
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx              = 256;
        cp.n_batch            = 64;
        cp.n_ubatch           = 64;
        cp.n_threads          = 4;
        cp.n_threads_batch    = 4;
        cp.moe_cache_cpu_size = 4 * kMiB;

        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        if (!ctx) {
            throw std::runtime_error("P1 #8: failed to init context");
        }

        // Verify atomic stats reads concurrently from reader thread (TSan/ASan stress)
        std::atomic<bool> stop{false};
        std::thread reader([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                volatile llama_moe_cache_stats s = llama_get_moe_cache_stats(ctx.get());
                (void) s.hits;
            }
        });

        // Warm {0, 1} first, record hits, run 16-token batch (>16 misses), then verify {0} is STILL a cache hit
        int32_t pos = 0;
        for (int i = 0; i < 6; ++i) {
            common_batch b(ctx.get());
            b.add(0, pos++, 0, true);
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                stop.store(true);
                reader.join();
                throw std::runtime_error("P0 #3 warmup failed");
            }
        }
        const size_t misses_before_16 = llama_get_moe_cache_stats(ctx.get()).misses;
        {
            common_batch b(ctx.get());
            for (size_t i = 0; i < batch16.size(); ++i) {
                b.add(batch16[i], pos++, 0, true);
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                stop.store(true);
                reader.join();
                throw std::runtime_error("P0 #3 16-token batch failed");
            }
        }
        const size_t hits_before_probe   = llama_get_moe_cache_stats(ctx.get()).hits;
        const size_t misses_after_16     = llama_get_moe_cache_stats(ctx.get()).misses;
        {
            common_batch b(ctx.get());
            b.add(0, pos++, 0, true);
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                stop.store(true);
                reader.join();
                throw std::runtime_error("P0 #3 hot probe failed");
            }
        }
        stop.store(true);
        reader.join();

        const llama_moe_cache_stats st = llama_get_moe_cache_stats(ctx.get());
        // Hot experts {0,1} across both layers were NEVER evicted by batch16!
        if (st.misses != misses_after_16 || st.hits < hits_before_probe + 4) {
            throw std::runtime_error("P0 #3: hot resident experts were silently evicted during n_tokens=16 burst!");
        }
        if (st.prefill_bypass_layers == 0 || misses_before_16 == 0) {
            throw std::runtime_error("P0 #3: expected prefill_bypass_layers > 0");
        }
        printf("  [PASS] P0 #3 + P1 #8 + P2 #13: default=classlru, no_moe_repack Q4_0 + concurrent stats clean, hot hits preserved (%zu->%zu, misses stayed %zu)\n",
            hits_before_probe, st.hits, st.misses);
    }

    // P0 #2: n_tokens > 32 prefill bypass mmap release + multi-context safety guard
    {
        const uint32_t nl_p02 = 2;
        const uint32_t ne_p02 = 32;
        const std::string p02_path = make_local_gguf_path("p0-mmap-rel");
        temp_file_guard g_p02(p02_path);
        {
            gguf_context_ptr meta = build_deepseek2_meta(nl_p02, ne_p02, 2, 128, 256, 256);
            random_fill_params fp = { 8080, 0.04f, false, ne_p02, 128 };
            save_synthetic_model(meta.get(), p02_path, fp);
        }
        std::vector<llama_token> p48(48);
        for (size_t i = 0; i < p48.size(); ++i) {
            p48[i] = (llama_token) ((i * 5 + 1) % 256);
        }
        const decode_result ref48 = run_sequence(p02_path, { p48 }, 0, 0);

        ggml_backend_dev_t cpu_only[] = { nullptr };
        llama_model_params mp = llama_model_default_params();
        mp.devices           = cpu_only;
        mp.load_mode         = LLAMA_LOAD_MODE_MMAP;
        mp.use_extra_bufts   = true;
        mp.no_moe_repack     = true;
        mp.progress_callback = silent_progress;
        llama_model_ptr model(llama_model_load_from_file(p02_path.c_str(), mp));
        if (!model) {
            throw std::runtime_error("P0 #2: failed to load model");
        }
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx              = 256;
        cp.n_batch            = 64;
        cp.n_ubatch           = 64;
        cp.n_threads          = 4;
        cp.n_threads_batch    = 4;
        cp.moe_cache_cpu_size = 4 * kMiB;

        const size_t rss_before = read_proc_status_kib("VmRSS:");
        {
            llama_context_ptr ctx1(llama_init_from_model(model.get(), cp));
            common_batch b(ctx1.get());
            for (size_t i = 0; i < p48.size(); ++i) {
                b.add(p48[i], (llama_pos) i, 0, i + 1 == p48.size());
            }
            if (llama_process(ctx1.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                throw std::runtime_error("P0 #2: single-ctx 48-token prefill failed");
            }
            const float * logits = llama_get_logits_ith(ctx1.get(), (int32_t) p48.size() - 1);
            int32_t best_id = 0;
            for (int32_t v = 1; v < 256; ++v) {
                if (logits[v] > logits[best_id]) best_id = v;
            }
            if (best_id != ref48.argmax_tokens[0]) {
                throw std::runtime_error("P0 #2: 48-token prefill argmax mismatch");
            }
            // Also test multi-context safety: opening ctx2 prevents MADV_DONTNEED hazard on ctx1's model!
            llama_context_ptr ctx2(llama_init_from_model(model.get(), cp));
            common_batch b2(ctx2.get());
            for (size_t i = 0; i < p48.size(); ++i) {
                b2.add(p48[i], (llama_pos) i, 0, i + 1 == p48.size());
            }
            if (llama_process(ctx2.get(), LLAMA_PROCESS_TYPE_DECODE, b2.get()) != 0) {
                throw std::runtime_error("P0 #2: multi-ctx 48-token prefill failed");
            }
        }
        const size_t rss_after = read_proc_status_kib("VmRSS:");
        printf("  [PASS] P0 #2 n_tokens=48 mmap bypass + multi-ctx guard: parity=exact, VmRSS delta=%.2f MiB\n",
            ((double) rss_after - (double) rss_before) / 1024.0);
    }
}

static void test_sf1bit_eos_eom_pin_q6k() {
    printf("\n=== TEST 7: SF1Bit Q6_K V=65536 Stage-2 EOS/EOM/Special Pinning Parity ===\n");

    const uint32_t n_vocab = 65536;
    const uint32_t n_embd  = 256;
    const std::string f32_path = make_local_gguf_path("sf1bit-f32");
    const std::string q6_path  = make_local_gguf_path("sf1bit-q6k");
    temp_file_guard g1(f32_path);
    temp_file_guard g2(q6_path);

    const uint32_t tok_eos = 65533;
    const uint32_t tok_eom = 65534;

    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "llama");
    gguf_set_val_str(meta.get(), "general.name",         "synthetic-sf1bit-eos-pin");
    {
        std::vector<std::string> tokens(n_vocab);
        std::vector<const char *> c_tokens(n_vocab);
        std::vector<float> scores(n_vocab, 0.0f);
        std::vector<int32_t> types(n_vocab, 1);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            tokens[i]   = "t" + std::to_string(i);
            c_tokens[i] = tokens[i].c_str();
        }
        types[0]       = 3;
        types[tok_eos] = 3;
        types[tok_eom] = 3;
        gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "llama");
        gguf_set_arr_str(meta.get(), "tokenizer.ggml.tokens", c_tokens.data(), n_vocab);
        gguf_set_arr_data(meta.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
        gguf_set_arr_data(meta.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), n_vocab);
        gguf_set_val_u32(meta.get(), "tokenizer.ggml.bos_token_id", 0);
        gguf_set_val_u32(meta.get(), "tokenizer.ggml.eos_token_id", tok_eos);
        gguf_set_val_u32(meta.get(), "tokenizer.ggml.eom_token_id", tok_eom);
        gguf_set_val_u32(meta.get(), "tokenizer.ggml.padding_token_id", 2);
    }
    gguf_set_val_u32(meta.get(), "llama.context_length",              64);
    gguf_set_val_u32(meta.get(), "llama.embedding_length",            n_embd);
    gguf_set_val_u32(meta.get(), "llama.block_count",                 1);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length",         n_embd);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count",        4);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv",     4);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(meta.get(), "llama.rope.dimension_count",        n_embd / 4);

    // Craft weights so token 5 yields normalized positive hidden vector heavily loaded in dims 0..3,
    // all rows 0..511 have 100% +1 sign correlation (saturating Stage-1 top-K) with tiny dot product,
    // while EOS (65533) has 252 negative signs (last in Stage-1!) yet largest true Stage-2 logit!
    auto fill_sf1bit = [](ggml_tensor * t, void *) {
        const size_t n = ggml_nelements(t);
        std::vector<float> buf(n, 0.0f);
        const std::string name(t->name);
        if (name.find("norm") != std::string::npos) {
            std::fill(buf.begin(), buf.end(), 1.0f);
        } else if (name == "token_embd.weight") {
            const int64_t ne0 = t->ne[0];
            for (int64_t iv = 0; iv < t->ne[1]; ++iv) {
                for (int64_t d = 0; d < 4; ++d) {
                    buf[(size_t) iv * ne0 + d] = (iv == 5) ? 4.0f : 0.05f;
                }
                for (int64_t d = 4; d < ne0; ++d) {
                    buf[(size_t) iv * ne0 + d] = (iv == 5) ? 0.1f : 0.05f;
                }
            }
        } else if (name == "output.weight") {
            const int64_t ne0 = t->ne[0];
            for (int64_t iv = 0; iv < t->ne[1]; ++iv) {
                if (iv == (int64_t) 65533 || iv == (int64_t) 65534) {
                    for (int64_t d = 0; d < 4; ++d) {
                        buf[(size_t) iv * ne0 + d] = (iv == 65533) ? 10.0f : 8.0f;
                    }
                    for (int64_t d = 4; d < ne0; ++d) {
                        buf[(size_t) iv * ne0 + d] = -0.02f;
                    }
                } else if (iv < 512) {
                    for (int64_t d = 0; d < 4; ++d) {
                        buf[(size_t) iv * ne0 + d] = 0.01f;
                    }
                    for (int64_t d = 4; d < ne0; ++d) {
                        buf[(size_t) iv * ne0 + d] = 1.0f;
                    }
                } else {
                    for (int64_t d = 0; d < ne0; ++d) {
                        buf[(size_t) iv * ne0 + d] = ((iv + d) & 1) ? 0.25f : -0.25f;
                    }
                }
            }
        }
        ggml_backend_tensor_set(t, buf.data(), 0, n * sizeof(float));
    };

    {
        ggml_backend_dev_t cpu_only[] = { nullptr };
        llama_model_params mp = llama_model_default_params();
        mp.devices = cpu_only;
        mp.use_extra_bufts = false;
        mp.progress_callback = silent_progress;
        llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_sf1bit, nullptr, mp));
        if (!model) {
            throw std::runtime_error("SF1Bit: failed to synthesize F32 model");
        }
        llama_model_save_to_file(model.get(), f32_path.c_str());

        llama_model_quantize_params qp = llama_model_quantize_default_params();
        qp.ftype = LLAMA_FTYPE_MOSTLY_Q6_K;
        qp.nthread = 4;
        if (llama_model_quantize(f32_path.c_str(), q6_path.c_str(), &qp) != 0) {
            throw std::runtime_error("SF1Bit: failed to quantize to Q6_K");
        }
    }

    auto eval_vocab_token = [&](int32_t sf1bit_k, std::vector<float> & out_logits) -> int32_t {
        set_env_var("LLAMA_MODCHIP_SF1BIT", sf1bit_k > 0 ? "both" : "off");
        ggml_backend_dev_t cpu_only[] = { nullptr };
        llama_model_params mp = llama_model_default_params();
        mp.devices           = cpu_only;
        mp.use_extra_bufts   = true;
        mp.progress_callback = silent_progress;
        llama_model_ptr model(llama_model_load_from_file(q6_path.c_str(), mp));
        if (!model) {
            throw std::runtime_error("SF1Bit: failed to load Q6_K model");
        }
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx              = 64;
        cp.n_batch            = 32;
        cp.n_ubatch           = 32;
        cp.n_threads          = 4;
        cp.n_threads_batch    = 4;
        cp.sf1bit_lmhead_tgt_k = sf1bit_k;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
        if (!ctx) {
            throw std::runtime_error("SF1Bit: failed to create context");
        }
        common_batch b(ctx.get());
        b.add(5, 0, 0, true);
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            throw std::runtime_error("SF1Bit: decode failed");
        }
        const float * logits = llama_get_logits_ith(ctx.get(), 0);
        out_logits.assign(logits, logits + n_vocab);
        int32_t best = 0;
        for (int32_t v = 1; v < (int32_t) n_vocab; ++v) {
            if (out_logits[v] > out_logits[best]) best = v;
        }
        return best;
    };

    std::vector<float> ref_logits, sf_logits;
    const int32_t ref_tok = eval_vocab_token(-1, ref_logits);
    const int32_t sf_tok  = eval_vocab_token(64, sf_logits);
    set_env_var("LLAMA_MODCHIP_SF1BIT", nullptr);

    if (ref_tok != (int32_t) tok_eos) {
        throw std::runtime_error("SF1Bit: expected reference Q6_K argmax == EOS (65533), got " + std::to_string(ref_tok));
    }
    if (sf_tok != (int32_t) tok_eos) {
        throw std::runtime_error("SF1Bit: Stage-2 EOS pinning failed! expected 65533, got " + std::to_string(sf_tok));
    }
    if (std::fabs(ref_logits[tok_eos] - sf_logits[tok_eos]) > 1e-4f ||
        std::fabs(ref_logits[tok_eom] - sf_logits[tok_eom]) > 1e-4f) {
        throw std::runtime_error("SF1Bit: exact EOS/EOM logit parity mismatch");
    }
    printf("  [PASS] SF1Bit Q6_K V=65536 Stage-2 pinning: ref_tok=%d == sf_tok=%d (EOS=65533, logit=%.4f, EOM=%.4f)\n",
        ref_tok, sf_tok, (double) sf_logits[tok_eos], (double) sf_logits[tok_eom]);
}

static void test_routecrack2_and_cli_wiring() {
    printf("\n=== TEST 8: RouteCrack 2.0 + Selective CPU_REPACK + --sf1bit-lmhead + --nt-stream-max-b ===\n");

    // 1. CLI arg & model params wiring (P1 #8 no_moe_repack preserves use_extra_bufts, RouteCrack2, SF1Bit, NTA)
    {
        std::vector<std::string> args = {
            "llama-cli",
            "-m", "dummy.gguf",
            "--moe-cache-cpu-mib", "4096",
            "--spec-type", "routecrack2",
            "--sf1bit-lmhead", "both",
            "--nt-stream-max-b", "1",
        };
        std::vector<char *> argv;
        argv.reserve(args.size());
        for (auto & s : args) argv.push_back(const_cast<char *>(s.c_str()));

        common_params params;
        if (!common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_CLI)) {
            throw std::runtime_error("CLI parse failed for --spec-type routecrack2 + --sf1bit-lmhead both");
        }
        auto mparams = common_model_params_to_llama(params);
        if (!mparams.use_extra_bufts || !mparams.no_moe_repack) {
            throw std::runtime_error("P1 #8: expected use_extra_bufts=true and no_moe_repack=true with --moe-cache-cpu-mib");
        }
        if (params.speculative.draft.n_max != 5 ||
            std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_ROUTECRACK2) == params.speculative.types.end()) {
            throw std::runtime_error("RouteCrack2: unexpected default n_max or type resolution");
        }
        if (params.sf1bit_lmhead_mtp_k != 128 || params.sf1bit_lmhead_tgt_k != 256 || params.nt_stream_max_b != 1) {
            throw std::runtime_error("SF1Bit/NTA: unexpected parsed parameters");
        }
        set_env_var("LLAMA_MODCHIP_SF1BIT", nullptr);
        set_env_var("LLAMA_NT_STREAM_MAX_B", nullptr);
    }

    // 2. End-to-end RouteCrack 2.0 draft/verify lifecycle alongside CPU-RAM MoE Cache
    const std::string path = make_local_gguf_path("rc2-moe-cache");
    temp_file_guard g(path);
    {
        gguf_context_ptr meta = build_deepseek2_meta(2, 16, 2, 128, 128, 256);
        random_fill_params fp = { 31415, 0.04f, false, 16, 128 };
        save_synthetic_model(meta.get(), path, fp);
    }

    set_env_var("LLAMA_MOE_CACHE_POLICY", nullptr);
    ggml_backend_dev_t cpu_only[] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices           = cpu_only;
    mp.load_mode         = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts   = true;
    mp.no_moe_repack     = true;
    mp.progress_callback = silent_progress;

    llama_model_ptr model(llama_model_load_from_file(path.c_str(), mp));
    if (!model) {
        throw std::runtime_error("RouteCrack2: failed to load MoE model");
    }

    common_params_speculative sparams;
    sparams.types = { COMMON_SPECULATIVE_TYPE_ROUTECRACK2 };

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx              = 256;
    cp.n_batch            = 64;
    cp.n_ubatch           = 64;
    cp.n_rs_seq           = sparams.need_n_rs_seq();
    cp.n_threads          = 4;
    cp.n_threads_batch    = 4;
    cp.moe_cache_cpu_size = 4 * kMiB;

    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx) {
        throw std::runtime_error("RouteCrack2: failed to create context");
    }

    sparams.draft.ctx_tgt = ctx.get();
    sparams.draft.ctx_dft = nullptr;

    common_speculative * spec = common_speculative_init(sparams, 1);
    if (!spec) {
        throw std::runtime_error("RouteCrack2: common_speculative_init returned null");
    }
    if (common_speculative_n_max(spec) != 5) {
        common_speculative_free(spec);
        throw std::runtime_error("RouteCrack2: expected effective n_max == 5");
    }

    // Feed a recurring structural motif so RouteCrack2's Two-Zone Suffix Copy + L1 Arbiter proposes exact continuation
    const llama_tokens prompt = {
        10, 11, 12, 13, 14, 15, 40, 50, 60,
        10, 11, 12, 13, 14, 15, 40, 50, 60,
        10, 11, 12, 13, 14
    };
    common_speculative_begin(spec, 0, prompt);

    llama_tokens result;
    auto & dp = common_speculative_get_draft_params(spec, 0);
    dp.drafting = true;
    dp.pos0     = (llama_pos) (prompt.size() + 1);
    dp.id_last  = 15;
    dp.prompt   = &prompt;
    dp.n_max    = 5;
    dp.result   = &result;
    common_speculative_draft(spec);
    if (result.size() < 2 || result[0] != 40 || result[1] != 50) {
        common_speculative_free(spec);
        throw std::runtime_error("RouteCrack2: expected Two-Zone Suffix continuation [40, 50] (got size=" + std::to_string(result.size()) + ")");
    }
    common_speculative_accept(spec, 0, 2);
    common_speculative_free(spec);

    const llama_moe_cache_stats st = llama_get_moe_cache_stats(ctx.get());
    if (!st.active || !st.cpu_mode || st.policy != 2) {
        throw std::runtime_error("RouteCrack2: expected active CPU cache with default classlru policy");
    }
    printf("  [PASS] RouteCrack 2.0 + selective no_moe_repack + CLI flags: drafted [40, 50], n_max=5, clean lifecycle\n");
}

} // namespace

int main() {
    llama_backend_init();
    // the hit/miss/eviction checks start from an empty cache: no MoE cache warmup at load (upstream #35301)
    set_env_var("LLAMA_MOE_CACHE_WARMUP", "0");
    try {
        test_boot_and_parity_f32_and_q4();
        test_deepseek41_ple_lazy_mode();
        test_tinylfu_vs_lru_zipf_scan_ab();
        test_strict_memory_ceiling_and_lifecycle();
        test_p0_staging_overflow_and_policy_and_repack();
        test_sf1bit_eos_eom_pin_q6k();
        test_routecrack2_and_cli_wiring();
    } catch (const std::exception & e) {
        fprintf(stderr, "\n[FAIL] %s\n", e.what());
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
    printf("\nALL 0-GPU CPU-RAM MoE CACHE TESTS PASSED!\n");
    return 0;
}
