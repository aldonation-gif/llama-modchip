#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-ple-direct.h"
#include "llama-modchip-loop.h"

#include <algorithm>
#include <cinttypes>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <thread>

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
// modchip: true when the tensor (or the tensor it views) lives in a host buffer of the CPU device (the plain CPU
// buffer type has no device)
static bool mc_buffer_on_cpu(const ggml_tensor * t) {
    while (t != nullptr && t->buffer == nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    if (t == nullptr || t->buffer == nullptr) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    if (!ggml_backend_buft_is_host(buft)) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    return dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    if (const char * env_tk = std::getenv("MODCHIP_QSA_TOPK")) {
        const int tk = std::atoi(env_tk);
        if (tk > 0) {
            hparams.indexer_top_k = (uint32_t) tk;
            LLAMA_LOG_INFO("%s: MODCHIP_QSA_TOPK override -> indexer_top_k=%u\n", __func__, hparams.indexer_top_k);
        }
    }
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t ple_n_heads = (uint64_t)(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads;
        hparams.ple_head_dim = hparams.n_embd_per_layer;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    if (has_lm_head()) {
        int64_t n_vocab_out = n_vocab;
        const ggml_tensor * d2t_meta = ml.get_tensor_meta("d2t");
        if (ml.load_mtp && nf.trunk != 0 && d2t_meta) {
            n_vocab_out = d2t_meta->ne[0];
            d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_out }, 0);
            LLAMA_LOG_INFO("%s: qwen4exp MTP using d2t draft-vocab trim (draft_vocab_size = %lld)\n",
                    __func__, (long long) n_vocab_out);
        }

        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab_out }, TENSOR_NOT_REQUIRED);
        if (output == NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp(il) ? hparams.n_ff_exp(il) : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            const int64_t n_embd_ple = (int64_t) hparams.ple_head_dim * hparams.ple_n_heads;
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd_ple, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd_ple, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        layer.ffn_down_exps_b = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "bias",   il), { n_embd, n_expert }, flags | TENSOR_NOT_REQUIRED);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }

    // Optional native recurrent loop-adapter (llama-modchip v3.4.0)
    if ((trunk_flags & TENSOR_SKIP) == 0) {
        if (const char * env_loop = std::getenv("LLAMA_MODCHIP_LOOP_ADAPTER")) {
            if (env_loop[0] != '\0') {
                auto adapter = std::make_unique<llama_modchip_loop_adapter>();
                adapter->load(env_loop, hparams, no_alloc(),
                        [this](int il) { return select_buft(il); });
                modchip_loop = std::move(adapter);
            }
        }
    }
}

llama_model::memory_layers llama_model_qwen4exp::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// modchip: K of the 1-bit sign screen of the MTP draft head (SF1BIT), used when no SF1BIT env variable is set. The
// target verifies every draft with its full head, so only the draft acceptance can change.
// MODCHIP_MTP_DRAFT_SF1BIT: =0 off, =2 on everywhere, unset/1 on only on x86-64 hosts with AVX2 and no AVX-512.
static int qwen4exp_draft_sf1bit_k() {
    static const int k = [] {
        const char * e = getenv("MODCHIP_MTP_DRAFT_SF1BIT");
        const int mode = (e && e[0] != '\0') ? atoi(e) : 1;
        if (mode <= 0) {
            return 0;
        }
        if (mode >= 2) {
            return 128;
        }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        return __builtin_cpu_supports("avx2") && !__builtin_cpu_supports("avx512f") ? 128 : 0;
#else
        return 0;
#endif
    }();
    return k;
}

// modchip: MODCHIP_CONV_CONCAT_FUSE (=0 off, =2 on everywhere, unset/1 on only on x86-64 hosts with AVX2+FMA+F16C and
// no AVX-512, as the MODCHIP_GDN_* graph switches)
static bool llama_qwen4exp_conv_concat_fuse() {
    static const bool on = [] {
        const char * e = getenv("MODCHIP_CONV_CONCAT_FUSE");
        const int mode = (e && e[0] != '\0') ? atoi(e) : 1;
        if (mode <= 0) {
            return false;
        }
        if (mode >= 2) {
            return true;
        }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") &&
              !__builtin_cpu_supports("avx512f");
#else
        return false;
#endif
    }();
    return on;
}

// modchip: an MTP ubatch without output rows only has to leave the block's cache rows behind. While the target reads
// the prompt, the draft context decodes the same tokens to fill its own cache (the catch-up of draft-mtp), and no row of
// those ubatches is read: the graph then holds only the K, V and indexer key writes and skips the indexer scoring, the
// Q projection, the attention, the FFN and the head. The cache rows do not depend on the skipped nodes, so the drafts
// are the same. MODCHIP_MTP_KV_ONLY: =0 off, =2 on everywhere, unset/1 on only on x86-64 hosts with AVX2 and no AVX-512.
static bool qwen4exp_mtp_kv_only() {
    static const bool on = [] {
        const char * e = getenv("MODCHIP_MTP_KV_ONLY");
        const int mode = (e && e[0] != '\0') ? atoi(e) : 1;
        if (mode <= 0) {
            return false;
        }
        if (mode >= 2) {
            return true;
        }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        return __builtin_cpu_supports("avx2") && !__builtin_cpu_supports("avx512f");
#else
        return false;
#endif
    }();
    return on;
}

// modchip: two-level activations for the hc "up" matmul (256 -> hc * n_embd, the gate on every element of the block
// input). Its kernel rounds the 256 inputs to 8 bits with one scale (Q8_K) and the gate amplifies that error through
// the whole layer: of all activation roundings this one moves the output most (direct KLD 0.081 of 0.084 for all dense
// tensors). The input is given twice along the token axis: first what the 8-bit rounding keeps, then the rest, which
// the same kernel rounds with its own, ~254 times finer scale; the two results are added. Same weights, same kernels,
// one more [256, T] column set through a small matmul. Not bit-identical to the single rounding.
// Measured (set 1, 3 chunks, -ub 512, f16 KV): KLD vs BF16 0.1538 -> 0.1447, pass time 81.6 s -> 88.9 s.
// MODCHIP_HC_UP_ACT2: unset or =0 off (not validated on both sets, and it costs prefill time), =1 on only on x86-64
// hosts with AVX2 and no AVX-512, =2 on everywhere.
static bool qwen4exp_hc_up_act2() {
    static const bool on = [] {
        const char * e = getenv("MODCHIP_HC_UP_ACT2");
        const int mode = (e && e[0] != '\0') ? atoi(e) : 0;
        if (mode <= 0) {
            return false;
        }
        if (mode >= 2) {
            return true;
        }
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
        return __builtin_cpu_supports("avx2") && !__builtin_cpu_supports("avx512f");
#else
        return false;
#endif
    }();
    return on;
}

// values per scale of the activation rounding the CPU kernels use for a weight type (0: not handled here)
static int64_t qwen4exp_act_round_block(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0:
            return 32;      // q8_0 activations, scale kept as f16
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
            return 256;     // Q8_K activations
        default:
            return 0;
    }
}

// a: [n, 2T], the same T columns twice. dst: columns 0..T-1 what the 8-bit rounding of the kernel keeps (rounding
// them again gives the same integers), columns T..2T-1 the rest. userdata: values per scale (32 or 256).
static void qwen4exp_hc_act2_split(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    const int64_t n  = a->ne[0];
    const int64_t T  = a->ne[1] / 2;
    const int64_t bs = (int64_t) (intptr_t) userdata;
    for (int64_t t = ith; t < T; t += nth) {
        const float * x  = (const float *) ((const char *) a->data + t * a->nb[1]);
        float *       y0 = (float *) ((char *) dst->data + t * dst->nb[1]);
        float *       y1 = (float *) ((char *) dst->data + (T + t) * dst->nb[1]);
        for (int64_t i0 = 0; i0 < n; i0 += bs) {
            const int64_t nb = std::min(bs, n - i0);
            float max = 0.0f, amax = 0.0f;
            for (int64_t j = 0; j < nb; j++) {
                const float ax = fabsf(x[i0 + j]);
                if (ax > amax) { amax = ax; max = x[i0 + j]; }
            }
            if (amax == 0.0f) {
                for (int64_t j = 0; j < nb; j++) { y0[i0 + j] = 0.0f; y1[i0 + j] = 0.0f; }
                continue;
            }
            if (bs == 256) {    // as quantize_row_q8_K
                const float iscale = -127.0f / max;
                const float d      = 1.0f / iscale;
                for (int64_t j = 0; j < nb; j++) {
                    const float kept = std::min(127.0f, nearbyintf(iscale * x[i0 + j])) * d;
                    y0[i0 + j] = kept;
                    y1[i0 + j] = x[i0 + j] - kept;
                }
            } else {            // as quantize_row_q8_0, the scale the kernel reads back is f16
                const float d  = amax / 127.0f;
                const float id = 1.0f / d;
                const float dh = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
                for (int64_t j = 0; j < nb; j++) {
                    const float kept = roundf(x[i0 + j] * id) * dh;
                    y0[i0 + j] = kept;
                    y1[i0 + j] = x[i0 + j] - kept;
                }
            }
        }
    }
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // "norm" keeps the first op of the layer on the layer's device, so only the residual crosses a device boundary
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = nullptr;
    const int64_t act_block = qwen4exp_hc_up_act2() ? qwen4exp_act_round_block(w_up->type) : 0;
    if (act_block > 0) {
        // two-level activations (see qwen4exp_hc_up_act2): [kept | rest] through the same matmul, then the sum
        ggml_tensor * lo2 = ggml_concat(ctx0, lo, lo, 1);
        lo2 = ggml_map_custom1(ctx0, lo2, qwen4exp_hc_act2_split, 1, (void *) (intptr_t) act_block);
        ggml_tensor * g2 = build_lora_mm(w_up, lo2);
        gate = ggml_add(ctx0,
                ggml_view_2d(ctx0, g2, g2->ne[0], nt, g2->nb[1], 0),
                ggml_view_2d(ctx0, g2, g2->ne[0], nt, g2->nb[1], nt * g2->nb[1]));
    } else {
        gate = build_lora_mm(w_up, lo);
    }
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        // (not with the direct reader: its wait node must stay next to the first PLE layer, see wait_copy)
        const ggml_tensor * ple_src = ple_emb;
        while (ple_src->op == GGML_OP_RESHAPE || ple_src->op == GGML_OP_SCALE) {
            ple_src = ple_src->src[0];
        }
        if (ple_src->op != GGML_OP_CUSTOM) {
            ggml_build_forward_expand(gf, ple_emb);
        }
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    auto run_layer = [&](int il,
                         llm_graph_input_mem_hybrid *            cur_inp,
                         const llama_memory_hybrid_idx_context * cur_mctx,
                         llm_graph_input_kpool *                 cur_kpool,
                         bool                                    is_extra_pass) {
        const bool tap_layer_inp = !is_extra_pass && (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];

        if (tap_layer_inp && !cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (!is_extra_pass && hparams.is_ple(il)) {
            res_hc = build_ple(cur_inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        if (tap_layer_inp && cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);

        const bool crop_last_layer = (!is_extra_pass && il == n_layer - 1 && crop_before_nextn(inp_out_ids));
        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(cur_inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(cur_inp->get_attn(), cur_mctx, cur_kpool, cur, inp_pos, il,
                    crop_last_layer ? inp_out_ids : nullptr);
        }

        if (crop_last_layer) {
            // everything below is per token, so drop the rows that produce no output
            if (hparams.is_recr(il)) {
                cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            }
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        if (!is_extra_pass) {
            res_hc = build_cvec(res_hc, il);
            cb(res_hc, "l_last", il);
        }
    };

    const llama_modchip_loop_adapter * loop = model.modchip_loop.get();
    if (!loop || !loop->active()) {
        for (int il = 0; il < n_layer; ++il) {
            run_layer(il, inp, mctx_hyb, inp_kpool, false);
        }
    } else {
        const int T          = loop->num_passes;
        const int n_extra    = T - 1;
        const int core_start = loop->core_start;
        const int core_end   = loop->core_end;

        GGML_ASSERT(mctx_hyb->get_n_loop_passes() >= (size_t) n_extra &&
                "llama_memory_hybrid_idx missing isolated loop-pass memories");

        // Build isolated hybrid & k-pool graph inputs for each extra pass p = 1..T-1
        std::vector<llm_graph_input_mem_hybrid *> inp_loops((size_t) n_extra, nullptr);
        std::vector<llm_graph_input_kpool *>      kpool_loops((size_t) n_extra, nullptr);
        for (int p_idx = 0; p_idx < n_extra; ++p_idx) {
            const auto * mctx_p = mctx_hyb->get_loop_pass((size_t) p_idx);
            inp_loops[(size_t) p_idx] = build_inp_mem_hybrid_loop(mctx_p, p_idx);
            if (mctx_p->get_idx() && hparams.indexer_kpool > 0) {
                GGML_ASSERT(mctx_p->get_idx()->get_n_kv() == mctx_p->get_attn()->get_n_kv() &&
                        "loop-pass indexer cache must track attention cache cell for cell");
                kpool_loops[(size_t) p_idx] = build_inp_kpool(mctx_p, p_idx);
            }
        }

        // 1. Prelude: L0 .. core_start - 1 (runs once, includes L2 PLE)
        for (int il = 0; il < core_start; ++il) {
            run_layer(il, inp, mctx_hyb, inp_kpool, false);
        }

        ggml_tensor * anchor_hc = res_hc;
        std::unordered_map<int, ggml_tensor *> prev_taps;

        // 2. Core Pass 0: core_start .. core_end - 1 (unmodified base layers, pass-0 cache)
        for (int il = core_start; il < core_end; ++il) {
            if (!loop->mixer_source_core_exit && loop->has_mixer(il)) {
                prev_taps[il] = res_hc;
            }
            run_layer(il, inp, mctx_hyb, inp_kpool, false);
        }

        ggml_tensor * s_0           = res_hc;
        ggml_tensor * s_prev        = s_0;
        ggml_tensor * s_penultimate = s_0;

        // 3. Extra Core Passes: p = 1 .. T - 1 (isolated Core-only GDN + QSA + Indexer caches)
        for (int p = 1; p < T; ++p) {
            const int p_idx = p - 1;
            if (p == T - 1) {
                s_penultimate = s_prev;
            }
            res_hc = loop->build_workspace_entry(ctx0, p, anchor_hc, s_prev);
            cb(res_hc, "loop_workspace_entry", p);

            const auto * mctx_p = mctx_hyb->get_loop_pass((size_t) p_idx);
            std::unordered_map<int, ggml_tensor *> next_taps;

            for (int il = core_start; il < core_end; ++il) {
                if (loop->has_mixer(il)) {
                    ggml_tensor * m_in = loop->mixer_source_core_exit ? s_prev : prev_taps.at(il);
                    if (!loop->mixer_source_core_exit && p < T - 1) {
                        next_taps[il] = res_hc;
                    }
                    res_hc = loop->build_cross_pass_mixer(ctx0, p, il, res_hc, m_in);
                    cb(res_hc, "loop_cross_pass_mixer", il);
                }
                run_layer(il, inp_loops[(size_t) p_idx], mctx_p, kpool_loops[(size_t) p_idx], true);
            }

            prev_taps = std::move(next_taps);
            s_prev = res_hc;
        }

        // 4. Optional Coda-entry depth intervention: either per-stream pullback (B2+) or LoopCD-Hidden
        if (loop->loop_pullback_active) {
            res_hc = loop->build_loop_pullback(ctx0, s_prev, s_penultimate);
            cb(res_hc, "loop_pullback_out", -1);
        } else {
            res_hc = loop->build_loop_cd(ctx0, s_prev, loop->loop_cd_ref_first ? s_0 : s_penultimate);
            cb(res_hc, "loop_cd_out", -1);
        }

        // 5. Coda: core_end .. n_layer - 1 (runs once on pass-0 cache)
        for (int il = core_end; il < n_layer; ++il) {
            run_layer(il, inp, mctx_hyb, inp_kpool, false);
        }
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;

    // no output row: only the cache writes, see qwen4exp_mtp_kv_only (the SealKV store keeps the whole graph)
    if (n_outputs == 0 && !cparams.training && inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0 &&
            inp_hyb->get_attn()->mctx->get_sealkv(il) == nullptr && qwen4exp_mtp_kv_only()) {
        build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il, nullptr, true);
        // the (empty) list of output rows is still set as an input
        ggml_build_forward_expand(gf, inp_out_ids);
        return;
    }

    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.d2t) {
        GGML_ASSERT(model.output->ne[1] == model.d2t->ne[0] &&
                "qwen4exp MTP: output LM head dimension must match d2t draft vocabulary size");
        cur = build_lora_mm(model.output, cur);
        cb(cur, "result_output_d2t_raw", -1);

        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_outputs     = cur->ne[1];
        const int64_t n_vocab_full  = (int64_t) model.vocab.n_tokens();

        ggml_tensor * logits = ggml_fill(ctx0,
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab_full, n_outputs), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_outputs),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab_full, n_outputs);
        cb(cur, "result_output", -1);
    } else if (getenv("LLAMA_MODCHIP_MTP_VOCAB_TRIM")) {
        // --mtp-vocab-trim N: only the first N ids (0 = the full head)
        const char * env_trim = getenv("LLAMA_MODCHIP_MTP_VOCAB_TRIM");
        int64_t trim_v = env_trim ? std::atoll(env_trim) : 0;
        const int64_t n_vocab_full = (int64_t) model.vocab.n_tokens();
        const bool is_repacked = model.output->buffer &&
                ggml_backend_buffer_name(model.output->buffer) &&
                std::strstr(ggml_backend_buffer_name(model.output->buffer), "REPACK") != nullptr;
        if (trim_v > 0 && trim_v < n_vocab_full && !is_repacked && (!loras || loras->empty())) {
            trim_v = std::min(((trim_v + 63) / 64) * 64, n_vocab_full);
            if (trim_v < n_vocab_full && model.output->ne[1] >= trim_v) {
                ggml_tensor * head_view = ggml_view_2d(ctx0, model.output,
                        model.output->ne[0], trim_v, model.output->nb[1], 0);
                cur = ggml_mul_mat(ctx0, head_view, cur);
                cb(cur, "result_output_trimmed", -1);
                ggml_tensor * tail = ggml_fill(ctx0,
                        ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_vocab_full - trim_v, cur->ne[1]), -INFINITY);
                cur = ggml_concat(ctx0, cur, tail, 0);
                cb(cur, "result_output", -1);
            } else {
                cur = build_lora_mm(model.output, cur);
                cb(cur, "result_output", -1);
            }
        } else {
            cur = build_lora_mm(model.output, cur);
            cb(cur, "result_output", -1);
        }
    } else {
        // modchip: the draft head scores only the lowest token ids and the special tokens at the top of the vocab; the
        // ids in between get -inf. The target verifies every draft with its full head, so the output does not change,
        // only the draft reads 39% of the 248k-row head (ids < 96k cover 99.2% of measured code/English/Italian text).
        // MODCHIP_MTP_DRAFT_VOCAB=N sets the low range, =0 keeps the full head.
        static const int64_t draft_vocab = [] {
            const char * e = getenv("MODCHIP_MTP_DRAFT_VOCAB");
            return e ? (int64_t) atoll(e) : (int64_t) 98304;
        }();
        const int64_t n_vocab_out = model.output->ne[1];
        int64_t spec0 = n_vocab_out; // first id of the special tokens at the top of the vocab
        while (spec0 > 0 && !model.vocab.is_normal((llama_token) (spec0 - 1))) {
            spec0--;
        }
        const bool plain_head = model.output->type != GGML_TYPE_NVFP4 && loras->empty() &&
            !get_weight_scale(model.output) && !get_input_scale(model.output) &&
            (!hdmd || hdmd->rot.find(model.output) == hdmd->rot.end());
        if (plain_head && draft_vocab > 0 && draft_vocab < spec0 && n_vocab_out == (int64_t) model.vocab.n_tokens()) {
            const int64_t n_tok = cur->ne[1];
            ggml_tensor * w_lo = ggml_view_2d(ctx0, model.output, model.output->ne[0], draft_vocab,
                    model.output->nb[1], 0);
            ggml_tensor * lo   = ggml_mul_mat(ctx0, w_lo, cur);
            prec_policy.apply(lo, model.output);
            llama_sf1bit_mark(lo, true, qwen4exp_draft_sf1bit_k(), &cparams, &model.vocab);
            ggml_tensor * mid  = ggml_fill_inplace(ctx0,
                    ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, spec0 - draft_vocab, n_tok), -INFINITY);
            cur = ggml_concat(ctx0, lo, mid, 0);
            if (spec0 < n_vocab_out) {
                ggml_tensor * w_hi = ggml_view_2d(ctx0, model.output, model.output->ne[0], n_vocab_out - spec0,
                        model.output->nb[1], spec0 * model.output->nb[1]);
                ggml_tensor * hi = ggml_mul_mat(ctx0, w_hi, res->t_embd);
                prec_policy.apply(hi, model.output);
                cur = ggml_concat(ctx0, cur, hi, 0);
            }
        } else {
            cur = build_lora_mm(model.output, cur);
        }
        cb(cur, "result_output", -1);
    }
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                    int64_t   n_seq_tokens,
                    int64_t   n_seqs,
                        int   il) {
    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// modchip: MODCHIP_QSA_MASK: with the attention on the CPU the k-pool (QSA) selection stays on the n_kv-wide mask, which
// the CPU flash attention reads row by row (MODCHIP_FA_QSA_ROWS), instead of the K/V row lists of ggml_flash_attn_ext_rows:
// the row lists made the prefill of a 4K-token prompt 26% slower on an i7-1255U (51.5 -> 37.9 t/s), same KLD.
// 0 = row lists whenever the backend has them, unset/1 = mask on CPU hosts without AVX-512, 2 = mask on every CPU host
static bool mc_qsa_mask_enabled() {
    static const bool on = [] {
        const char * e = getenv("MODCHIP_QSA_MASK");
        const int ev = (e && e[0] != '\0') ? atoi(e) : 1;
        if (ev <= 0) {
            return false;
        }
        if (ev >= 2) {
            return true;
        }
        bool avx512 = false;
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
        auto get_features = reg ? (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features") : nullptr;
        for (const ggml_backend_feature * f = get_features ? get_features(reg) : nullptr; f && f->name; ++f) {
            if (strcmp(f->name, "AVX512") == 0 && strcmp(f->value, "1") == 0) {
                avx512 = true;
            }
        }
        return !avx512;
    }();
    return on;
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(
            const llama_memory_hybrid_idx_context * mctx,
            uint32_t kpool,
            uint32_t max_bypass_pools    = 0,
            bool     allow_prefix_bypass = false,
            int      loop_pass_idx       = -1,
            bool     qsa_mask            = false) :
        mctx(mctx),
        kpool(kpool),
        max_bypass_pools(max_bypass_pools),
        allow_prefix_bypass(allow_prefix_bypass),
        qsa_mask(qsa_mask),
        loop_pass_idx(loop_pass_idx) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (mctx == nullptr) {
            set_input_no_mem(ubatch);
            return;
        }
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos);
        if (prefix_mask) {
            GGML_ASSERT(prefix_mask->buffer != nullptr);
            mctx->set_input_kpool_prefix_mask(prefix_mask, ubatch);
        }
    }

    // the cells are the ubatch tokens, the blocks are kpool consecutive tokens of one sequence
    void set_input_no_mem(const llama_ubatch * ubatch) {
        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t n_pool   = pool_mask->ne[0];

        GGML_ASSERT(n_kv >= n_tokens && pool_mask->ne[1] == n_tokens);

        std::vector<int32_t> pidx(kpool*n_pool, n_kv);
        std::vector<int32_t> tidx((kpool - 1)*n_tokens, n_kv);
        std::vector<int32_t> ppos(4*n_pool, 0);

        std::vector<llama_seq_id> pool_seq;
        std::vector<int32_t>      pool_last; // a block is visible from its last member on

        std::map<llama_seq_id, std::vector<int32_t>> open;
        for (int32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            auto & members = open[s];
            members.push_back(i);

            if ((int64_t) members.size() < kpool) {
                std::copy(members.begin(), members.end(), tidx.begin() + i*(kpool - 1));
                continue;
            }

            const int64_t b = pool_seq.size();
            GGML_ASSERT(b < n_pool);
            std::copy(members.begin(), members.end(), pidx.begin() + b*kpool);
            for (int64_t k = 0; k < 4; ++k) {
                ppos[k*n_pool + b] = ubatch->pos[k*n_tokens + members[0]];
            }
            pool_seq.push_back(s);
            pool_last.push_back(i);
            members.clear();
        }

        std::vector<ggml_fp16_t> mask(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t i = 0; i < n_tokens; ++i) {
            for (size_t b = 0; b < pool_seq.size(); ++b) {
                if (pool_seq[b] == ubatch->seq_id[i][0] && pool_last[b] <= i) {
                    mask[i*n_pool + b] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }

        ggml_backend_tensor_set(pool_mask,    mask.data(), 0, ggml_nbytes(pool_mask));
        ggml_backend_tensor_set(pool_idxs,    pidx.data(), 0, ggml_nbytes(pool_idxs));
        ggml_backend_tensor_set(tail_idxs,    tidx.data(), 0, ggml_nbytes(tail_idxs));
        ggml_backend_tensor_set(new_pool_pos, ppos.data(), 0, ggml_nbytes(new_pool_pos));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // without memory, the shapes depend only on n_tokens
        if (mctx == nullptr) {
            return params.mctx == nullptr && pool_mask->ne[1] == params.ubatch.n_tokens;
        }

        const auto * root = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        if (root == nullptr) {
            return false;
        }
        if (loop_pass_idx >= 0) {
            if ((size_t) loop_pass_idx >= root->get_n_loop_passes()) {
                return false;
            }
            mctx = root->get_loop_pass((size_t) loop_pass_idx);
        } else {
            mctx = root;
        }

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const uint32_t n_pool_cur  = mctx->get_n_kpool();
        const bool     want_prefix = allow_prefix_bypass && params.cparams.causal_attn
                                     && n_pool_cur > 0 && (n_pool_cur - 1 <= max_bypass_pools);

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == (int64_t) n_pool_cur;
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();
        // enforce exact bypass topology & active stream count match across ubatches (N1/M8)
        res &= ((prefix_mask != nullptr) == want_prefix);
        res &= (n_stream_active == mctx->get_attn()->get_n_stream_active());
        res &= n_group           == sel_group(params.cparams, params.ubatch, qsa_mask, mctx);

        return res;
    }

    // length of the cell lists in whole flash attention tiles: n_group times one token's selection, which bounds the
    // union of the group's picked blocks plus each token's own tail. a list then takes the same bytes at every group
    // size, so the prompt-size reserve graph covers them all
    static uint32_t n_sel_rows(uint32_t n_sel, uint32_t n_group) {
        return n_group*GGML_PAD(n_sel, 256);
    }

    // tokens per cell list, 0 for the n_kv-wide mask: flash attention reads only the listed rows, so the other
    // sequences of a unified cache cost nothing
    // with few tokens per sequence (decode, drafts) each token has its own list, a prompt shares one list per 8 tokens,
    // the query tile of the flash attention kernels
    // every graph takes the lists, at any cache size: a graph of another shape replaces the reserved allocation, and
    // the growing graphs of a prompt then re-plan it at every ubatch
    static uint32_t sel_group(const llama_cparams & cparams, const llama_ubatch & ubatch, bool qsa_mask,
                              const llama_memory_hybrid_idx_context * mctx_hyb = nullptr) {
        if (qsa_mask || !cparams.flash_attn || !cparams.fused_kv_rows || !cparams.fused_top_k_mask) {
            return 0;
        }
        if (mctx_hyb && mctx_hyb->get_attn() && mctx_hyb->get_attn()->has_sealkv()) {
            return 0;
        }
        return ubatch.n_tokens <= 8*ubatch.n_seqs_unq && ubatch.n_tokens <= 64 ? 1 : 8;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * prefix_mask   = nullptr; // [n_kv, n_tokens] causal mask in QSA cell order (PR #33873)
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    const uint32_t max_bypass_pools;
    const bool     allow_prefix_bypass;
    const bool     qsa_mask; // modchip: see mc_qsa_mask_enabled
    int loop_pass_idx = -1;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
    uint32_t n_stream_active = 1;
    uint32_t n_group = 0; // see sel_group
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(
        const llama_memory_hybrid_idx_context * mctx_hyb, int loop_pass_idx) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();
    const uint32_t max_bypass_pools = hparams.indexer_top_k / kpool;
    const char *   env_no_bypass    = std::getenv("LLAMA_MODCHIP_QSA_NO_BYPASS");
    const bool     allow_bypass     = hparams.indexer_kpool_by_order
                                      && !(env_no_bypass && env_no_bypass[0] != '\0' && env_no_bypass[0] != '0');

    // modchip: the QSA layers attend on the CPU when their query projection lives there
    bool qsa_on_cpu = false;
    for (int il = 0; il < n_layer; ++il) {
        if (model.layers[il].index_q_proj != nullptr) {
            qsa_on_cpu = mc_buffer_on_cpu(model.layers[il].wq);
            break;
        }
    }
    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool, max_bypass_pools, allow_bypass, loop_pass_idx,
            qsa_on_cpu && mc_qsa_mask_enabled());

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->n_kv            = mctx_idx->get_n_kv();
    inp->n_new           = mctx_hyb->get_n_kpool_new();
    inp->n_stream_active = mctx_hyb->get_attn()->get_n_stream_active();
    // Upstream llama.cpp PR #33873 (abdelkareemkobo): when every live k-pool fits inside indexer_top_k,
    // top-k selection retains all causal cells, so we can supply an exact prefix mask directly.
    if (allow_bypass && cparams.causal_attn && n_pool > 0 && n_pool - 1 <= max_bypass_pools) {
        const ggml_type type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
        inp->prefix_mask = ggml_new_tensor_2d(ctx0, type, inp->n_kv, n_tokens);
        ggml_set_input(inp->prefix_mask);
    }
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;
    inp->n_group = llm_graph_input_kpool::sel_group(cparams, ubatch, inp->qsa_mask, mctx_hyb);

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// same inputs without memory: one block per kpool tokens, new_pool_pos holds the position of each block
llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool_no_mem() {
    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = std::max<uint32_t>(n_tokens / kpool, 1);

    auto inp = std::make_unique<llm_graph_input_kpool>(nullptr, kpool, 0, false);

    inp->pool_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask    = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_pool);
    for (ggml_tensor * t : { inp->pool_idxs, inp->pool_mask, inp->tail_idxs, inp->new_pool_pos }) {
        ggml_set_input(t);
        ggml_build_forward_expand(gf, t);
    }

    // padded as build_attn_inp_no_cache() does, the padded cells are never selected
    inp->n_kv  = GGML_PAD(n_tokens, 256);
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// the cells that ggml_top_k_mask keeps, as one list per group of n_group rows for ggml_flash_attn_ext_rows
// internal op "ggml_internal_top_k_rows", see ggml_compute_forward_top_k_rows in ggml-cpu/ops.cpp
//
// top_k, score, blocks, extra: as in ggml_top_k_mask
// type I32: [n_res, ceil(ne1/n_group), ne2, ne3] the cells of the picks that are live in any row of the group, in pick
//           order, then the extra cells of each row of the group, then padding. dead picks, cells out of [0, n_kv)
//           and the padding are -1
// F16, F32: [n_res, ceil(ne1/n_group)*n_group, ne2, ne3] the mask of each row over its group's list: 0 where the entry
//           is a cell of a live pick of the row or one of its own extra cells, else -inf. the rows past ne1 that
//           complete the last group are -inf
// a cell that is listed twice is attended twice, the picks and the extra cells of a row must not overlap
static ggml_tensor * qsa_top_k_rows(
        ggml_context * ctx,
         ggml_tensor * top_k,
         ggml_tensor * score,
         ggml_tensor * blocks,
         ggml_tensor * extra,
             int64_t   n_kv,
             int64_t   n_res,
             int64_t   n_group,
           ggml_type   type) {
    GGML_ASSERT(type == GGML_TYPE_I32 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32 && score->type == GGML_TYPE_F32);
    GGML_ASSERT(blocks->type == GGML_TYPE_I32 && extra->type == GGML_TYPE_I32);
    GGML_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    GGML_ASSERT(extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]);
    GGML_ASSERT(blocks->ne[1] == score->ne[0] && blocks->ne[2] == 1 && blocks->ne[3] == 1);
    GGML_ASSERT(n_kv > 0 && n_kv <= INT32_MAX);
    // a group marks its rows in the bits of one 32-bit word per pick
    GGML_ASSERT(n_group >= 1 && n_group <= 32);
    GGML_ASSERT(n_res >= std::min(blocks->ne[1], n_group*top_k->ne[0])*blocks->ne[0] + n_group*extra->ne[0]);

    const int64_t n_grp1 = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t ne1    = type == GGML_TYPE_I32 ? n_grp1 : n_grp1*n_group;

    ggml_tensor * args[] = { top_k, score, blocks, extra };
    ggml_tensor * res = ggml_custom_4d(ctx, type, n_res, ne1, top_k->ne[2], top_k->ne[3], args, 4,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));

    return res;
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
// returns the selection mask over the n_kv cells, or with row lists (inp_kpool->n_group > 0) the mask of each row
// over its group's list, and sets *sel_rows to the lists
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor **                          sel_rows,
        int                                     il,
        bool                                    kv_only) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
    // the older pools come from the rows earlier ubatches wrote
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
    if (kv_only) {
        // set_input fills the prefix mask when the graph input has one
        if (inp_kpool->prefix_mask) {
            ggml_build_forward_expand(gf, inp_kpool->prefix_mask);
        }
        return nullptr;
    }
    // Upstream llama.cpp PR #33873 (abdelkareemkobo): keep raw & pooled keys valid for exact transitions
    // past indexer_top_k, while bypassing indexer Q projection, scoring, top-k, and mask scatter.
    if (inp_kpool->prefix_mask) {
        cb(inp_kpool->prefix_mask, "indexer_sel", il);
        return inp_kpool->prefix_mask;
    }

    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    // modchip: only the indexer reads the gathered keys; on the CPU it reads them from the KV storage (MODCHIP_LI_LAZY)
    ggml_tensor * pooled_lazy = nullptr;
    if (mc_buffer_on_cpu(pooled->src[0]) && mc_buffer_on_cpu(model.layers[il].index_q_proj)) {
        ((int32_t *) pooled->op_params)[15] = 0x4D434C47;
        pooled_lazy = pooled;
    }
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);

    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, sel_rows, il, pooled_lazy);
}

// same as build_qsa_sel, without memory: the ubatch holds the whole sequence
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel_no_mem(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_mask->ne[0];

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // zero rows up to the n_kv sentinel of the padded blocks
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_pad(ctx0, k_raw, 0, inp_kpool->n_kv + 1 - n_tokens, 0, 0);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * rows = ggml_get_rows(ctx0, k_raw, ggml_reshape_1d(ctx0, inp_kpool->pool_idxs, kpool*n_pool));
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_pool);

    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_pool, rows->nb[2], i*rows->nb[1]);
        pooled = pooled ? ggml_add(ctx0, pooled, slice) : ggml_cont(ctx0, slice);
    }
    pooled = ggml_scale(ctx0, pooled, 1.0f/(float) kpool);
    pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    pooled = build_rope(pooled, inp_kpool->new_pool_pos, il);
    cb(pooled, "indexer_k", il);

    // n_group is 0 without memory, so there are no row lists
    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, nullptr, il);
}

// score the pooled keys [idx_dim, 1, n_pool], keep the top blocks and the tail
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_mask(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           pooled,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        ggml_tensor **          sel_rows,
        int                     il,
        ggml_tensor *           pooled_lazy) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = pooled->ne[2];

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    if (pooled_lazy != nullptr) {
        // the lazy indexer reads the gather's row indices itself (the GET_ROWS is skipped): keep them alive until it
        // runs, or the graph allocator may hand their memory to a node after the GET_ROWS (garbage rows, assert)
        score->src[4] = pooled_lazy->src[1];
    }
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (inp_kpool->n_group > 0) {
        GGML_ASSERT(sel_rows != nullptr);
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        const int64_t n_group = inp_kpool->n_group;
        const int64_t n_res   = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group);

        *sel_rows = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, GGML_TYPE_I32); // [n_res, n_groups]
        cb(*sel_rows, "indexer_sel_rows", il);

        ggml_tensor * sel = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, type_mask); // [n_res, n_groups*n_group]
        cb(sel, "indexer_sel", il);

        // probed with the row-list attention: a backend without the op keeps the mask path
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, *sel_rows, il});
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sel,       il});

        return sel;
    }

    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        ggml_tensor *             sel_rows,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    const auto * mctx_cur = inp->mctx;

    modchip_sealkv_layer * skv = (!cparams.training && k_cur && v_cur && sel)
                               ? mctx_cur->get_sealkv(il) : nullptr;
    if (skv) {
        ggml_build_forward_expand(gf, q_cur);
        ggml_build_forward_expand(gf, v_cur);
        ggml_build_forward_expand(gf, k_cur);

        const int64_t n_stream = (int64_t) mctx_cur->get_n_stream_active();
        GGML_ASSERT(sel->ne[0] == (int64_t) mctx_cur->get_n_kv() && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        ggml_tensor * cur = build_attn_sealkv(
                skv, q_cur, k_cur, v_cur,
                inp->get_k_idxs(),
                sel, nullptr, nullptr,
                kq_scale);
        cb(cur, "kqv_out", il);
        return cur;
    }

    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = nullptr;
    if (sel_rows) {
        // one slice per group of tokens over the group's list of cells, K/V are shared by the slices
        const int64_t n_group  = sel->ne[1]/sel_rows->ne[1];
        const int64_t n_tokens = q->ne[2];
        GGML_ASSERT(k->ne[3] == 1 && sel->ne[1] == n_group*sel_rows->ne[1]);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], n_group, 1, sel_rows->ne[1]);
        cb(sel, "kq_mask_qsa", il);

        // pad the queries to whole groups, the padding rows see no cells and are dropped
        // decode pads by 0 rows: every graph then has the nodes of the reserved prompt graph and reuses its allocation,
        // where a view of q in place of the pad would let q's memory be reused before the attention reads it
        q = ggml_pad(ctx0, q, 0, 0, n_group*sel_rows->ne[1] - n_tokens, 0);
        cb(q, "q_qsa", il);

        cur = build_attn_mha(q, k, v, sel, sel_rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
        cur = ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[1], 0);
    } else {
        // the selection replaces the kq_mask: split it into the streams of the K view
        const int64_t n_stream = k->ne[3];
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        cur = build_attn_mha(q, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il,
        ggml_tensor *             crop_ids,
        bool                      kv_only) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;
    GGML_ASSERT(!kv_only || qsa);

    ggml_tensor * sel_rows = nullptr;
    ggml_tensor * sel = nullptr;
    if (qsa) {
        sel = mctx_hyb ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, &sel_rows, il, kv_only) : build_qsa_sel_no_mem(inp_kpool, cur, inp_pos, il);
    }

    // Each query head packs the query and gate together.
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (kv_only) {
        // the K and V rows as build_attn_qsa stores them; the Q nodes built above stay out of the graph
        const auto * mctx_cur = inp->mctx;
        if (inp->self_k_rot[il]) {
            Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp->self_k_rot[il]);
        }
        if (inp->self_v_rot[il]) {
            Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp->self_v_rot[il]);
        }
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
        return nullptr;
    }

    if (inp == nullptr) {
        // no memory: the selection is the mask over the tokens of the ubatch, padded to n_kv
        GGML_ASSERT(sel != nullptr);
        const int64_t n_kv_pad = sel->ne[0] - Kcur->ne[2];
        Kcur = ggml_pad(ctx0, Kcur, 0, 0, n_kv_pad, 0);
        Vcur = ggml_pad(ctx0, Vcur, 0, 0, n_kv_pad, 0);
        cur = build_attn_mha(Qcur, Kcur, Vcur, sel, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
    } else if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, sel_rows, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    if (crop_ids) {
        // Early token crop on last layer before gate_sigmoid + wo projection (saves (n_tokens - n_outputs) projections);
        // the gate is a strided view of Qcur_full here, so it is made contiguous for the row gather
        cur  = ggml_get_rows(ctx0, cur, crop_ids);
        gate = ggml_get_rows(ctx0, ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens), crop_ids);
        gate = ggml_reshape_3d(ctx0, gate, n_embd_head, n_head, gate->ne[1]);
    }

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, cur->ne[1]);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, cur->ne[2]);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp ? inp->mctx : nullptr;

    // without memory, the ubatch is one sequence that starts from a zero state
    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(!inp || ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, n_seq_tokens, n_seqs, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur ? mctx_cur->get_r_l(il) : nullptr;
    ggml_tensor * ssm_states_all  = mctx_cur ? mctx_cur->get_s_l(il) : nullptr;

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    // modchip: CONCAT, SSM_CONV and SILU next to each other and the conv state stored from qkv_mixed, so the CPU
    // backend can compute the conv from the token-major qkv_mixed (MODCHIP_CONV_CONCAT_FUSE, bit-identical)
    const bool conv_concat_fuse = llama_qwen4exp_conv_concat_fuse() && !cparams.rs_replay;
    // modchip: with rs_replay the same fusion, from the window and qkv_mixed (build_conv_state_replay_x)
    const bool conv_replay_x = llama_qwen4exp_conv_concat_fuse() && cparams.rs_replay && conv_kernel_size == 4 &&
            conv_states_all->ne[0] == conv_channels*(conv_kernel_size - 1 + cparams.n_rs_seq + 1);
    ggml_tensor * conv_win = nullptr;
    ggml_tensor * conv_input = conv_replay_x
            ? build_conv_state_replay_x(inp, conv_states_all, qkv_mixed, conv_kernel_size - 1, conv_channels, il, &conv_win)
            : build_conv_state_at(inp, conv_states_all, qkv_mixed, conv_kernel_size - 1, conv_channels, il, !conv_concat_fuse);

    ggml_tensor * state = nullptr;
    if (inp) {
        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    } else {
        state = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hparams.n_embd_s()*n_seqs), 0.0f);
    }
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    if (conv_concat_fuse) {
        ggml_build_forward_expand(gf, conv_output_silu);
        build_conv_state_store_from_x(inp, conv_states_all, conv_input, qkv_mixed, conv_kernel_size - 1);
    } else if (conv_replay_x) {
        // the store after the conv: window and qkv_mixed stay alive through it, so the conv output is never put on them
        ggml_build_forward_expand(gf, conv_output_silu);
        build_conv_state_replay_store(inp, conv_states_all, conv_win, qkv_mixed, conv_kernel_size - 1, conv_channels);
    }

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (inp) {
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else {
        output = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state).first;
    }

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    static int env_moe_top_k = -1;
    if (env_moe_top_k < 0) {
        const char * env = std::getenv("LLAMA_MOE_TOP_K");
        env_moe_top_k = (env && std::atoi(env) > 0) ? std::atoi(env) : 0;
    }
    const uint32_t eff_expert_used = (env_moe_top_k > 0)
        ? (uint32_t) std::min<int>(std::max<int>(env_moe_top_k, 1), (int) n_expert_used)
        : n_expert_used;

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,  nullptr,
            model.layers[il].ffn_up_exps,   nullptr,
            model.layers[il].ffn_gate_exps, nullptr,
            model.layers[il].ffn_down_exps, model.layers[il].ffn_down_exps_b,
            nullptr,
            n_expert, eff_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

// modchip: one long-lived thread runs the background PLE gathers in order. std::async started a thread for every ubatch
// (~0.4 ms on Windows) and its future joins that thread in get(), so the wait node paid for the thread exit (median
// 0.15 ms, up to ~0.8 ms in an MTP verify) even when the rows were ready long before. The jobs complete promises, whose
// futures wait on the shared state only. The thread is never joined (it sleeps on the condition variable at exit).
// MODCHIP_PLE_WORKER=0 goes back to std::async.
class llm_ple_gather_worker {
public:
    static llm_ple_gather_worker & get() {
        static llm_ple_gather_worker * w = new llm_ple_gather_worker(); // leaked on purpose, see above
        return *w;
    }

    void submit(std::function<void()> job) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            jobs.push_back(std::move(job));
        }
        cv.notify_one();
    }

private:
    llm_ple_gather_worker() {
        std::thread([this] { run(); }).detach();
    }

    void run() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv.wait(lock, [this] { return !jobs.empty(); });
                job = std::move(jobs.front());
                jobs.pop_front();
            }
            job();
        }
    }

    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::function<void()>> jobs;
};

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() {
        // a gather on the worker still writes buf
        if (pending.valid()) {
            pending.wait();
        }
        if (pending_prefetch.valid()) {
            pending_prefetch.wait();
        }
    }

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = params.mctx ? static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn() : nullptr;
        const int64_t n = (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
        return rows ? rows->ne[0] == n : data->ne[1] == n;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]
    ggml_tensor * data = nullptr;   // F32 [ple_head_dim, ple_n_heads * n_tokens], filled by wait_copy() with the direct reader

    llama_ple_reader * reader = nullptr;
    std::vector<float> buf;

    // modchip: the direct reader gathers in the background (MODCHIP_PLE_ASYNC=0: in set_input). The rows are needed
    // only at the first PLE layer, where the wait_copy() node waits for them, so the reads overlap the layers before it.
    std::shared_future<bool> pending;
    std::shared_future<void> pending_prefetch;

    void hash_rows(const llama_ubatch & ub, const std::vector<llama_token> & prv, std::vector<int32_t> & idx) const;
    void prefetch_next();

    static void wait_copy(ggml_tensor * dst, int ith, int nth, void * userdata) {
        auto * self = (llm_graph_input_qwen4exp_ple *) userdata;
        GGML_ASSERT(self->pending.valid() && self->pending.get() && "direct PLE read failed");
        const int64_t nr  = ggml_nrows(dst);
        const int64_t dr  = (nr + nth - 1) / nth;
        const int64_t ir0 = dr * ith;
        const int64_t ir1 = std::min(ir0 + dr, nr);
        if (ir0 < ir1) {
            GGML_ASSERT((int64_t) self->buf.size() == ggml_nelements(dst));
            memcpy((char *) dst->data + ir0 * dst->nb[1], self->buf.data() + ir0 * dst->ne[0], (ir1 - ir0) * dst->nb[1]);
        }
    }

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok), or in the ubatch if there is no memory
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
    std::vector<llama_token> prev_next;
};

// the table rows of one token (one per head) from its n-gram window: ctx[0] the token, ctx[s] the predecessor s back
static void qwen4exp_ple_window_rows(const llama_hparams & hparams, const int64_t * ctx, int32_t * rows) {
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    for (int64_t n = 2; n <= n_gram; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
        for (int64_t j = 1; j < n; ++j) {
            mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
        }
        const int64_t base = (n - 2) * per_gram;
        for (int64_t g = 0; g < per_gram; ++g) {
            const int64_t h_i = base + g;
            rows[h_i] = (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
        }
    }
}

// the table row of every (token, head) of ub, from the predecessors in prv (n_gram - 1 per token, oldest first)
void llm_graph_input_qwen4exp_ple::hash_rows(const llama_ubatch & ub, const std::vector<llama_token> & prv,
        std::vector<int32_t> & idx) const {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ub.token || (ub.is_mixed() && ub.type[k]);
        return is_embd ? img_tok : ub.token[k];
    };

    const int64_t n_tokens = ub.n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    idx.resize(n_heads * n_tokens);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prv[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prv[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        qwen4exp_ple_window_rows(hparams, ctx.data(), idx.data() + i * n_heads);
    }
}

// modchip: the rows of tokens that a coming decode will hold (the verify batch of the MTP drafts), read into the row
// cache on the gather worker while the drafts are computed, so that the gather of the verify batch hits the cache
// instead of waiting for the reads at the first PLE layer. The predecessors come from the given tokens.
void llama_qwen4exp_ple_prefetch(const llama_model & model, const llama_token * tokens, int32_t n_tokens, int32_t n_new) {
    static const bool enabled = [] {
        const char * e = getenv("MODCHIP_PLE_PREFETCH_DRAFT");
        return !(e && e[0] != '\0' && atoi(e) == 0);
    }();
    std::shared_ptr<llama_ple_reader> rd = model.ple_reader; // created by the first graph that uses the direct reader
    if (!enabled || !rd || !rd->ok) {
        return;
    }
    const auto & hparams = model.hparams;
    const int64_t n_gram  = hparams.ple_ngram_size;
    const int64_t n_heads = hparams.ple_n_heads;
    const int64_t eos     = hparams.ple_eos_token_id;

    std::vector<int32_t> idx(n_heads * n_new);
    std::vector<int64_t> ctx(n_gram);
    for (int32_t k = 0; k < n_new; ++k) {
        const int32_t i = n_tokens - n_new + k;
        // as hash_rows(): a missing predecessor or an EOS before the token cuts the window
        ctx[0] = tokens[i];
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            const llama_token t = (cut || i - s < 0) ? LLAMA_TOKEN_NULL : tokens[i - s];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        qwen4exp_ple_window_rows(hparams, ctx.data(), idx.data() + k * n_heads);
    }

    llm_ple_gather_worker::get().submit([rd, idx = std::move(idx)]() {
        try {
            rd->prefetch(idx.data(), idx.size());
        } catch (...) {
            // a hint only: the gather of the decode reads what is missing
        }
    });
}

// modchip: a prefill split into several ubatches knows the next ubatch already. Its rows are paged into the reader's
// row cache on the worker, after this ubatch's gather and while this ubatch computes, so the next gather mostly hits
// the cache instead of waiting for the reads at the first PLE layer (layer 1: only layer 0 overlaps them).
// The rows are a guess (predecessors inside the next ubatch come from it, the others from the KV cells, which hold
// everything up to this ubatch); the next set_input() computes its own rows as always, so a wrong guess costs reads
// only. MODCHIP_PLE_PREFETCH_NEXT=0 turns it off.
void llm_graph_input_qwen4exp_ple::prefetch_next() {
    static const bool enabled = [] {
        const char * e = getenv("MODCHIP_PLE_PREFETCH_NEXT");
        return !(e && atoi(e) == 0);
    }();
    const llama_ubatch * nub = enabled ? mctx->peek_ubatch(1) : nullptr;
    if (!nub || !nub->token || nub->is_mixed() || nub->n_tokens == 0) {
        return;
    }
    const int64_t n      = nub->n_tokens;
    const int64_t n_prev = model.hparams.ple_ngram_size - 1;
    for (int64_t i = 0; i < n; ++i) {
        if (nub->n_seq_id[i] != 1) {
            return;
        }
    }

    mctx->get_prev_tokens(*nub, n_prev, prev_next);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t s = 1; s <= n_prev && s <= i; ++s) {
            if (nub->seq_id[i - s][0] == nub->seq_id[i][0] && nub->pos[i - s] == nub->pos[i] - (llama_pos) s) {
                prev_next[i*n_prev + (n_prev - s)] = nub->token[i - s];
            }
        }
    }

    std::vector<int32_t> idx;
    hash_rows(*nub, prev_next, idx);

    auto done = std::make_shared<std::promise<void>>();
    pending_prefetch = done->get_future().share();
    llm_ple_gather_worker::get().submit([reader = reader, done, idx = std::move(idx)]() {
        try {
            reader->prefetch(idx.data(), idx.size());
        } catch (...) {
            // a guess only: the gather of the next ubatch reads what is missing
        }
        done->set_value();
    });
}

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_prev   = model.hparams.ple_ngram_size - 1;

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    if (mctx) {
        // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
        mctx->get_prev_tokens(*ubatch, n_prev, prev);
    } else {
        // the ubatch holds the whole sequences, in order (an embd position stands in as in hash_rows)
        const llama_token img_tok = model.hparams.ple_image_token_id != 0
            ? (llama_token) model.hparams.ple_image_token_id
            : (llama_token) model.hparams.ple_eos_token_id;
        auto tok_of = [&](int64_t k) -> llama_token {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
            return is_embd ? img_tok : ubatch->token[k];
        };
        prev.assign(n_tokens*n_prev, LLAMA_TOKEN_NULL);
        std::map<llama_seq_id, std::vector<llama_token>> hist;
        for (int64_t i = 0; i < n_tokens; ++i) {
            auto & h = hist[ubatch->seq_id[i][0]];
            std::copy(h.begin(), h.end(), prev.begin() + i*n_prev + (n_prev - (int64_t) h.size()));
            h.push_back(tok_of(i));
            if ((int64_t) h.size() > n_prev) {
                h.erase(h.begin());
            }
        }
    }

    std::vector<int32_t> idx;
    hash_rows(*ubatch, prev, idx);

    if (data) {
        static const bool async = [] {
            const char * e = getenv("MODCHIP_PLE_ASYNC");
            return !(e && atoi(e) == 0);
        }();
        if (pending.valid()) {
            pending.wait(); // the previous ubatch's gather still owns buf (only if its graph never ran)
        }
        buf.resize(ggml_nelements(data));
        static const bool use_worker = [] {
            const char * e = getenv("MODCHIP_PLE_WORKER");
            return !(e && atoi(e) == 0);
        }();
        if (async && use_worker) {
            auto done = std::make_shared<std::promise<bool>>();
            pending = done->get_future().share();
            llm_ple_gather_worker::get().submit([this, done, idx = std::move(idx)]() {
                try {
                    done->set_value(reader->gather(idx.data(), idx.size(), buf.data()));
                } catch (...) {
                    done->set_exception(std::current_exception()); // as std::async: rethrown by get()
                }
            });
            prefetch_next();
        } else if (async) {
            pending = std::async(std::launch::async, [this, idx = std::move(idx)]() {
                return reader->gather(idx.data(), idx.size(), buf.data());
            }).share();
        } else {
            std::promise<bool> done;
            done.set_value(reader->gather(idx.data(), idx.size(), buf.data()));
            pending = done.get_future().share();
        }
        return;
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il,
        bool                 store) {
    // without memory, the history is zero
    if (inp == nullptr) {
        ggml_tensor * state = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, state_cols, channels, x->ne[2]), 0.0f);
        return ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);
    }
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    if (store) {
        build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);
    }

    return conv_input;
}

// modchip: the rs_replay conv window of build_conv_state_replay ([window | new tokens], window = the history columns
// after the kept pending tokens) built as concat(transpose(window), transpose(x), 0) instead of a channels-first concat
// and a transposed copy: CONCAT, SSM_CONV and SILU then sit next to each other and the CPU backend computes the conv
// from the token-major x and window (MODCHIP_CONV_CONCAT_FUSE). Same values; the history store comes after the conv.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_replay_x(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              n_conv,
        int64_t              channels,
        int                  il,
        ggml_tensor **       win_out) {
    const int64_t n_hist       = n_conv + cparams.n_rs_seq + 1;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(conv_states_all->ne[0] == channels*n_hist);
    GGML_ASSERT(x->ne[0] == channels && x->ne[1] == n_seq_tokens && x->ne[2] == n_seqs);
    GGML_ASSERT(n_conv <= inp->n_conv);

    ggml_tensor * hist_rows = build_rs(inp, conv_states_all, conv_states_all->ne[0], n_seqs);
    ggml_tensor * hist = ggml_reshape_3d(ctx0, hist_rows, channels, n_hist, n_seqs);
    cb(hist, "conv_hist", il);

    ggml_tensor * win_cols = n_conv == inp->rep_cols_r->ne[0] ? inp->rep_cols_r : inp->rep_cols_p;
    GGML_ASSERT(win_cols && win_cols->ne[0] == n_conv);

    ggml_tensor * win = ggml_get_rows(ctx0, hist, win_cols); // [channels, n_conv, n_seqs]
    *win_out = win;

    ggml_tensor * conv_input = ggml_concat(ctx0, ggml_transpose(ctx0, win), ggml_transpose(ctx0, x), 0);
    cb(conv_input, "conv_input", il);
    return conv_input;
}

// modchip: the history store of build_conv_state_replay from the window and x ([window | x] has the same columns as
// its cols): keep leaves the new tokens pending behind the window, else the last n_conv columns are committed
void llama_model_qwen4exp::graph::build_conv_state_replay_store(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        win,
        ggml_tensor *        x,
        int64_t              n_conv,
        int64_t              channels) {
    const int64_t n_hist       = n_conv + cparams.n_rs_seq + 1;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const auto    kv_head      = inp->mctx->get_head();

    // same rule as rs_replay_keep in delta-net-base.cpp
    const bool    keep  = n_seq_tokens >= 2 && n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1;
    const int64_t n_dst = keep ? n_conv + n_seq_tokens : n_conv;
    const int64_t s0    = n_conv + n_seq_tokens - n_dst; // first column of [window | x] to store
    const int64_t n_w   = std::max<int64_t>(0, n_conv - s0); // columns from the window

    ggml_tensor * hist_all = ggml_reshape_3d(ctx0, conv_states_all, channels, n_hist, conv_states_all->ne[1]);
    const size_t  base     = kv_head*hist_all->nb[2];

    ggml_build_forward_expand(gf, ggml_cpy(ctx0,
            ggml_view_3d(ctx0, win, channels, n_w, n_seqs, win->nb[1], win->nb[2], (n_conv - n_w)*win->nb[1]),
            ggml_view_3d(ctx0, hist_all, channels, n_w, n_seqs, hist_all->nb[1], hist_all->nb[2], base)));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0,
            ggml_view_3d(ctx0, x, channels, n_dst - n_w, n_seqs, x->nb[1], x->nb[2], (s0 + n_w - n_conv)*x->nb[1]),
            ggml_view_3d(ctx0, hist_all, channels, n_dst - n_w, n_seqs, hist_all->nb[1], hist_all->nb[2],
                base + n_w*hist_all->nb[1])));
}

// modchip: the store reads the last columns of conv_input = concat(state, transpose(x)): with no rollback slots
// [n, n + state_cols), with K = n_rs_seq + 1 slots the windows over [n - (min(n, K) - 1), n + state_cols). When n is at
// least min(n, K) + state_cols they all come from x, so the store takes a copy of those columns of x (same values) and
// conv_input is left to the conv alone (the CPU backend then computes CONCAT + SSM_CONV + SILU from x directly).
void llama_model_qwen4exp::graph::build_conv_state_store_from_x(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        conv_input,
        ggml_tensor *        x,
        int64_t              state_cols) {
    const int64_t n = x->ne[1];
    const int64_t m = std::min<int64_t>(n, (int64_t) cparams.n_rs_seq + 1);
    if (n - m < state_cols || x->ne[0] != conv_input->ne[1] || x->ne[2] != conv_input->ne[2]) {
        build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);
        return;
    }
    // conv_input columns [n - m, n + state_cols) = x tokens [n - m - state_cols, n)
    ggml_tensor * xt = ggml_view_3d(ctx0, x, x->ne[0], m + state_cols, x->ne[2], x->nb[1], x->nb[2],
            (size_t) (n - m - state_cols)*x->nb[1]);
    ggml_tensor * tail = ggml_cont(ctx0, ggml_transpose(ctx0, xt)); // [m + state_cols, channels, n_seqs]
    build_conv_state_store(inp, conv_states_all, tail, state_cols, 0);
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb ? mctx_hyb->get_attn() : nullptr);

    ggml_tensor * emb = nullptr;
    ple_inp->reader = llama_ple_reader_get(model.ple_reader, model.ple_direct_path, model.ple_direct_offs, model.per_layer_tok_embd);
    if (ple_inp->reader) {
        // the rows arrive already gathered, so the table never enters the graph; a node with no sources lands right
        // before its first consumer (the first PLE layer), and waits there for the background gather
        ple_inp->data = ggml_custom_4d(ctx0, GGML_TYPE_F32, hparams.ple_head_dim, n_heads * n_tokens, 1, 1,
                nullptr, 0, llm_graph_input_qwen4exp_ple::wait_copy, GGML_N_TASKS_MAX, ple_inp.get());
        emb = ple_inp->data;
        res->add_input(std::move(ple_inp));
    } else {
        ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
        ggml_set_input(ple_inp->rows);
        ggml_tensor * rows = ple_inp->rows;
        res->add_input(std::move(ple_inp));

        // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
        emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    }
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    // without memory, the ubatch is one sequence
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp ? inp->mctx->get_p_l(il) : nullptr,
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;

    ggml_tensor * conv_out;
    if (cparams.fused_conv_2d_dw) {
        // each channel is an image of one row, so the direct depthwise conv does the whole convolution in one op
        ggml_tensor * img = ggml_reshape_4d(ctx0, padded, padded->ne[0], 1, hc_dim, n_seqs);
        ggml_tensor * knl = ggml_reshape_4d(ctx0, w, kern, 1, 1, hc_dim);
        ggml_tensor * y   = ggml_conv_2d_dw_direct(ctx0, knl, img, 1, 1, 0, 0, dil, 1);
        res->add_fused_node({LLM_FUSED_OP_CONV_2D_DW, y, il});

        // [n_seq_tokens, hc_dim, n_seqs] -> [hc_dim, n_seq_tokens, n_seqs]
        conv_out = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, y, n_seq_tokens, hc_dim, n_seqs)));
    } else {
        // some backends have no dilated depthwise conv, so they keep the im2col + mul_mat form
        ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
        ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
        ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
        ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
        conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
