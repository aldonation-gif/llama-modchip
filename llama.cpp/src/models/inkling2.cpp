#include "models.h"
#include "../llama-memory-hybrid-iswa.h"
#include "../llama-inkling2-fused.h"

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    prec_policy.set_acc(output, GGML_PREC_F32);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, TENSOR_NO_SCALE);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_embd_head*n_head}, 0);
        layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head*n_head}, 0);

        layer.attn_q_clip    = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP,    "weight", i), {n_embd_head, n_head}, 0);
        layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);

        // relative-position bias
        layer.attn_rel      = create_tensor(tn(LLM_TENSOR_ATTN_REL,      "weight", i), {n_embd, n_rel*n_head}, 0);
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent}, TENSOR_NO_SCALE);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, TENSOR_NO_SCALE);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, TENSOR_NO_SCALE);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

llama_model::memory_layers llama_model_inkling2::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;

    res.attn = [](uint32_t) { return true; };
    res.recr = [](uint32_t) { return true; };

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold, ggml_tensor * tau_mul) {
    if (layer_on_cpu && modchip_ink2::fusion_enabled(1) &&
        modchip_ink2::tensor_on_cpu(cur) &&
        modchip_ink2::tensor_on_cpu(scale) &&
        modchip_ink2::tensor_on_cpu(tau_mul) &&
        cur->type == GGML_TYPE_F32 &&
        (!scale || scale->type == GGML_TYPE_F32) &&
        (!tau_mul || tau_mul->type == GGML_TYPE_F32)) {
        ggml_tensor * args[3] = { cur, nullptr, nullptr };
        int n_args    = 1;
        int scale_idx = -1;
        int tau_idx   = -1;
        if (scale) {
            scale_idx = n_args;
            args[n_args++] = scale;
        }
        if (tau_mul) {
            tau_idx = n_args;
            args[n_args++] = tau_mul;
        }
        const int64_t nrows   = cur->ne[1] * cur->ne[2] * cur->ne[3];
        const int     n_tasks = modchip_ink2::choose_n_tasks(cur->ne[0] * nrows, nrows);
        if (modchip_ink2::clip_inplace_enabled() && ggml_is_contiguous(cur)) {
            // modchip: in place, the Q/K/R input has no other reader; src[0] stays cur, so the indices hold
            return ggml_custom_inplace(ctx0, cur, args + 1, n_args - 1, modchip_ink2::fused_clip_op, n_tasks,
                                       modchip_ink2::intern_clip_params(threshold, scale_idx, tau_idx));
        }
        return ggml_custom_4d(
                ctx0, GGML_TYPE_F32,
                cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3],
                args, n_args,
                modchip_ink2::fused_clip_op,
                n_tasks,
                modchip_ink2::intern_clip_params(threshold, scale_idx, tau_idx));
    }

    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    // x*min(1, t/|x|) = t*x/max(|x|, t), and l2_norm(x, eps) = x/max(|x|, eps)
    cur = ggml_scale(ctx0, ggml_l2_norm(ctx0, cur, threshold), threshold);
    if (tau_mul) {
        cur = ggml_mul(ctx0, cur, tau_mul);
    }
    return cur;
}

// the normalized states of list, last first: [norm(l_n-1), ..., norm(l_0)]
// the stacks are kept per graph, so each block is normalized and copied once and not again for every later mix
ggml_tensor * llama_model_inkling2::graph::mix_stack(const std::vector<ggml_tensor *> & list) {
    const auto it = mix_stacks.find(list);
    if (it != mix_stacks.end()) {
        return it->second;
    }

    ggml_tensor * res = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, list.back(), n_embd, 1, n_tokens), 1e-6f);
    if (list.size() > 1) {
        res = ggml_concat(ctx0, res, mix_stack(std::vector<ggml_tensor *>(list.begin(), list.end() - 1)), 1);
    }

    return mix_stacks[list] = res;
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    if (modchip_ink2::tensor_on_cpu(query) &&
        modchip_ink2::tensor_on_cpu(cur) &&
        modchip_ink2::fusion_enabled(2) &&
        cur->type == GGML_TYPE_F32 &&
        query->type == GGML_TYPE_F32 &&
        query->ne[1] <= 8 &&
        (int) blocks.size() + 2 < GGML_MAX_SRC) {
        bool all_ok = true;
        for (ggml_tensor * b : blocks) {
            if (!b || b->type != GGML_TYPE_F32 || !modchip_ink2::tensor_on_cpu(b)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            ggml_tensor * args[GGML_MAX_SRC];
            args[0] = query;
            args[1] = cur;
            int n_args = 2;
            for (ggml_tensor * b : blocks) {
                args[n_args++] = b;
            }
            const int n_states = 1 + (int) blocks.size();
            const int n_tasks  = modchip_ink2::choose_n_tasks(n_embd * n_tokens * n_states, n_tokens);
            return ggml_custom_4d(
                    ctx0, GGML_TYPE_F32,
                    n_embd, query->ne[1], n_tokens, 1,
                    args, n_args,
                    modchip_ink2::fused_mix_op,
                    n_tasks,
                    modchip_ink2::intern_mix_params(n_states, 1.0f / sqrtf((float) n_embd)));
        }
    }

    // [norm(b_n-1), ..., norm(b_0), norm(cur)]
    ggml_tensor * states = mix_stack({cur});
    if (!blocks.empty()) {
        states = ggml_concat(ctx0, mix_stack(blocks), states, 1);
    }

    // one token needs no copy of the queries
    ggml_tensor * queries = n_tokens == 1 ? query :
        ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries);
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    return ggml_mul_mat(ctx0, scores, ggml_cont(ctx0, ggml_transpose(ctx0, states))); // [n_queries, n_embd, n_tokens]
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    // add the taps input first and the result right after the state store, so the conv ops are consecutive and backends can fuse them
    if (dynamic) {
        ggml_build_forward_expand(gf, dynamic);
    }

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    // modchip: when the fused op reads the taps from cur (see conv_cur_taps_ok), x keeps only the past columns and the
    // last tokens the state store reads (n_rs_seq + n_conv - 1 of them), not a transposed copy of the whole ubatch;
    // below 16 tokens per sequence the copy is cheaper than the per-thread setup
    const int64_t n_tail = std::min<int64_t>(n_seq_tokens, (int64_t) cparams.n_rs_seq + n_conv - 1);
    const bool cur_taps = n_seq_tokens >= 16 && n_tail < n_seq_tokens && layer_on_cpu && modchip_ink2::fusion_enabled(3) &&
        modchip_ink2::tensor_on_cpu(cur) && modchip_ink2::tensor_on_cpu(weight) &&
        modchip_ink2::tensor_on_cpu(dynamic) && modchip_ink2::tensor_on_cpu(state) &&
        modchip_ink2::tensor_on_cpu(history) && cur->type == GGML_TYPE_F32 && history->type == GGML_TYPE_F32 &&
        weight->type == GGML_TYPE_F32 && (!dynamic || dynamic->type == GGML_TYPE_F32) &&
        modchip_ink2::conv_cur_taps_ok(n_channels, n_conv, dynamic);

    // modchip: one token of one sequence: the conv reads the past taps from the state view and stores the shifted
    // window into the state cell itself (fused_convolve_dec_avx2), no concat and no state store nodes. Same values.
    if (n_seq_tokens == 1 && n_seqs == 1 && n_tokens == 1 && cparams.n_rs_seq == 0 && layer_on_cpu &&
        modchip_ink2::fusion_enabled(3) && modchip_ink2::conv_dec_ok(n_channels, n_conv, dynamic) &&
        modchip_ink2::tensor_on_cpu(cur) && modchip_ink2::tensor_on_cpu(weight) &&
        modchip_ink2::tensor_on_cpu(dynamic) && modchip_ink2::tensor_on_cpu(state) &&
        modchip_ink2::tensor_on_cpu(history) && cur->type == GGML_TYPE_F32 && history->type == GGML_TYPE_F32 &&
        state->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 &&
        (!dynamic || dynamic->type == GGML_TYPE_F32) &&
        cur->ne[0] == n_channels && cur->nb[0] == sizeof(float) && past->nb[0] == sizeof(float) &&
        weight->nb[0] == sizeof(float) && (!dynamic || dynamic->nb[0] == sizeof(float))) {
        // the cell of build_conv_state_store (n_rs_seq == 0)
        const size_t row_size  = state->nb[1];
        const size_t cell_offs = inp->mctx->get_head()*row_size + offset*(n_conv - 1)*ggml_element_size(state);
        ggml_tensor * cell = ggml_view_2d(ctx0, state, (n_conv - 1)*n_channels, n_seqs, row_size, cell_offs);
        ggml_tensor * args[5] = { cur, past, weight, cell, dynamic };
        const float inv_sqrt_d = 1.0f / sqrtf((float) ((dynamic ? 2 : 1) * n_conv + 1));
        return ggml_custom_4d(
                ctx0, GGML_TYPE_F32,
                n_channels, n_tokens, 1, 1,
                args, dynamic ? 5 : 4,
                modchip_ink2::fused_convolve_op,
                GGML_N_TASKS_MAX,
                modchip_ink2::intern_conv_params(n_conv, n_seq_tokens, n_seqs, dynamic ? 1 : 0, inv_sqrt_d, 0, 1));
    }

    ggml_tensor * x = ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs);
    if (cur_taps) {
        x = ggml_view_3d(ctx0, x, n_channels, n_tail, n_seqs, x->nb[1], x->nb[2], (n_seq_tokens - n_tail)*x->nb[1]);
    }
    x = ggml_concat(ctx0, past, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));

    const float inv_sqrt = 1.0f / sqrtf((float) ((dynamic ? 2 : 1) * n_conv + 1));

    if (layer_on_cpu && modchip_ink2::fusion_enabled(3) &&
        modchip_ink2::tensor_on_cpu(cur) &&
        modchip_ink2::tensor_on_cpu(x) &&
        modchip_ink2::tensor_on_cpu(weight) &&
        modchip_ink2::tensor_on_cpu(dynamic) &&
        modchip_ink2::tensor_on_cpu(state) &&
        modchip_ink2::tensor_on_cpu(history) &&
        cur->type == GGML_TYPE_F32 &&
        x->type == GGML_TYPE_F32 &&
        weight->type == GGML_TYPE_F32 &&
        (!dynamic || dynamic->type == GGML_TYPE_F32)) {
        ggml_tensor * args[4] = { cur, x, weight, dynamic };
        const int n_args  = dynamic ? 4 : 3;
        const int n_tasks = modchip_ink2::choose_n_tasks(n_channels * n_tokens, n_tokens);
        return ggml_custom_4d(
                ctx0, GGML_TYPE_F32,
                n_channels, n_tokens, 1, 1,
                args, n_args,
                modchip_ink2::fused_convolve_op,
                n_tasks,
                modchip_ink2::intern_conv_params(n_conv, n_seq_tokens, n_seqs, dynamic ? 1 : 0, inv_sqrt, cur_taps ? 1 : 0));
    }
    GGML_ASSERT(!cur_taps);

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    out = ggml_scale(ctx0, ggml_add(ctx0, cur, out), inv_sqrt);
    ggml_build_forward_expand(gf, out);

    return out;
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl) {
    if (layer_on_cpu && modchip_ink2::fusion_enabled(4) &&
        modchip_ink2::tensor_on_cpu(cur) &&
        modchip_ink2::tensor_on_cpu(message) &&
        modchip_ink2::tensor_on_cpu(loop.ctrl_down[ctrl]) &&
        modchip_ink2::tensor_on_cpu(loop.ctrl_gain[ctrl]) &&
        modchip_ink2::tensor_on_cpu(loop.ctrl_forget[ctrl]) &&
        cur->type == GGML_TYPE_F32 && message->type == GGML_TYPE_F32) {
        if (n_tokens <= 8 &&
            modchip_ink2::fusion_enabled(9) &&
            (modchip_ink2::has_avx512f() || modchip_ink2::has_avx2_fma()) &&
            (!loras || loras->empty()) &&
            modchip_ink2::tensor_is_plain_cpu(loop.ctrl_down[ctrl]) &&
            modchip_ink2::tensor_is_plain_cpu(loop.ctrl_gain[ctrl]) &&
            modchip_ink2::tensor_is_plain_cpu(loop.ctrl_forget[ctrl]) &&
            loop.ctrl_down[ctrl]->type == GGML_TYPE_F32 &&
            loop.ctrl_gain[ctrl]->type == GGML_TYPE_F32 &&
            loop.ctrl_forget[ctrl]->type == GGML_TYPE_F32 &&
            cur->nb[0] == sizeof(float) && message->nb[0] == sizeof(float) &&
            ggml_is_contiguous(loop.ctrl_down[ctrl]) &&
            ggml_is_contiguous(loop.ctrl_gain[ctrl]) &&
            ggml_is_contiguous(loop.ctrl_forget[ctrl]) &&
            loop.ctrl_down[ctrl]->ne[0] == 2 * n_embd &&
            loop.ctrl_gain[ctrl]->ne[0] == loop.ctrl_down[ctrl]->ne[1] &&
            loop.ctrl_gain[ctrl]->ne[1] == n_embd &&
            loop.ctrl_forget[ctrl]->ne[0] == loop.ctrl_down[ctrl]->ne[1] &&
            loop.ctrl_forget[ctrl]->ne[1] == n_embd) {
            const int64_t rank = loop.ctrl_down[ctrl]->ne[1];
            ggml_tensor * down_args[3] = { cur, message, loop.ctrl_down[ctrl] };
            const int n_tasks_down = modchip_ink2::choose_n_tasks(2 * n_embd * rank * n_tokens, rank * n_tokens);
            ggml_tensor * gate = ggml_custom_4d(
                    ctx0, GGML_TYPE_F32,
                    rank, n_tokens, 1, 1,
                    down_args, 3,
                    modchip_ink2::fused_loop_ctrl_down_op,
                    n_tasks_down,
                    nullptr);
            ggml_tensor * apply_args[5] = { cur, message, gate, loop.ctrl_gain[ctrl], loop.ctrl_forget[ctrl] };
            const int n_tasks_apply = modchip_ink2::choose_n_tasks(n_embd * rank * n_tokens, n_embd * n_tokens);
            return ggml_custom_4d(
                    ctx0, GGML_TYPE_F32,
                    n_embd, n_tokens, 1, 1,
                    apply_args, 5,
                    modchip_ink2::fused_loop_ctrl_apply_op,
                    n_tasks_apply,
                    nullptr);
        }
        ggml_tensor * gate = nullptr;
        if ((!loras || loras->empty()) && modchip_ink2::ctrl_down_rms_fusable(loop.ctrl_down[ctrl], cur, message)) {
            // modchip: dual rms norm + ctrl_down in one op, same values (see ctrl_down_rms_avx2_tokens)
            ggml_tensor * dr_args[3] = { cur, message, loop.ctrl_down[ctrl] };
            gate = ggml_custom_4d(ctx0, GGML_TYPE_F32, loop.ctrl_down[ctrl]->ne[1], n_tokens, 1, 1, dr_args, 3,
                    modchip_ink2::fused_ctrl_down_rms_op, GGML_N_TASKS_MAX, nullptr);
        } else {
            const int n_tasks_cat = modchip_ink2::choose_n_tasks(2 * n_embd * n_tokens, n_tokens);
            ggml_tensor * cat_args[2] = { cur, message };
            gate = ggml_custom_4d(
                    ctx0, GGML_TYPE_F32,
                    2 * n_embd, n_tokens, 1, 1,
                    cat_args, 2,
                    modchip_ink2::fused_dual_rms_concat_op,
                    n_tasks_cat,
                    nullptr);
            gate = build_lora_mm(loop.ctrl_down[ctrl], gate);
        }

        // modchip: prefill gain, forget and mix in one op, same values (see ctrl_gfmix_avx2_rows)
        if ((!loras || loras->empty()) &&
            modchip_ink2::ctrl_fusable(loop.ctrl_gain[ctrl], loop.ctrl_forget[ctrl], gate, cur, message)) {
            ggml_tensor * gf_args[5] = { cur, message, gate, loop.ctrl_gain[ctrl], loop.ctrl_forget[ctrl] };
            return ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, n_tokens, 1, 1, gf_args, 5,
                    modchip_ink2::fused_ctrl_gfmix_op, GGML_N_TASKS_MAX, nullptr);
        }

        ggml_tensor * gain_raw   = build_lora_mm(loop.ctrl_gain[ctrl],   gate);
        ggml_tensor * forget_raw = build_lora_mm(loop.ctrl_forget[ctrl], gate);

        const int n_tasks_mix = modchip_ink2::choose_n_tasks(n_embd * n_tokens, n_tokens);
        ggml_tensor * mix_args[4] = { cur, message, forget_raw, gain_raw };
        return ggml_custom_4d(
                ctx0, GGML_TYPE_F32,
                n_embd, n_tokens, 1, 1,
                mix_args, 4,
                modchip_ink2::fused_control_mix_op,
                n_tasks_mix,
                nullptr);
    }

    if (!ggml_is_contiguous(cur)) {
        cur = ggml_cont(ctx0, cur);
    }
    // cur and message as two rows of one rms_norm, then side by side: [norm(cur); norm(message)]
    ggml_tensor * gate = ggml_concat(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), ggml_reshape_3d(ctx0, message, n_embd, 1, n_tokens), 1);
    gate = ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, gate, 1e-6f), 2*n_embd, n_tokens);
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain   = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl],   gate));
    ggml_tensor * forget = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_forget[ctrl], gate));

    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

ggml_tensor * llama_model_inkling2::graph::norm_rms(ggml_tensor * cur, ggml_tensor * weight, int il) {
    if (layer_on_cpu && weight && modchip_ink2::fusion_enabled(8) &&
        modchip_ink2::tensor_on_cpu(cur) &&
        modchip_ink2::tensor_on_cpu(weight) &&
        cur->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32) {
        const int64_t nrows = cur->ne[1] * cur->ne[2] * cur->ne[3];
        const int n_tasks   = modchip_ink2::choose_n_tasks(cur->ne[0] * nrows, nrows);
        return ggml_map_custom2(
                ctx0, cur, weight,
                modchip_ink2::fused_rms_norm_mul_op,
                n_tasks,
                modchip_ink2::intern_float_param(hparams.f_norm_rms_eps));
    }
    if (!ggml_is_contiguous(cur)) {
        cur = ggml_cont(ctx0, cur);
    }
    return build_norm(cur, weight, nullptr, LLM_NORM_RMS, il);
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    recr = inp->get_recr();

    ggml_tensor * inp_pos = build_inp_pos();
    inp_out_ids = build_inp_out_ids();

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    layer_on_cpu = modchip_ink2::tensor_on_cpu(model.tok_norm);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = norm_rms(cur, model.tok_norm, -1);
    }

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
    ggml_build_forward_expand(gf, tau);

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];
    layer_on_cpu = modchip_ink2::tensor_on_cpu(layer.wq);

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens]
    auto message = [&](int ctrl) {
        if (messages->ne[0] == n_embd && messages->ne[1] != n_embd) {
            ggml_tensor * v = ggml_view_2d(ctx0, messages, n_embd, n_tokens, messages->nb[2], ctrl*messages->nb[1]);
            const bool can_fuse_ctrl = layer_on_cpu && modchip_ink2::fusion_enabled(4) &&
                modchip_ink2::tensor_on_cpu(messages) &&
                loop != nullptr &&
                modchip_ink2::tensor_on_cpu(loop->ctrl_down[ctrl]) &&
                modchip_ink2::tensor_on_cpu(loop->ctrl_gain[ctrl]) &&
                modchip_ink2::tensor_on_cpu(loop->ctrl_forget[ctrl]);
            return can_fuse_ctrl ? v : ggml_cont(ctx0, v);
        }
        return ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, messages, 1, n_embd, n_tokens, messages->nb[1], messages->nb[2], ctrl*messages->nb[0])), n_embd, n_tokens);
    };

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);

    ggml_tensor * inpSA = cur;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (layer.attn_res_query) {
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        // modchip: see mix_views_enabled; control() and norm_rms() copy a strided view on their non-fused paths
        const bool mix_views = layer_on_cpu && modchip_ink2::mix_views_enabled();
        if (mixed->ne[0] == n_embd && mixed->ne[1] != n_embd) {
            // SWA layers mix one input: one view (or copy) shared by Q, K and V, as upstream does below
            const int n_inputs = is_swa ? 1 : 3;
            for (int j = 0; j < n_inputs; ++j) {
                ggml_tensor * v = ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], j*mixed->nb[1]);
                inputs[j] = (n_tokens == 1 || mix_views) ? v : ggml_cont(ctx0, v);
            }
            if (is_swa) {
                inputs[1] = inputs[2] = inputs[0];
            }
        } else if (is_swa) {
            inputs[0] = inputs[1] = inputs[2] = ggml_reshape_2d(ctx0, mixed, n_embd, n_tokens);
        } else {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, mixed, 1, n_embd, n_tokens, mixed->nb[1], mixed->nb[2], j*mixed->nb[0])), n_embd, n_tokens);
            }
        }
    }

    if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j);
        }
    }

    if (is_swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = norm_rms(inputs[j], layer.attn_norm, il);
        }
    } else if (is_swa) {
        inputs[0] = norm_rms(inputs[0], layer.attn_norm, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = norm_rms(inputs[0], layer.attn_q_inp_norm, il);
        inputs[1] = norm_rms(inputs[1], layer.attn_k_inp_norm, il);
        inputs[2] = norm_rms(inputs[2], layer.attn_v_inp_norm, il);
    }

    // self-attention: group all inputs[0] projections consecutively for 100% q8_cache reuse
    {
        ggml_tensor * Qcur      = nullptr;
        ggml_tensor * Rcur      = nullptr;
        ggml_tensor * sinks     = nullptr;
        ggml_tensor * attn_gate = nullptr;
        ggml_tensor * K_lin     = nullptr;
        ggml_tensor * K_dyn     = nullptr;
        ggml_tensor * V_lin     = nullptr;
        ggml_tensor * V_dyn     = nullptr;

        auto can_fuse_q8 = [&](ggml_tensor * x, std::initializer_list<ggml_tensor *> ws) -> bool {
            if (!layer_on_cpu || n_tokens != 1 || !modchip_ink2::fusion_enabled(10) ||
                (!modchip_ink2::has_avx512_vnni() && !modchip_ink2::has_avx_vnni())) return false;
            if (loras && !loras->empty()) return false;
            if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !modchip_ink2::tensor_on_cpu(x)) return false;
            if (ws.size() == 0 || ws.size() > 7) return false;
            if (x->ne[0] > 8192 || (x->ne[0] % 32) != 0) return false;
            for (ggml_tensor * w : ws) {
                if (!w || w->type != GGML_TYPE_Q8_0 || !ggml_is_contiguous(w) || !modchip_ink2::tensor_is_plain_cpu(w)) return false;
                if (w->ne[0] != x->ne[0]) return false;
            }
            return true;
        };

        auto run_fuse_q8 = [&](ggml_tensor * x, ggml_tensor * const * ws, int nw) -> ggml_tensor * {
            ggml_tensor * args[8];
            args[0] = x;
            int64_t total_m = 0;
            for (int i = 0; i < nw; ++i) { args[1 + i] = ws[i]; total_m += ws[i]->ne[1]; }
            return ggml_custom_4d(
                    ctx0, GGML_TYPE_F32, total_m, 1, 1, 1,
                    args, 1 + nw,
                    modchip_ink2::fused_q8_multi_mm_op,
                    GGML_N_TASKS_MAX,
                    modchip_ink2::intern_q8_multi_params(nw, 0.0f));
        };

        if (is_swa && inputs[0] == inputs[1] && inputs[0] == inputs[2] &&
            can_fuse_q8(inputs[0], { layer.wq, layer.wqkv_gate, layer.attn_rel, layer.attn_sink_proj, layer.wk, layer.wv })) {
            ggml_tensor * ws[6] = { layer.wq, layer.wqkv_gate, layer.attn_rel, layer.attn_sink_proj, layer.wk, layer.wv };
            ggml_tensor * packed = run_fuse_q8(inputs[0], ws, 6);
            size_t off = 0;
            auto slice = [&](ggml_tensor * w) {
                ggml_tensor * v = ggml_view_2d(ctx0, packed, w->ne[1], 1, packed->nb[1], off);
                off += (size_t) w->ne[1] * sizeof(float);
                return v;
            };
            Qcur = slice(ws[0]); attn_gate = slice(ws[1]); Rcur = slice(ws[2]);
            sinks = slice(ws[3]); K_lin = slice(ws[4]); V_lin = slice(ws[5]);
        } else {
            if (can_fuse_q8(inputs[0], { layer.wq, layer.wqkv_gate, layer.attn_rel, layer.attn_sink_proj })) {
                ggml_tensor * ws[4] = { layer.wq, layer.wqkv_gate, layer.attn_rel, layer.attn_sink_proj };
                ggml_tensor * packed = run_fuse_q8(inputs[0], ws, 4);
                size_t off = 0;
                auto slice = [&](ggml_tensor * w) {
                    ggml_tensor * v = ggml_view_2d(ctx0, packed, w->ne[1], 1, packed->nb[1], off);
                    off += (size_t) w->ne[1] * sizeof(float);
                    return v;
                };
                Qcur = slice(ws[0]); attn_gate = slice(ws[1]); Rcur = slice(ws[2]); sinks = slice(ws[3]);
            } else {
                Qcur      = build_lora_mm(layer.wq,             inputs[0]);
                Rcur      = build_lora_mm(layer.attn_rel,       inputs[0]);
                sinks     = build_lora_mm(layer.attn_sink_proj, inputs[0]);
                attn_gate = build_lora_mm(layer.wqkv_gate,      inputs[0]);
            }

            if (is_swa) {
                if (can_fuse_q8(inputs[1], { layer.wk })) {
                    ggml_tensor * ws[1] = { layer.wk };
                    K_lin = run_fuse_q8(inputs[1], ws, 1);
                } else {
                    K_lin = build_lora_mm(layer.wk, inputs[1]);
                }
                if (can_fuse_q8(inputs[2], { layer.wv })) {
                    ggml_tensor * ws[1] = { layer.wv };
                    V_lin = run_fuse_q8(inputs[2], ws, 1);
                } else {
                    V_lin = build_lora_mm(layer.wv, inputs[2]);
                }
            } else {
                if (can_fuse_q8(inputs[1], { layer.wk, layer.attn_k_conv_proj })) {
                    ggml_tensor * ws[2] = { layer.wk, layer.attn_k_conv_proj };
                    ggml_tensor * packed = run_fuse_q8(inputs[1], ws, 2);
                    K_lin = ggml_view_2d(ctx0, packed, ws[0]->ne[1], 1, packed->nb[1], 0);
                    K_dyn = ggml_view_2d(ctx0, packed, ws[1]->ne[1], 1, packed->nb[1], (size_t) ws[0]->ne[1] * sizeof(float));
                } else {
                    K_lin = build_lora_mm(layer.wk, inputs[1]);
                    K_dyn = build_lora_mm(layer.attn_k_conv_proj, inputs[1]);
                }
                if (can_fuse_q8(inputs[2], { layer.wv, layer.attn_v_conv_proj })) {
                    ggml_tensor * ws[2] = { layer.wv, layer.attn_v_conv_proj };
                    ggml_tensor * packed = run_fuse_q8(inputs[2], ws, 2);
                    V_lin = ggml_view_2d(ctx0, packed, ws[0]->ne[1], 1, packed->nb[1], 0);
                    V_dyn = ggml_view_2d(ctx0, packed, ws[1]->ne[1], 1, packed->nb[1], (size_t) ws[0]->ne[1] * sizeof(float));
                } else {
                    V_lin = build_lora_mm(layer.wv, inputs[2]);
                    V_dyn = build_lora_mm(layer.attn_v_conv_proj, inputs[2]);
                }
            }
        }

        ggml_tensor * Kcur = convolve(K_lin, layer.attn_k_conv, K_dyn, state, history, recr, 0);
        ggml_tensor * Vcur = convolve(V_lin, layer.attn_v_conv, V_dyn, state, history, recr, n_embd_k_gqa);

        ggml_tensor * tau_arg = is_swa ? nullptr : tau;
        Qcur = clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens), layer.attn_q_clip, hparams.f_qk_clip, tau_arg);
        Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip, tau_arg);

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        // the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink
        ggml_tensor * bias = nullptr;
        if (layer_on_cpu && modchip_ink2::rel_bias_fusable(layer.attn_rel_bias, Rcur, sinks)) {
            // modchip: one op for the table and the sink, bit-identical (see rel_bias_table_avx2)
            ggml_tensor * rb_args[3] = { layer.attn_rel_bias, Rcur, sinks };
            bias = ggml_custom_4d(ctx0, GGML_TYPE_F32, layer.attn_rel_bias->ne[1] + 1, n_head, n_tokens, 1,
                    rb_args, 3, modchip_ink2::fused_rel_bias_op, GGML_N_TASKS_MAX, nullptr);
            // prefill: FA computes the rows it reads (only FA reads the bias when flash_attn is on)
            if (n_tokens >= 64 && cparams.flash_attn && modchip_ink2::bias_in_fa_enabled() &&
                layer.attn_rel_bias->ne[1] % 8 == 0) {
                modchip_ink2::rel_bias_set_lazy(bias, layer.attn_rel_bias->ne[0]);
            }
        } else {
            ggml_tensor * sinks_3d = ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens);

            // Rcur and the sinks first, so that the PAD, MUL_MAT and SUB below are consecutive and backends can fuse them
            ggml_build_forward_expand(gf, Rcur);
            ggml_build_forward_expand(gf, sinks_3d);

            bias = ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur);
            bias = ggml_sub(ctx0, bias, sinks_3d);

            // before the KV stores, so the attention stays with its KV cache under partial offload
            ggml_build_forward_expand(gf, bias);
        }

        // one zero tensor per head count for the whole graph
        ggml_tensor *& zero = zero_sinks[n_head];
        if (!zero) {
            zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
        }
        sinks = zero;

        cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, bias, sinks, 1.0f/sqrtf(n_embd_head), il);

        if (layer_on_cpu && modchip_ink2::fusion_enabled(6) &&
            modchip_ink2::tensor_on_cpu(layer.wqkv_gate) &&
            modchip_ink2::tensor_on_cpu(cur) &&
            modchip_ink2::tensor_on_cpu(attn_gate) &&
            cur->type == GGML_TYPE_F32 && attn_gate->type == GGML_TYPE_F32) {
            const int64_t nrows_g = cur->ne[1] * cur->ne[2] * cur->ne[3];
            const int n_tasks_g   = modchip_ink2::choose_n_tasks(cur->ne[0] * nrows_g, nrows_g);
            cur = ggml_map_custom2(ctx0, cur, attn_gate, modchip_ink2::fused_mul_sigmoid_op, n_tasks_g, nullptr);
        } else {
            cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, attn_gate));
        }
        ggml_tensor * wo_out = nullptr;
        if (can_fuse_q8(cur, { layer.wo })) {
            ggml_tensor * ws[1] = { layer.wo };
            wo_out = run_fuse_q8(cur, ws, 1);
        } else {
            wo_out = build_lora_mm(layer.wo, cur);
        }
        cur = convolve(wo_out, layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else {
        cur = ggml_add(ctx0, inpSA, cur);
        ggml_build_forward_expand(gf, cur); // right after the conv, so backends can fuse the add into it
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN);
    }
    cur = norm_rms(cur, layer.ffn_norm, il);

    const int64_t n_exp_used_il = hparams.n_expert_used(il);
    const bool can_fuse_moe_n1 = layer_on_cpu &&
        n_tokens == 1 &&
        modchip_ink2::fusion_enabled(11) &&
        (modchip_ink2::has_avx512_vnni() || modchip_ink2::has_avx_vnni()) &&
        !modchip_ink2::moe_prune_env_active() &&
        (!loras || loras->empty()) &&
        moe_cache == nullptr &&
        !get_weight_scale(layer.ffn_gate_up_exps) && !get_input_scale(layer.ffn_gate_up_exps) &&
        !get_weight_scale(layer.ffn_down_exps)    && !get_input_scale(layer.ffn_down_exps) &&
        cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) &&
        cur->ne[0] <= 8192 && (cur->ne[0] % 32) == 0 &&
        n_embd <= 4096 &&
        hparams.n_expert_groups <= 1 && hparams.n_expert <= 512 && n_exp_used_il > 0 && n_exp_used_il <= 16 &&
        (int64_t) hparams.n_expert >= n_exp_used_il &&
        layer.ffn_gate_inp && layer.ffn_gate_inp->type == GGML_TYPE_F32 && ggml_is_contiguous(layer.ffn_gate_inp) &&
        layer.ffn_gate_inp->ne[0] == cur->ne[0] && layer.ffn_gate_inp->ne[1] == hparams.n_expert &&
        modchip_ink2::tensor_is_plain_cpu(layer.ffn_gate_inp) &&
        (!layer.ffn_exp_probs_b || (layer.ffn_exp_probs_b->type == GGML_TYPE_F32 && layer.ffn_exp_probs_b->ne[0] == hparams.n_expert && modchip_ink2::tensor_is_plain_cpu(layer.ffn_exp_probs_b))) &&
        layer.ffn_gate_up_exps && ggml_is_contiguous(layer.ffn_gate_up_exps) && modchip_ink2::tensor_is_plain_cpu(layer.ffn_gate_up_exps) &&
        layer.ffn_gate_up_exps->ne[0] == cur->ne[0] && layer.ffn_gate_up_exps->ne[2] == hparams.n_expert &&
        (layer.ffn_gate_up_exps->type == GGML_TYPE_IQ4_NL || layer.ffn_gate_up_exps->type == GGML_TYPE_MXFP4) &&
        layer.ffn_down_exps && ggml_is_contiguous(layer.ffn_down_exps) && modchip_ink2::tensor_is_plain_cpu(layer.ffn_down_exps) &&
        layer.ffn_down_exps->ne[2] == hparams.n_expert &&
        (layer.ffn_down_exps->type == GGML_TYPE_IQ4_NL || layer.ffn_down_exps->type == GGML_TYPE_MXFP4) &&
        (layer.ffn_gate_up_exps->ne[1] % 2) == 0 &&
        (layer.ffn_gate_up_exps->ne[1] / 2) <= 4096 &&
        ((layer.ffn_gate_up_exps->ne[1] / 2) % 32) == 0 &&
        layer.ffn_down_exps->ne[0] == (layer.ffn_gate_up_exps->ne[1] / 2) &&
        layer.ffn_down_exps->ne[1] == n_embd;

    if (can_fuse_moe_n1) {
        const int64_t d_ff = layer.ffn_gate_up_exps->ne[1] / 2;
        // modchip: with router_probs_enabled the router writes the probabilities, the top-k op only selects
        const bool r_probs = modchip_ink2::router_probs_enabled();
        ggml_tensor * r_args[2] = { cur, layer.ffn_gate_inp };
        ggml_tensor * r_logits = ggml_custom_4d(
                ctx0, GGML_TYPE_F32, hparams.n_expert, 1, 1, 1,
                r_args, 2, r_probs ? modchip_ink2::fused_moe_router_probs_f32_n1_op : modchip_ink2::fused_moe_router_f32_n1_op,
                GGML_N_TASKS_MAX, nullptr);

        ggml_tensor * pk_args[2] = { r_logits, layer.ffn_exp_probs_b };
        ggml_tensor * route_pack = ggml_custom_4d(
                ctx0, GGML_TYPE_I32, 2 * n_exp_used_il, 1, 1, 1,
                pk_args, layer.ffn_exp_probs_b ? 2 : 1,
                modchip_ink2::fused_moe_topk_pack_n1_op, 1,
                modchip_ink2::intern_moe_topk_pack_params((int) n_exp_used_il, 1, hparams.expert_weights_norm_eps, hparams.expert_weights_scale,
                                                          r_probs ? 1 : 0));

        ggml_tensor * gu_args[3] = { cur, route_pack, layer.ffn_gate_up_exps };
        ggml_tensor * act = ggml_custom_4d(
                ctx0, GGML_TYPE_F32, d_ff, n_exp_used_il, 1, 1,
                gu_args, 3, modchip_ink2::fused_moe_gate_up_situ_n1_op, GGML_N_TASKS_MAX,
                modchip_ink2::intern_situ_params(hparams.situ_beta, hparams.situ_linear_beta));

        ggml_tensor * dn_args[3] = { act, route_pack, layer.ffn_down_exps };
        cur = ggml_custom_4d(
                ctx0, GGML_TYPE_F32, n_embd, 1, 1, 1,
                dn_args, 3, modchip_ink2::fused_moe_down_sum_n1_op, GGML_N_TASKS_MAX, nullptr);
    } else {
        cur = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                nullptr,
                nullptr,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                hparams.n_expert,
                hparams.n_expert_used(il),
                LLM_FFN_SITU, true,
                hparams.expert_weights_scale,
                LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
                il,
                nullptr,
                layer.ffn_gate_up_exps);
    }

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd);
    cb(cur, "ffn_out", il);

    cur = ggml_add(ctx0, ffn_inp, cur);
    ggml_build_forward_expand(gf, cur);
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    layer_on_cpu = modchip_ink2::tensor_on_cpu(model.output);
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = norm_rms(cur, model.output_norm, -1);

    // DSpark target features: the last one is the final norm output of every token
    res->t_layer_inp[n_layer] = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    const bool fuse_lmhead = layer_on_cpu &&
        modchip_ink2::fusion_enabled(10) &&
        modchip_ink2::fusion_enabled(7) &&
        (modchip_ink2::has_avx512_vnni() || modchip_ink2::has_avx_vnni()) &&
        (!loras || loras->empty()) &&
        cur->ne[1] == 1 && cur->type == GGML_TYPE_F32 && ggml_is_contiguous(cur) &&
        cur->ne[0] <= 8192 && (cur->ne[0] % 32) == 0 &&
        model.output->type == GGML_TYPE_Q8_0 && ggml_is_contiguous(model.output) &&
        modchip_ink2::tensor_is_plain_cpu(model.output) && modchip_ink2::tensor_is_plain_cpu(cur) &&
        model.output->ne[0] == cur->ne[0] &&
        (int64_t) hparams.n_vocab_unpadded <= model.output->ne[1];

    if (fuse_lmhead) {
        ggml_tensor * lm_args[2] = { cur, model.output };
        cur = ggml_custom_4d(
                ctx0, GGML_TYPE_F32,
                hparams.n_vocab_unpadded, 1, 1, 1,
                lm_args, 2,
                modchip_ink2::fused_q8_multi_mm_op,
                GGML_N_TASKS_MAX,
                modchip_ink2::intern_q8_multi_params(1, hparams.f_final_logit_softcapping));
    } else {
    cur = build_lora_mm(model.output, cur);

    if (layer_on_cpu && modchip_ink2::fusion_enabled(7) &&
        modchip_ink2::tensor_on_cpu(model.output) &&
        modchip_ink2::tensor_on_cpu(cur) &&
        cur->type == GGML_TYPE_F32) {
        ggml_tensor * out_args[1] = { cur };
        cur = ggml_custom_4d(
                ctx0, GGML_TYPE_F32,
                hparams.n_vocab_unpadded, cur->ne[1], 1, 1,
                out_args, 1,
                modchip_ink2::fused_softcap_unpad_op,
                GGML_N_TASKS_MAX,
                modchip_ink2::intern_float_param(hparams.f_final_logit_softcapping));
    } else {
        if (hparams.f_final_logit_softcapping != 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;

            cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
        }

        // drop the padded vocabulary
        cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));
    }
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        // DSpark target features: the partial block at the layer input
        res->t_layer_inp[il] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
