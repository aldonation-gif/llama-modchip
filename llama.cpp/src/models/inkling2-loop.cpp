#include "models.h"
#include "../llama-inkling2-fused.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>

namespace {

// Opt-in LoopCD (arXiv:2610.02185) for Inkling-2-Mini looped transformer.
// Default when unset: 100% disabled (bit-identical to baseline 3-pass inference).
//   MODCHIP_LOOPCD_MODE=adaptive  -> Eq. 4 margin-gated LoopCD-Logits (default omega=0.50, ref=0)
//   MODCHIP_LOOPCD_MODE=logits    -> Eq. 3 fixed LoopCD-Logits        (default omega=0.50, ref=0)
//   MODCHIP_LOOPCD_MODE=hidden    -> Eq. 2 zero-overhead LoopCD-Hidden(default omega=0.40, ref=1)
//   MODCHIP_LOOPCD_MODE=off       -> explicitly disabled
int get_loopcd_mode() {
    if (const char * env_m = std::getenv("MODCHIP_LOOPCD_MODE"); env_m && env_m[0]) {
        if (std::strcmp(env_m, "logits") == 0)   return 1;
        if (std::strcmp(env_m, "adaptive") == 0) return 2;
        if (std::strcmp(env_m, "hidden") == 0)   return 3;
        if (std::strcmp(env_m, "off") == 0 || std::strcmp(env_m, "0") == 0 || std::strcmp(env_m, "none") == 0) {
            return -1;
        }
    }
    return 0; // unset: disabled unless MODCHIP_LOOPCD_OMEGA != 0 (hidden)
}

float get_loopcd_omega(int mode) {
    if (mode == -1) {
        return 0.0f;
    }
    if (const char * env_w = std::getenv("MODCHIP_LOOPCD_OMEGA"); env_w && env_w[0]) {
        const float v = std::strtof(env_w, nullptr);
        return std::isfinite(v) ? v : 0.0f;
    }
    if (mode == 1) return 0.50f;
    if (mode == 2) return 0.50f;
    if (mode == 3) return 0.40f;
    return 0.0f;
}

int get_loopcd_ref(int mode) {
    if (const char * env_r = std::getenv("MODCHIP_LOOPCD_REF"); env_r && env_r[0]) {
        const int r = std::atoi(env_r);
        return r > 0 ? r : 0;
    }
    return (mode == 3) ? 1 : 0;
}

bool get_loopcd_blocks() {
    if (const char * env_b = std::getenv("MODCHIP_LOOPCD_BLOCKS"); env_b && env_b[0]) {
        return std::atoi(env_b) != 0;
    }
    return true;
}

struct loopcd_logits_params {
    float omega;
    int   adaptive;
};

void * intern_loopcd_params(float omega, int adaptive) {
    static std::mutex mu;
    static std::deque<loopcd_logits_params> pool;
    std::lock_guard<std::mutex> lock(mu);
    for (auto & p : pool) {
        if (p.omega == omega && p.adaptive == adaptive) {
            return &p;
        }
    }
    pool.push_back({omega, adaptive});
    return &pool.back();
}

void loopcd_combine_logits_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const auto * p = (const loopcd_logits_params *) userdata;

    const int64_t V = dst->ne[0];
    const int64_t N = dst->ne[1];
    if (V <= 0 || N <= 0) {
        return;
    }
    for (int64_t r = ith; r < N; r += nth) {
        const float * zR = (const float *) ((const char *) src0->data + r * src0->nb[1]);
        const float * z1 = (const float *) ((const char *) src1->data + r * src1->nb[1]);
        float       * zo = (float *)       ((char *)       dst->data  + r * dst->nb[1]);

        float w = p->omega;
        if (p->adaptive) {
            float max1 = -std::numeric_limits<float>::infinity();
            float max2 = -std::numeric_limits<float>::infinity();
            for (int64_t v = 0; v < V; ++v) {
                const float val = zR[v];
                if (val >= max1) {
                    max2 = max1;
                    max1 = val;
                } else if (val > max2) {
                    max2 = val;
                }
            }
            if (std::isfinite(max1)) {
                double sum_exp = 0.0;
                for (int64_t v = 0; v < V; ++v) {
                    sum_exp += std::exp((double) (zR[v] - max1));
                }
                if (sum_exp > 0.0 && std::isfinite(sum_exp)) {
                    const float p1 = (float) (1.0 / sum_exp);
                    const float p2 = std::isfinite(max2) ? (float) (std::exp((double) (max2 - max1)) / sum_exp) : 0.0f;
                    const float margin = std::clamp(p1 - p2, 0.0f, 1.0f);
                    w = p->omega * (1.0f - margin);
                }
            }
        }

        for (int64_t v = 0; v < V; ++v) {
            zo[v] = zR[v] + w * (zR[v] - z1[v]);
        }
    }
}

} // namespace


int llama_model_inkling2_loop::layer_phys(int il) const {
    if (il < n_phys) {
        return il;
    }
    if (loopcd_aux_base > 0 && il >= loopcd_aux_base) {
        return (int) core_end + (il - loopcd_aux_base);
    }
    return (int) core_start + (il - n_phys) % (int) (core_end - core_start);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    if (const char * env_loops = std::getenv("MODCHIP_INK2_LOOPS"); env_loops && env_loops[0]) {
        const int req = std::atoi(env_loops);
        if (req >= 1 && req <= 6) {
            n_passes = (uint32_t) req;
            if (n_passes == 1) {
                varying = true;
            }
        }
    }
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !gate_rank || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block || core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                core_start, core_end, block, n_passes, gate_rank, n_phys));
    }
    size_t n_slot = n_phys + (size_t) (n_passes - 1)*(core_end - core_start);
    const int   loopcd_mode  = get_loopcd_mode();
    const float loopcd_omega = get_loopcd_omega(loopcd_mode);
    if ((loopcd_mode == 1 || loopcd_mode == 2) && loopcd_omega != 0.0f && n_passes > 1) {
        loopcd_aux_base = (int) n_slot;
        n_slot += (size_t) (n_phys - core_end);
    } else {
        loopcd_aux_base = 0;
    }
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, TENSOR_NO_SCALE);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }
}

void llama_model_inkling2_loop::post_arch_tensors(llama_model_loader &) {
    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama_model_inkling2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;

    auto * cur = build_inputs();
    std::vector<ggml_tensor *> blocks;

    // DSpark target features are indexed by layer visit, not by cache slot
    int visit = 0;

    for (int il = 0; il < start; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    const int   loopcd_mode   = get_loopcd_mode();
    const float loopcd_omega  = get_loopcd_omega(loopcd_mode);
    const int   loopcd_ref    = get_loopcd_ref(loopcd_mode);
    const bool  loopcd_blocks = get_loopcd_blocks();
    ggml_tensor * pass_ref_cur = nullptr;
    std::vector<ggml_tensor *> pass_ref_blocks;

    // every pass starts from the prelude output
    auto * prelude = cur;
    const auto prelude_blocks = blocks;
    for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
            res->t_layer_inp[visit++] = cur;
            if (pass == 0) {
                cur = build_layer(il, ip, cur, blocks);
                continue;
            }
            const auto & loop = m.loop_layers[ip - start];
            cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query), &loop);
        }
        if ((int) pass == loopcd_ref) {
            pass_ref_cur = cur;
            pass_ref_blocks = blocks;
        }
    }

    // LoopCD-Hidden (Eq. 2): zero-overhead hidden-state extrapolation before Coda
    if ((loopcd_mode == 0 || loopcd_mode == 3) && loopcd_omega != 0.0f &&
        pass_ref_cur != nullptr && m.n_passes > 1 && loopcd_ref < (int) m.n_passes - 1) {
        cur = ggml_add(ctx0, cur, ggml_scale(ctx0, ggml_sub(ctx0, cur, pass_ref_cur), loopcd_omega));
        if (loopcd_blocks) {
            for (size_t bi = prelude_blocks.size(); bi < blocks.size() && bi < pass_ref_blocks.size(); ++bi) {
                blocks[bi] = ggml_add(ctx0, blocks[bi], ggml_scale(ctx0, ggml_sub(ctx0, blocks[bi], pass_ref_blocks[bi]), loopcd_omega));
            }
        }
    }

    for (int il = end; il < m.n_phys; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }
    GGML_ASSERT(visit == n_layer);
    build_output(cur, blocks);

    // LoopCD-Logits (Eq. 3 fixed / Eq. 4 adaptive margin-gated): auxiliary Coda + lm_head on pass_ref
    if ((loopcd_mode == 1 || loopcd_mode == 2) && loopcd_omega != 0.0f &&
        pass_ref_cur != nullptr && m.loopcd_aux_base > 0 && m.n_passes > 1 && loopcd_ref < (int) m.n_passes - 1) {
        ggml_tensor * embd_R   = res->t_embd;
        ggml_tensor * logits_R = res->t_logits;

        ggml_tensor * ref_cur = pass_ref_cur;
        std::vector<ggml_tensor *> ref_blocks = pass_ref_blocks;
        for (int ip = end; ip < m.n_phys; ++ip) {
            const int il_aux = m.loopcd_aux_base + (ip - end);
            ref_cur = build_layer(il_aux, ip, ref_cur, ref_blocks);
        }
        build_output(ref_cur, ref_blocks);
        ggml_tensor * logits_ref = res->t_logits;

        ggml_tensor * combined = nullptr;
        if (loopcd_mode == 2 && modchip_ink2::tensor_on_cpu(model.output)) {
            ggml_tensor * args[2] = { logits_R, logits_ref };
            combined = ggml_custom_4d(
                    ctx0, GGML_TYPE_F32,
                    logits_R->ne[0], logits_R->ne[1], logits_R->ne[2], logits_R->ne[3],
                    args, 2,
                    loopcd_combine_logits_op,
                    GGML_N_TASKS_MAX,
                    intern_loopcd_params(loopcd_omega, 1));
        } else {
            // Fixed Eq. 3 (all backends: CPU, Metal, CUDA, Vulkan, SYCL) or GPU fallback
            combined = ggml_add(ctx0, logits_R, ggml_scale(ctx0, ggml_sub(ctx0, logits_R, logits_ref), loopcd_omega));
        }
        cb(combined, "result_output", -1);
        res->t_logits = combined;
        res->t_embd   = embd_R;
    }
}
