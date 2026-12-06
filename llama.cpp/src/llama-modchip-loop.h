#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_hparams;

// Native Recurrent-Depth Loop-Adapter for Qwen4-35B-A3B (qwen4exp)
// Implements Open-Channel v4 FourStreamWorkspaceEntry, GroupedCrossPassMixer,
// and optional LoopCD-Hidden directly over 4-stream HyperConnection residuals [n_embd, hc, T].
// Loads MIT-compatible pre-folded safetensors bundles (mlx/default_t* and sushi/default_t*)
// onto the Core layer's backend buffer (CPU, CUDA, Metal, Vulkan).
struct llama_modchip_loop_adapter {
    struct mixer_weights {
        ggml_tensor * norm_1p = nullptr; // F32 [hidden_size, hc_count] = 1 + raw_weight
        ggml_tensor * mix_a   = nullptr; // F32 [hc_dim, mixer_rank]    (transposed from mix_a_t)
        ggml_tensor * mix_b   = nullptr; // F32 [mixer_rank, hc_dim]    (transposed from mix_b_t)
    };

    struct pass_mixer_gates {
        ggml_tensor * gamma_eff           = nullptr; // F32 [hidden_size, hc_count]
        ggml_tensor * one_plus_dkappa_eff = nullptr; // F32 [hidden_size, hc_count]
    };

    struct pass_gates {
        ggml_tensor * entry_gs_tanh = nullptr; // F32 [hidden_size, hc_count]
        ggml_tensor * entry_gm_eff  = nullptr; // F32 [hidden_size, hc_count]
        std::unordered_map<int, pass_mixer_gates> mixers;
    };

    // Parsed manifest configuration
    bool loaded             = false;
    int  num_passes         = 1;     // effective T (can be overridden by --loop-passes within [1, bundle_num_passes])
    int  bundle_num_passes  = 1;     // number of passes present in the safetensors file
    int  core_start         = 12;
    int  core_end           = 28;
    int  hc_count           = 4;
    int  hidden_size        = 2048;
    int  entry_rank         = 128;
    int  mixer_rank         = 128;

    std::vector<int> mixer_layers;
    bool mixer_source_core_exit = true;  // "core_exit" vs "layer_tap"
    bool s_hat_rms_match        = true;  // "rms_match" vs "mul_ref_rms"
    bool delta_rms_match        = true;  // Open-Channel v4 delta RMS-matching + tanh gates
    bool sushi_compat           = false; // true when *_tanh already folded into raw keys

    float loop_cd_omega          = 0.0f;
    bool  loop_cd_ref_first      = true; // "first" vs "prev"
    bool  loop_cd_rms_per_stream = true; // "per_stream" vs "global"
    bool  loop_cd_rms_match      = true;
    float eps                    = 1e-6f;

    // Optional per-stream Coda-entry linear pullback (e.g. HanaLLM B2+ at T=2: R_out[s] = h_T[s] + c_s * (h_T[s] - h_{T-1}[s]))
    bool               loop_pullback_active = false;
    std::vector<float> loop_pullback_coeffs;

    std::string source_path;

    // Shared weights (allocated with GGML_BACKEND_BUFFER_USAGE_WEIGHTS on target buft)
    ggml_tensor * entry_norm_s_1p = nullptr; // F32 [hidden_size, hc_count]
    ggml_tensor * entry_norm_a_1p = nullptr; // F32 [hidden_size, hc_count]
    ggml_tensor * entry_a         = nullptr; // F32 [2*hc_dim, entry_rank]
    ggml_tensor * entry_b         = nullptr; // F32 [entry_rank, hc_dim]
    ggml_tensor * pullback_c      = nullptr; // F32 [1, hc_count] (optional)

    std::unordered_map<int, mixer_weights> mixers;
    std::vector<pass_gates>                passes; // index (p - 1) for extra pass p = 1..bundle_num_passes-1

    // Backing GGML storage (owned)
    ggml_context *             ctx_weights  = nullptr;
    ggml_backend_buffer_t      buf_weights  = nullptr;
    ggml_backend_buffer_type_t weights_buft = nullptr;
    size_t                     alloc_bytes  = 0;

    llama_modchip_loop_adapter() = default;
    ~llama_modchip_loop_adapter();

    llama_modchip_loop_adapter(const llama_modchip_loop_adapter &) = delete;
    llama_modchip_loop_adapter & operator=(const llama_modchip_loop_adapter &) = delete;

    // Load from a directory containing loop_adapter_mlx.{safetensors,json}
    // or from a direct path to a .safetensors file (companion .json next to it).
    // If no_alloc == true, attaches a 0-byte dummy WEIGHTS buffer matching llama_model::load_tensors.
    // select_buft_fn(core_start) chooses the target buffer type (defaults to CPU if null).
    bool load(
            const std::string & path,
            const llama_hparams & hparams,
            bool no_alloc,
            const std::function<ggml_backend_buffer_type_t(int)> & select_buft_fn = nullptr);

    bool active() const { return loaded && num_passes > 1; }
    uint32_t n_extra_passes() const { return active() ? (uint32_t) (num_passes - 1) : 0u; }
    bool has_mixer(int il) const;
    int pass_slot(int pass_idx) const;

    ggml_backend_buffer_type_t memory_buft() const { return weights_buft; }
    size_t memory_bytes() const { return alloc_bytes; }

    // Graph builders (all operate on F32 [n_embd, hc, n_tokens] tensors)
    ggml_tensor * build_rms_match(ggml_context * ctx0, ggml_tensor * src, ggml_tensor * ref) const;

    ggml_tensor * build_workspace_entry(
            ggml_context * ctx0,
                     int   pass_idx,
             ggml_tensor * anchor,
             ggml_tensor * s_prev) const;

    ggml_tensor * build_cross_pass_mixer(
            ggml_context * ctx0,
                     int   pass_idx,
                     int   il,
             ggml_tensor * h_cur,
             ggml_tensor * m_src) const;

    ggml_tensor * build_loop_cd(
            ggml_context * ctx0,
             ggml_tensor * s_final,
             ggml_tensor * s_ref) const;

    ggml_tensor * build_loop_pullback(
            ggml_context * ctx0,
             ggml_tensor * s_final,
             ggml_tensor * s_penultimate) const;
};
