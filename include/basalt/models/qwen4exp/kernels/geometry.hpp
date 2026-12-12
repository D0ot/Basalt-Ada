// include/basalt/models/qwen4exp/kernels/geometry.hpp - active model geometry contract shared by qwen4exp kernels, prefill, and decode.
#pragma once

#include <cstdint>

namespace basalt::core {

/// The model's geometry, taken from the model definition and the artifact's own metadata. Every field here
/// is a number a kernel depends on, so a change is a change to a kernel contract and not a tuning knob.
struct ModelGeometry {
    int64_t n_embd = 2560;
    int64_t n_layers = 48;
    int64_t qsa_interval = 4;      ///< every 4th layer is full attention: layers 3, 7, ... 47

    // GDN (36 layers)
    int64_t ssm_state_size = 128;
    int64_t ssm_k_heads = 16;
    int64_t ssm_v_heads = 48;
    int64_t ssm_d_conv = 4;
    int64_t ssm_conv_channels = 10240;   ///< 2*128*16 + 128*48
    int64_t ssm_value_dim = 6144;        ///< 128 * 48

    // QSA (12 layers)
    int64_t n_head = 24;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;
    int64_t idx_q_heads = 4;
    int64_t idx_key_dim = 128;

    // gated residual, on every layer
    int64_t hc = 4;
    int64_t hc_lr = 320;

    // MoE, on every layer
    int64_t n_expert = 512;
    int64_t n_expert_used = 10;
    int64_t n_ff = 640;

    // PLE (Engram) & vocabulary
    int64_t ple_head_dim = 160;
    int64_t n_vocab = 248320;

    int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention. Derived, not a second list.
    int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
    /// S2 (Q2_0) single-expert blob size for MTP / canonical S2 experts.
    uint64_t s2_blob_bytes() const { return 3ull * ((uint64_t) n_embd * (uint64_t) n_ff * 18ull / 64ull); }
};

/// Active model geometry for the loaded qwen4exp model (defaults to Flash-Next 2560/48/640/10).
const ModelGeometry& active_geometry();
bool has_active_geometry() noexcept;
void set_active_geometry(const ModelGeometry& g);

/// True for the full-attention layers (`full_attention_interval = 4`).
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

}  // namespace basalt::core
