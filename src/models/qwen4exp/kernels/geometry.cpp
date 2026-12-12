// src/models/qwen4exp/kernels/geometry.cpp - active qwen4exp model geometry state owned by model_qwen4exp_kernels.
#include "basalt/models/qwen4exp/kernels/geometry.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

namespace basalt::core {

namespace {
ModelGeometry g_active_geo{};
bool g_active_geo_set = false;
}  // namespace

const ModelGeometry& active_geometry() { return g_active_geo; }
bool has_active_geometry() noexcept { return g_active_geo_set; }

void set_active_geometry(const ModelGeometry& g) {
    g_active_geo = g;
    g_active_geo_set = true;
    basalt::kernels::ple_set_geometry((int) g.n_embd, (int) g.ple_head_dim);
    basalt::kernels::gdn_prompt_set_v_heads((int) g.ssm_v_heads);
}

}  // namespace basalt::core
