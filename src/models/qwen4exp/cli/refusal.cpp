// src/models/qwen4exp/cli/refusal.cpp - the refusal-direction bank GGUF, checked against the geometry it will steer.
// The bank is the control vector's project mode with unit directions and scale 1: the validated tables go to
// cvec_upload, so the bank rides every site the vector applies and the arithmetic is the vector's (the write
// fold's precise expf gate included).
#include "refusal.hpp"
#include "refusal_parse.hpp"

#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/log.hpp"

#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp::cli {

bool load_refusal(const std::string& path, const basalt::core::ModelGeometry& g, std::string& summary, std::string& err) {
    const int64_t L = g.n_layers, N = g.n_embd;
    std::vector<float> dir, s;
    int steered = 0;
    if (!parse_refusal_bank(path, L, N, dir, s, steered, err)) return false;
    // project mode, unit scale: the cvec kernel computes h -= s (h . v) v with s = 1.0, the bank's projection
    if (!basalt::kernels::cvec_upload(dir, s, 0, 1, (int) (L - 1), N, g.hc, err)) return false;
    // INFO carries this as one word (its line splits on whitespace); the log line below is the description
    summary = std::to_string(steered) + ":1-" + std::to_string(L - 1) + ":unit";
    basalt::log::info("basalt generate", "refusal direction: site=stream_moe layers=1..%lld steered=%d (unit directions)",
                      (long long) (L - 1), steered);
    return true;
}

}  // namespace basalt::models::qwen4exp::cli