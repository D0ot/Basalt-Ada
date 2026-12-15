// CPU-only validation and float64 unit normalization of a refusal-direction bank GGUF.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::cli {

/// Parse and validate a refusal-direction bank GGUF against `(n_layers, n_embd)`.
/// Populates `dir` (`[n_layers * n_embd]`, normalized to unit length in float64 for steered layers),
/// `scales` (`[n_layers]`, 1.0f for steered layers, 0.0f otherwise), and `steered` (count of steered layers).
inline bool parse_refusal_bank(const std::string& path, int64_t n_layers, int64_t n_embd,
                               std::vector<float>& dir, std::vector<float>& scales, int& steered,
                               std::string& err) {
    steered = 0;
    dir.clear();
    scales.clear();
    if (n_layers <= 1 || n_embd <= 0) {
        err = path + ": invalid target geometry for refusal bank";
        return false;
    }
    dir.assign((size_t) (n_layers * n_embd), 0.0f);
    scales.assign((size_t) n_layers, 0.0f);
    std::vector<bool> have((size_t) n_layers, false);
    try {
        basalt::GgufFile f(path);
        const basalt::MetaValue* arch = f.get("general.architecture");
        if (arch == nullptr || arch->s != "controlvector") {
            err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
            return false;
        }
        const basalt::MetaValue* hint = f.get("controlvector.model_hint");
        if (hint != nullptr && hint->s != "qwen4exp") {
            err = path + ": the bank was made for '" + hint->s + "', not qwen4exp";
            return false;
        }
        for (const auto& [key, _] : f.metadata()) {
            if (key.rfind("maya.ablate.", 0) == 0) {
                err = path + ": a maya.ablate bank is an Inkling 2 bank (site=stream_moe, directions tensor); "
                       "this engine takes the refusal-direction bank (direction.<layer> tensors)";
                return false;
            }
        }
        int found = 0;
        for (const basalt::TensorInfo& t : f.tensors()) {
            if (t.name.rfind("direction.", 0) != 0) continue;
            if (t.name.size() == 10) {
                err = path + ": a tensor named 'direction.' carries no layer number";
                return false;
            }
            // the whole suffix is the layer number, past any embedded NUL the name may carry: 'direction.1\0junk' is no direction.1
            for (size_t i = 10; i < t.name.size(); ++i)
                if (t.name[i] < '0' || t.name[i] > '9') {
                    err = path + ": '" + t.name + "' is not direction.<layer> with a whole layer number";
                    return false;
                }
            const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);   // every suffix character is a digit, so no NUL cuts it short
            if (l < 1 || l >= n_layers) continue;   // layer 0 has no direction; past the model is ignored
            if (have[(size_t) l]) {
                err = path + ": layer " + std::to_string(l) + " has two direction tensors";
                return false;
            }
            if (t.type != 0 || t.elements() != (uint64_t) n_embd) {
                err = path + ": " + t.name + " must be " + std::to_string((long long) n_embd) + " f32";
                return false;
            }
            const uint64_t bytes = t.elements() * sizeof(float);
            const uint64_t data_bytes = f.file_size() > f.data_start() ? f.file_size() - f.data_start() : 0;
            if (t.offset > data_bytes || bytes > data_bytes - t.offset) {
                err = path + ": " + t.name + " data past the end of the file";
                return false;
            }
            const uint8_t* data = f.tensor_data(t);
            // reading floats through a misaligned pointer is undefined behavior, and a malformed offset can leave one
            if ((reinterpret_cast<uintptr_t>(data) & (alignof(float) - 1)) != 0) {
                err = path + ": " + t.name + " data is not aligned to a float";
                return false;
            }
            const float* src = reinterpret_cast<const float*>(data);
            for (int64_t j = 0; j < n_embd; ++j) {
                if (!std::isfinite(src[j])) {
                    err = path + ": " + t.name + " holds a non-finite value";
                    return false;
                }
                dir[(size_t) (l * n_embd + j)] = src[j];
            }
            have[(size_t) l] = true;
            ++found;
        }
        if (found == 0) {
            err = path + ": no direction.<layer> tensors";
            return false;
        }
        for (int64_t l = 1; l < n_layers; ++l) {
            if (!have[(size_t) l]) continue;
            float* row = dir.data() + (size_t) l * n_embd;
            double nrm = 0.0;
            for (int64_t j = 0; j < n_embd; ++j) nrm += (double) row[j] * row[j];
            nrm = std::sqrt(nrm);
            if (!(nrm > 0.0)) continue;   // a zero direction is unsteered, as in the cvec loader
            for (int64_t j = 0; j < n_embd; ++j) row[j] = (float) ((double) row[j] / nrm);
            scales[(size_t) l] = 1.0f;
            ++steered;
        }
        if (steered == 0) {
            err = path + ": no nonzero directions in layers 1.." + std::to_string(n_layers - 1);
            return false;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
