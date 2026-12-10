// models/qwen4exp/load/ple_io.hpp - PLE I/O mode policy and `--ple-model` source/compatibility helpers.
#pragma once

#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

namespace basalt::models::qwen4exp::generate {

/// `--ple-io auto` opens the table direct and decides once the expert tier is placed and filled: the table goes into
/// RAM when the tier holds every expert the GPUs do not (none left to the file and the OS cache), the RAM this process
/// may use is `known` (a container's limit read, not only the host's), and what is still available above the reserve
/// holds the table.  The tier is sized before the table takes anything, so the table never shrinks it.
inline bool ple_auto_ram(bool experts_whole, bool known, uint64_t available, uint64_t reserve, uint64_t table_bytes) {
    return experts_whole && known && available > reserve && available - reserve >= table_bytes;
}

/// True when two model paths refer to the same underlying file (handling symlinks and relative paths, with a lexical
/// fallback when files do not exist on disk yet).
inline bool same_ple_model_path(const std::string& a, const std::string& b) {
    if (a == b) return true;
    if (a.empty() || b.empty()) return false;
    std::error_code ec;
    const bool ex_a = std::filesystem::exists(a, ec) && !ec;
    ec.clear();
    const bool ex_b = std::filesystem::exists(b, ec) && !ec;
    if (ex_a && ex_b) {
        ec.clear();
        const bool eq = std::filesystem::equivalent(a, b, ec);
        if (!ec) return eq;
    }
    ec.clear();
    const auto ca = std::filesystem::weakly_canonical(a, ec);
    if (ec) return false;
    const auto cb = std::filesystem::weakly_canonical(b, ec);
    if (ec) return false;
    return ca == cb;
}

/// Active PLE source path: `--ple-model` when set and distinct from `--model`, otherwise `--model`
/// (ensuring symlink or relative aliases pointing to `--model` reuse its registered virtual GGUF view).
inline const std::string& ple_model_source(const Options& o) {
    return (o.ple_model.empty() || same_ple_model_path(o.ple_model, o.model)) ? o.model : o.ple_model;
}

/// Minimum valid row count for `per_layer_token_embd.weight` implied by `head_offsets` + `head_vocab_sizes`.
inline uint64_t ple_min_rows(const basalt::kernels::PleConsts& c) {
    uint64_t need = 0;
    for (int h = 0; h < basalt::kernels::PLE_N_HEADS; ++h) {
        if (c.vocab[h] == 0 || c.offset[h] > UINT64_MAX - c.vocab[h]) return 0;
        const uint64_t end = c.offset[h] + c.vocab[h];
        if (end > need) need = end;
    }
    return need;
}

/// Converter packs may pad `per_layer_token_embd.weight` to a small block boundary (e.g. +90 rows to 128-row align),
/// while an incompatible family table (e.g. 320M-row Qwen3.8 vs 160M-row Qwen4) differs by tens of millions of rows.
inline bool ple_rows_compatible(uint64_t table_rows, const basalt::kernels::PleConsts& c, uint64_t max_pad = 4096) {
    const uint64_t min_rows = ple_min_rows(c);
    if (min_rows == 0 || table_rows < min_rows) return false;
    return table_rows - min_rows <= max_pad;
}

inline bool ple_consts_equal(const basalt::kernels::PleConsts& a, const basalt::kernels::PleConsts& b) {
    for (int i = 0; i < basalt::kernels::NGRAM_SIZE; ++i)
        if (a.mult[i] != b.mult[i]) return false;
    for (int h = 0; h < basalt::kernels::PLE_N_HEADS; ++h)
        if (a.vocab[h] != b.vocab[h] || a.offset[h] != b.offset[h]) return false;
    return true;
}

/// Resolve and validate active PLE hash/layout constants across trunk (`--model`) and optional `--ple-model`.
/// When the trunk lacks complete `qwen4exp.ple.*` metadata (e.g. stripped metadata) and `--ple-model` carries
/// complete `qwen4exp.ple.*` arrays, adopts `--ple-model`'s constants instead of silently falling back to the
/// 320M-row 122B defaults; always verifies the resolved constants fit `table_rows`.
inline bool resolve_ple_consts(bool trunk_has_consts, const basalt::kernels::PleConsts& trunk_consts,
                               bool external_ple, bool ple_has_consts, const basalt::kernels::PleConsts& ple_consts,
                               uint64_t table_rows, uint64_t trunk_ple_tensor_rows,
                               const std::string& model_path, const std::string& ple_src,
                               basalt::kernels::PleConsts& out, std::string& err) {
    if (external_ple && !trunk_has_consts && trunk_ple_tensor_rows > 0 && trunk_ple_tensor_rows != table_rows) {
        err = "--ple-model " + ple_src + " has " + std::to_string(table_rows) + " rows, expected " +
              std::to_string(trunk_ple_tensor_rows) + " rows to match " + model_path;
        return false;
    }
    if (trunk_has_consts) {
        if (external_ple && ple_has_consts && !ple_consts_equal(trunk_consts, ple_consts)) {
            err = "--ple-model " + ple_src + " has qwen4exp.ple.* hash constants that do not match " + model_path;
            return false;
        }
        out = trunk_consts;
    } else if (external_ple && ple_has_consts) {
        out = ple_consts;
    } else {
        out = trunk_consts;
    }
    if (!ple_rows_compatible(table_rows, out)) {
        err = "PLE table " + ple_src + " has " + std::to_string(table_rows) + " rows, incompatible with " +
              model_path + " (expected >= " + std::to_string(ple_min_rows(out)) + " rows)";
        return false;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::generate
