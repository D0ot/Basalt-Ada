// include/basalt/models/qwen4exp/prefill/qsa_select_plan.hpp - pure host planning for QSA prefill block scoring
// and partitioned radix Top-K selection (reach-sized row stride, L2-resident query window, and deep-context FP32
// 3xTF32 scorer selection). Header-only and CUDA-free so host unit tests exercise the exact production rules.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa_two_pass.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::prefill {

/// Deep-context FP32 prefill precision policy for `--qsa-idx fp32` (`!idx_fp8`):
///   - `BASALT_QSA_PREFILL_FP32` unset / `"auto"` -> switch `!idx_fp8` from 7-bit BF16 MMA to 3xTF32 (~20-bit) once
///     `tp_nbid >= kAutoFp32Blocks` (65,536 indexer blocks = 262,144 tokens at `idx_block = 4`, preserving full BF16
///     Tensor Core throughput across standard <=256K contexts while protecting long-tail Top-K recall on 512K-1M
///     `--qsa-idx fp32` presets and matching decode's exact FP32 indexer scoring).
///   - `"1"` / `"on"` / `"fp32"` / `"tf32x3"` -> always use 3xTF32 (`threshold = 0`).
///   - `"0"` / `"off"` / `"bf16"` -> keep single-pass BF16 MMA at all depths (`threshold = INT64_MAX`).
///   - positive integer `<blocks>` -> custom indexer-block threshold (1 block = `idx_block = 4` tokens).
inline constexpr int64_t kAutoFp32Blocks = 65536;

inline int64_t parse_qsa_prefill_fp32_threshold(const char* env_val, bool exp_select_3x = false) noexcept {
    if (exp_select_3x) return 0;
    if (env_val == nullptr) return kAutoFp32Blocks;
    const char* b = env_val;
    while (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n') ++b;
    const char* e = b + std::strlen(b);
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) --e;
    const size_t n = static_cast<size_t>(e - b);
    if (n == 0) return kAutoFp32Blocks;
    char lo[16]{};
    if (n < sizeof(lo)) {
        for (size_t i = 0; i < n; ++i) {
            const unsigned char c = static_cast<unsigned char>(b[i]);
            lo[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c);
        }
        if (std::strcmp(lo, "auto") == 0 || std::strcmp(lo, "default") == 0) return kAutoFp32Blocks;
        if (std::strcmp(lo, "1") == 0 || std::strcmp(lo, "on") == 0 || std::strcmp(lo, "true") == 0 ||
            std::strcmp(lo, "yes") == 0 || std::strcmp(lo, "y") == 0 || std::strcmp(lo, "t") == 0 ||
            std::strcmp(lo, "fp32") == 0 || std::strcmp(lo, "tf32x3") == 0) {
            return 0;
        }
        if (std::strcmp(lo, "0") == 0 || std::strcmp(lo, "off") == 0 || std::strcmp(lo, "false") == 0 ||
            std::strcmp(lo, "no") == 0 || std::strcmp(lo, "n") == 0 || std::strcmp(lo, "f") == 0 ||
            std::strcmp(lo, "bf16") == 0) {
            return INT64_MAX;
        }
    }
    if (b[0] == '+' || b[0] == '-') {
        if (b[0] == '-') return kAutoFp32Blocks;
    }
    char num_buf[32]{};
    if (n >= sizeof(num_buf)) return kAutoFp32Blocks;
    std::memcpy(num_buf, b, n);
    char* end = nullptr;
    errno = 0;
    const long long blocks = std::strtoll(num_buf, &end, 10);
    if (errno == 0 && end == num_buf + n && blocks > 0) return static_cast<int64_t>(blocks);
    return kAutoFp32Blocks;
}

struct QsaPrefillSelectPlan {
    int64_t sel_win = 256;
    int64_t sel_stride = 64;
    bool force_3x = false;   ///< skip BF16 and two-pass approximations in favor of 3xTF32 (`qsa_block_scores_tc`)
};

inline QsaPrefillSelectPlan plan_qsa_prefill_select(int64_t sel_batch, int64_t max_blocks, int64_t tp_nbid,
                                                    uint64_t tp_bytes, bool idx_fp8, bool bf16_ready,
                                                    int64_t fp32_threshold_blocks) noexcept {
    namespace tp = basalt::kernels::two_pass;
    QsaPrefillSelectPlan p;
    p.sel_win = std::max<int64_t>(1, sel_batch);
    p.sel_stride = std::max<int64_t>(1, max_blocks);
    p.force_3x = (fp32_threshold_blocks <= 0) || (!idx_fp8 && tp_nbid >= fp32_threshold_blocks);

    if (max_blocks <= 0 || sel_batch <= 0) return p;

    const int64_t reach = std::max<int64_t>(0, tp_nbid) + 2;
    const int64_t rounded = ((reach + 63) / 64) * 64;
    const int64_t cols = std::max<int64_t>(1, std::min<int64_t>(max_blocks, std::max<int64_t>(64, rounded)));
    p.sel_stride = cols;

    // Keep one sub-batch's FP32 scores within 24 MiB so Ada's 36 MiB L2 holds them between scoring and Top-K select,
    // even when `layout.cpp` widens `sel_batch` (e.g. 2048 at T=2048) inside the shared MoE scratch region at 512K-1M.
    constexpr int64_t kWindowScoreBytes = 24ll << 20;
    const int64_t fit_rows = std::max<int64_t>(1, (sel_batch * max_blocks) / cols);
    const int64_t l2_rows = std::max<int64_t>(1, kWindowScoreBytes / (cols * 4));
    const int64_t max_rows = std::min(fit_rows, l2_rows);
    const int64_t min_win = std::min<int64_t>(fit_rows, std::min<int64_t>(256, p.sel_win));
    const int64_t max_win = std::max<int64_t>(min_win, std::min<int64_t>(fit_rows, 4096));
    int64_t target_win = std::clamp<int64_t>((max_rows / 256) * 256, min_win, max_win);
    const bool may_use_two_pass = !p.force_3x && (idx_fp8 || !bf16_ready) && (tp_nbid + 1 >= tp::kMinBlocks);
    if (may_use_two_pass) {
        while (target_win > min_win && tp::layout(target_win, cols).total > tp_bytes) {
            target_win -= 256;
        }
    }
    p.sel_win = target_win;
    return p;
}

/// Partitioned radix Top-K (`qsa_block_topk_part`) uses `m.attn` for multi-partition candidate lists, which is safe
/// whenever `two_pass` did not claim `m.attn` for key norms (`!tp_ok`) — covering BF16 MMA, 3xTF32, and FP8 `< 1M`.
inline constexpr bool qsa_can_use_topk_part(bool tp_ok) noexcept {
    return !tp_ok;
}

}  // namespace basalt::prefill
