// include/basalt/models/qwen4exp/prefill/qsa_select_plan.hpp - pure host planning for QSA prefill block scoring
// and partitioned radix Top-K selection (reach-sized row stride, L2-resident query window, and deep-context FP32
// 3xTF32 scorer selection). Header-only and CUDA-free so host unit tests exercise the exact production rules.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa_two_pass.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::prefill {

/// Deep-context FP32 prefill precision policy for `--qsa-idx fp32` (`!idx_fp8`), parsed via
/// `basalt::platform::env_qsa_prefill_fp32(kAutoFp32Blocks)`:
///   - `BASALT_QSA_PREFILL_FP32` unset / `"auto"` -> switch `!idx_fp8` from 7-bit BF16 MMA to 3xTF32 (~20-bit) once
///     `tp_nbid >= kAutoFp32Blocks` (65,536 indexer blocks = 262,144 tokens at `idx_block = 4`, preserving full BF16
///     Tensor Core throughput across standard <=256K contexts while protecting long-tail Top-K recall on 512K-1M
///     `--qsa-idx fp32` presets and matching decode's exact FP32 indexer scoring).
///   - `"1"` / `"on"` / `"fp32"` / `"tf32x3"` -> always use 3xTF32 (`threshold = 0`).
///   - `"0"` / `"off"` / `"bf16"` -> keep single-pass BF16 MMA at all depths (`threshold = INT64_MAX`).
///   - positive integer `<blocks>` -> custom indexer-block threshold (1 block = `idx_block = 4` tokens).
inline constexpr int64_t kAutoFp32Blocks = 65536;

struct QsaPrefillSelectPlan {
    int64_t sel_win = 256;
    int64_t sel_stride = 64;
    bool force_3x = false;   ///< skip BF16 and two-pass approximations in favor of 3xTF32 (`qsa_block_scores_tc`)
};

inline QsaPrefillSelectPlan plan_qsa_prefill_select(int64_t sel_batch, int64_t max_blocks, int64_t tp_nbid,
                                                    uint64_t tp_bytes, bool idx_fp8, bool bf16_ready,
                                                    int64_t fp32_threshold_blocks,
                                                    int64_t l2_cache_bytes = 36ll << 20) noexcept {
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

    // Size one sub-batch's FP32 scores to 2/3 of the card's actual L2 cache (clamped to [8 MiB, 48 MiB]; 24 MiB on
    // RTX 4070's 36 MiB L2) so scores stay L2-resident between scoring and Top-K select without hardcoding one SKU.
    const int64_t window_score_bytes =
        (l2_cache_bytes > 0) ? std::clamp<int64_t>((l2_cache_bytes * 2) / 3, 8ll << 20, 48ll << 20) : (24ll << 20);
    const int64_t fit_rows = std::max<int64_t>(1, (sel_batch * max_blocks) / cols);
    const int64_t l2_rows = std::max<int64_t>(1, window_score_bytes / (cols * 4));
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
