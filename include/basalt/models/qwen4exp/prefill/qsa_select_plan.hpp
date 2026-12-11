// include/basalt/models/qwen4exp/prefill/qsa_select_plan.hpp - pure host planning for QSA prefill block scoring
// and partitioned radix Top-K selection (reach-sized row stride, L2-scaled query window, sm_89+ FP8 MMA routing,
// and deep-context FP32 3xTF32 scorer selection). Header-only and CUDA-free so host unit tests exercise exact rules.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa_two_pass.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace basalt::prefill {

/// Deep-context FP32 prefill precision policy for `--qsa-idx fp32` (`!idx_fp8`):
///   - `BASALT_QSA_PREFILL_FP32` unset / `"auto"` -> switch `!idx_fp8` from 7-bit BF16 MMA to 3xTF32 (~20-bit) once
///     `tp_nbid >= kAutoFp32Blocks` (4,096 blocks, preserving full BF16 throughput across standard contexts while
///     protecting long-tail Top-K recall on deep `--qsa-idx fp32` presets and matching decode's FP32 indexer scoring).
///   - `"1"` / `"on"` / `"true"` / `"yes"` / `"fp32"` / `"tf32x3"` (case-insensitive) -> always use 3xTF32 (`threshold = 0`).
///   - `"0"` / `"off"` / `"false"` / `"no"` / `"bf16"` (case-insensitive) -> keep BF16 MMA at all depths (`threshold = INT64_MAX`).
///   - positive integer `<blocks>` -> custom block threshold.
inline constexpr int64_t kAutoFp32Blocks = 4096;

/// Target L2 score-window budget: 2/3 of the executing GPU's physical L2 cache (`cudaDevAttrL2CacheSize`),
/// clamped to `[4 MiB, 64 MiB]` (24 MiB on RTX 4070's 36 MiB L2; 48 MiB on RTX 4090's 72 MiB L2; defaults to 24 MiB
/// when `l2_bytes <= 0` for deterministic offline host planning tests).
inline constexpr int64_t kDefaultWindowScoreBytes = 24ll << 20;
inline constexpr int64_t kMinWindowScoreBytes = 4ll << 20;
inline constexpr int64_t kMaxWindowScoreBytes = 64ll << 20;

namespace qsa_plan_detail {

inline std::string_view trim_sv(const char* s) noexcept {
    if (s == nullptr) return {};
    std::string_view v(s);
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t' || v.front() == '\r' || v.front() == '\n'))
        v.remove_prefix(1);
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t' || v.back() == '\r' || v.back() == '\n'))
        v.remove_suffix(1);
    return v;
}

inline bool ieq_sv(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
            return false;
    }
    return true;
}

}  // namespace qsa_plan_detail

inline constexpr int64_t qsa_l2_window_score_bytes(int64_t l2_bytes) noexcept {
    if (l2_bytes <= 0) return kDefaultWindowScoreBytes;
    const int64_t target = (l2_bytes * 2) / 3;
    return std::clamp(target, kMinWindowScoreBytes, kMaxWindowScoreBytes);
}

inline bool parse_qsa_fp8_mma_enabled(const char* env_val) noexcept {
    const std::string_view v = qsa_plan_detail::trim_sv(env_val);
    if (v.empty()) return true;
    if (v == "0" || qsa_plan_detail::ieq_sv(v, "off") || qsa_plan_detail::ieq_sv(v, "false") ||
        qsa_plan_detail::ieq_sv(v, "no")) {
        return false;
    }
    if (v == "1" || qsa_plan_detail::ieq_sv(v, "on") || qsa_plan_detail::ieq_sv(v, "true") ||
        qsa_plan_detail::ieq_sv(v, "yes")) {
        return true;
    }
    int64_t n = 0;
    std::string_view num = v;
    if (!num.empty() && num.front() == '+') num.remove_prefix(1);
    if (!num.empty()) {
        const auto [ptr, ec] = std::from_chars(num.data(), num.data() + num.size(), n, 10);
        if (ec == std::errc{} && ptr == num.data() + num.size()) return n != 0;
    }
    return true;
}

inline int64_t parse_qsa_prefill_fp32_threshold(const char* env_val, bool exp_select_3x = false) noexcept {
    if (exp_select_3x) return 0;
    const std::string_view v = qsa_plan_detail::trim_sv(env_val);
    if (v.empty() || qsa_plan_detail::ieq_sv(v, "auto")) return kAutoFp32Blocks;
    if (v == "1" || qsa_plan_detail::ieq_sv(v, "on") || qsa_plan_detail::ieq_sv(v, "true") ||
        qsa_plan_detail::ieq_sv(v, "yes") || qsa_plan_detail::ieq_sv(v, "fp32") ||
        qsa_plan_detail::ieq_sv(v, "tf32x3")) {
        return 0;
    }
    if (v == "0" || qsa_plan_detail::ieq_sv(v, "off") || qsa_plan_detail::ieq_sv(v, "false") ||
        qsa_plan_detail::ieq_sv(v, "no") || qsa_plan_detail::ieq_sv(v, "bf16")) {
        return INT64_MAX;
    }
    int64_t blocks = 0;
    std::string_view num = v;
    if (!num.empty() && num.front() == '+') num.remove_prefix(1);
    if (!num.empty()) {
        const auto [ptr, ec] = std::from_chars(num.data(), num.data() + num.size(), blocks, 10);
        if (ec == std::errc{} && ptr == num.data() + num.size() && blocks > 0) return blocks;
    }
    return kAutoFp32Blocks;
}

struct QsaPrefillSelectPlan {
    int64_t sel_win = 256;
    int64_t sel_stride = 64;
    bool force_3x = false;   ///< skip BF16/FP8 single-pass MMA and two-pass approximations in favor of 3xTF32
};

inline QsaPrefillSelectPlan plan_qsa_prefill_select(int64_t sel_batch, int64_t max_blocks, int64_t tp_nbid,
                                                    uint64_t tp_bytes, bool idx_fp8, bool bf16_ready,
                                                    int64_t fp32_threshold_blocks, int64_t l2_bytes = 0,
                                                    bool fp8_mma_ready = false) noexcept {
    namespace tp = basalt::kernels::two_pass;
    QsaPrefillSelectPlan p;
    p.sel_win = std::max<int64_t>(1, sel_batch);
    p.sel_stride = std::max<int64_t>(64, max_blocks);
    p.force_3x = (fp32_threshold_blocks <= 0) || (!idx_fp8 && tp_nbid >= fp32_threshold_blocks);

    if (max_blocks <= 0 || sel_batch <= 0) return p;

    const int64_t cols = std::max<int64_t>(64, std::min<int64_t>(max_blocks, (tp_nbid + 2 + 63) / 64 * 64));
    p.sel_stride = cols;

    // Scale one sub-batch's FP32 score window to 2/3 of the card's L2 cache (24 MiB on 36 MiB Ada RTX 4070) so L2
    // holds `m.sel_scores` between scoring and partitioned radix Top-K select even when `layout.cpp` widens `sel_batch`.
    const int64_t window_score_bytes = qsa_l2_window_score_bytes(l2_bytes);
    const int64_t max_rows = std::min((sel_batch * max_blocks) / cols, window_score_bytes / (cols * 4));
    const int64_t min_win = std::min<int64_t>(256, p.sel_win);
    int64_t target_win = std::clamp<int64_t>((max_rows / 256) * 256, min_win, 4096);
    const bool single_pass_mma = idx_fp8 ? fp8_mma_ready : bf16_ready;
    const bool may_use_two_pass = !p.force_3x && !single_pass_mma && (tp_nbid + 1 >= tp::kMinBlocks);
    if (may_use_two_pass) {
        while (target_win > min_win && tp::layout(target_win, cols).total > tp_bytes) {
            target_win -= 256;
        }
    }
    p.sel_win = target_win;
    return p;
}

/// Partitioned radix Top-K (`qsa_block_topk_part`) uses `m.attn` for multi-partition candidate lists, which is safe
/// whenever `two_pass` did not claim `m.attn` for key norms (`!tp_ok`) — covering BF16 MMA, FP8 MMA, and 3xTF32.
inline constexpr bool qsa_can_use_topk_part(bool tp_ok) noexcept {
    return !tp_ok;
}

}  // namespace basalt::prefill
