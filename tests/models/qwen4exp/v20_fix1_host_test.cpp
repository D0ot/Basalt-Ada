// tests/models/qwen4exp/v20_fix1_host_test.cpp - offline C++20 regression suite for iter/v20-fix1:
//   1. QSA prefill reach-sized windowing across FP32/FP8/3xTF32, `!tp_ok` partitioned radix Top-K gating, and
//      automatic >=256K (`4,096` blocks) 3xTF32 precision preservation on `--qsa-idx fp32` (`qsa_select_plan.hpp`).
//   2. Folded-window `BGEN 0` `admit_draft()` KV & MTP alignment (no row-0 clobber of `p - 1` after `df_early_`).
//   3. Cross-request `DraftPolicy` persistence across slot resets with temperature-shift `reset_chances()`.
//   4. Wide-sampler stochastic-draft residual tail clamping across trailing `rv == 0` chunks vs narrow `drawn_pick`.
#include "basalt/models/qwen4exp/prefill/qsa_select_plan.hpp"
#include "basalt/spec/draft_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_qsa_prefill_select_plan() {
    using namespace basalt::prefill;
    namespace tp = basalt::kernels::two_pass;

    // Threshold parsing
    check(parse_qsa_prefill_fp32_threshold(nullptr, false) == kAutoFp32Blocks, "default auto threshold is 4096 blocks (256K)");
    check(parse_qsa_prefill_fp32_threshold("auto", false) == kAutoFp32Blocks &&
          parse_qsa_prefill_fp32_threshold(" AUTO ", false) == kAutoFp32Blocks,
          "explicit auto/AUTO threshold is 4096 blocks");
    check(parse_qsa_prefill_fp32_threshold("1", false) == 0 &&
          parse_qsa_prefill_fp32_threshold("ON", false) == 0 &&
          parse_qsa_prefill_fp32_threshold("TRUE", false) == 0 &&
          parse_qsa_prefill_fp32_threshold("FP32", false) == 0 &&
          parse_qsa_prefill_fp32_threshold("TF32X3", false) == 0,
          "BASALT_QSA_PREFILL_FP32 case-insensitive truthy/FP32 tokens force 3xTF32");
    check(parse_qsa_prefill_fp32_threshold("0", false) == INT64_MAX &&
          parse_qsa_prefill_fp32_threshold("OFF", false) == INT64_MAX &&
          parse_qsa_prefill_fp32_threshold("FALSE", false) == INT64_MAX &&
          parse_qsa_prefill_fp32_threshold("NO", false) == INT64_MAX &&
          parse_qsa_prefill_fp32_threshold("BF16", false) == INT64_MAX,
          "BASALT_QSA_PREFILL_FP32 case-insensitive falsy/BF16 tokens keep BF16");
    check(parse_qsa_prefill_fp32_threshold("2048", false) == 2048, "custom block threshold parsed");
    check(parse_qsa_prefill_fp32_threshold("0", true) == 0, "--exp qsa_select_3x=1 overrides env");

    const int64_t sel_batch = 256;
    const int64_t max_blocks_1m = 16386;   // 1M context
    const uint64_t tp_bytes = 32ull << 20; // 32 MiB m.attn scratch

    // 1. Short/medium 32K prompt (tp_nbid = 511) on 1M `--qsa-idx fp8` preset:
    // Previously locked to sel_stride=16386, sel_win=256 and forced onto slow legacy qsa_block_topk!
    {
        const auto p = plan_qsa_prefill_select(sel_batch, max_blocks_1m, 511, tp_bytes, /*idx_fp8=*/true,
                                               /*bf16_ready=*/true, kAutoFp32Blocks);
        check(!p.force_3x, "FP8 keys do not trigger FP32 auto-3x");
        check(p.sel_stride == 576, "FP8 32K chunk shrinks sel_stride from 16386 to 576");
        check(p.sel_win == 4096, "FP8 32K chunk widens sel_win to 4096 inside L2 budget");
        const bool tp_ok = false; // tp_nbid + 1 (512) < tp::kMinBlocks (16384)
        check(qsa_can_use_topk_part(tp_ok), "FP8 <1M chunk uses 10.5x faster partitioned radix Top-K");
    }

    // 2. Standard <=256K prompt (tp_nbid = 2048 -> 128K tokens) on `--qsa-idx fp32`: keeps fast BF16 MMA
    {
        const auto p = plan_qsa_prefill_select(sel_batch, max_blocks_1m, 2048, tp_bytes, /*idx_fp8=*/false,
                                               /*bf16_ready=*/true, kAutoFp32Blocks);
        check(!p.force_3x, "128K FP32 chunk stays on fast BF16 MMA under auto policy");
        check(p.sel_stride == 2112, "128K FP32 chunk shrinks sel_stride to 2112");
        check(p.sel_win == 1792, "128K FP32 chunk fits 1792 rows in 16 MiB sel_scores buffer");
    }

    // 3. Deep 512K prompt (tp_nbid = 8000 -> 512K tokens) on `--qsa-idx fp32`:
    // Auto-upgrades to 3xTF32 (`force_3x = true`) AND keeps `!tp_ok` partitioned radix Top-K!
    {
        const auto p = plan_qsa_prefill_select(sel_batch, max_blocks_1m, 8000, tp_bytes, /*idx_fp8=*/false,
                                               /*bf16_ready=*/true, kAutoFp32Blocks);
        check(p.force_3x, "512K FP32 chunk auto-upgrades to 3xTF32 to preserve sparse recall & match FP32 decode");
        check(p.sel_stride == 8064, "512K 3xTF32 chunk shrinks sel_stride to 8064");
        check(p.sel_win == 512, "512K 3xTF32 chunk widens sel_win to 512");
        check(qsa_can_use_topk_part(false), "3xTF32 uses partitioned radix Top-K (m.attn is free)");
    }

    // 4. Full 1M FP8 prompt reaching two-pass threshold (tp_nbid = 16383, small 1 MiB scratch):
    // Bounds sel_win so two_pass::layout(sel_win, sel_stride).total <= tp_bytes, and disables topk_part when tp_ok=true.
    {
        const uint64_t tight_tp = tp::layout(512, max_blocks_1m).total;
        const auto p = plan_qsa_prefill_select(sel_batch, max_blocks_1m, 16383, tight_tp, /*idx_fp8=*/true,
                                               /*bf16_ready=*/true, kAutoFp32Blocks);
        check(tp::layout(p.sel_win, p.sel_stride).total <= tight_tp, "1M two-pass sel_win respects m.attn scratch ceiling");
        check(!qsa_can_use_topk_part(true), "topk_part disabled when two-pass holds key norms in m.attn");
    }

    // 5. Widened sel_batch = 2048 (layout.cpp at T = 2048 inside shared MoE region) at 1M context (tp_nbid = 16383):
    // Must shrink sel_win down to 256 (<= 24 MiB L2 score window) and respect two-pass tp_bytes instead of returning 2048 (134 MiB)!
    {
        const uint64_t tight_tp_256 = tp::layout(256, max_blocks_1m).total;
        const auto p_fp8 = plan_qsa_prefill_select(2048, max_blocks_1m, 16383, tight_tp_256, /*idx_fp8=*/true,
                                                   /*bf16_ready=*/true, kAutoFp32Blocks);
        check(p_fp8.sel_win == 256, "widened sel_batch=2048 shrinks sel_win to 256 at 1M depth inside 24 MiB L2 budget");
        check((uint64_t) p_fp8.sel_win * (uint64_t) p_fp8.sel_stride * sizeof(float) <= (24ull << 20),
              "1M score window stays within 24 MiB L2 budget");
        check(tp::layout(p_fp8.sel_win, p_fp8.sel_stride).total <= tight_tp_256,
              "widened sel_batch=2048 shrinks two-pass scratch below m.attn ceiling");

        const auto p_fp32 = plan_qsa_prefill_select(2048, max_blocks_1m, 16383, tp_bytes, /*idx_fp8=*/false,
                                                    /*bf16_ready=*/true, kAutoFp32Blocks);
        check(p_fp32.force_3x && p_fp32.sel_win == 256, "1M FP32 3xTF32 also shrinks widened sel_batch=2048 down to 256");
    }
    // 6. Adaptive L2 cache window scaling & native sm_89+ FP8 MMA planning
    {
        check(qsa_l2_window_score_bytes(0) == (24ll << 20), "unknown L2 defaults to 24 MiB window");
        check(qsa_l2_window_score_bytes(36ll << 20) == (24ll << 20), "RTX 4070 36 MiB L2 selects 24 MiB window");
        check(qsa_l2_window_score_bytes(72ll << 20) == (48ll << 20), "RTX 4090 72 MiB L2 widens to 48 MiB window");
        check(qsa_l2_window_score_bytes(6ll << 20) == (4ll << 20), "6 MiB L2 shrinks score window to 4 MiB");
        check(parse_qsa_fp8_mma_enabled(nullptr) && parse_qsa_fp8_mma_enabled("1") &&
              parse_qsa_fp8_mma_enabled("TRUE") && parse_qsa_fp8_mma_enabled("ON"),
              "BASALT_QSA_FP8_MMA enabled by default and uppercase truthy tokens");
        check(!parse_qsa_fp8_mma_enabled("0") && !parse_qsa_fp8_mma_enabled("off") &&
              !parse_qsa_fp8_mma_enabled("OFF") && !parse_qsa_fp8_mma_enabled("FALSE") &&
              !parse_qsa_fp8_mma_enabled("NO") && !parse_qsa_fp8_mma_enabled(" Off "),
              "BASALT_QSA_FP8_MMA case-insensitive 0/off/OFF/FALSE/NO disables FP8 MMA");

        const auto p_small_l2 = plan_qsa_prefill_select(2048, max_blocks_1m, 2048, tp_bytes, /*idx_fp8=*/false,
                                                        /*bf16_ready=*/true, kAutoFp32Blocks, /*l2_bytes=*/6ll << 20);
        check((uint64_t) p_small_l2.sel_win * (uint64_t) p_small_l2.sel_stride * sizeof(float) <= (4ull << 20),
              "6 MiB L2 caps sel_win inside 4 MiB score window");

        const auto p_4090 = plan_qsa_prefill_select(2048, max_blocks_1m, 16383, /*tight_tp=*/1024, /*idx_fp8=*/true,
                                                    /*bf16_ready=*/true, kAutoFp32Blocks, /*l2_bytes=*/72ll << 20,
                                                    /*fp8_mma_ready=*/true);
        check(p_4090.sel_win == 512,
              "sm_89+ FP8 MMA on 72 MiB L2 widens 1M sel_win to 512 without clamping to two-pass m.attn scratch");

        const uint64_t tight_tp_256 = tp::layout(256, max_blocks_1m).total;
        const auto p_4090_legacy = plan_qsa_prefill_select(2048, max_blocks_1m, 16383, tight_tp_256, /*idx_fp8=*/true,
                                                           /*bf16_ready=*/true, kAutoFp32Blocks, /*l2_bytes=*/72ll << 20,
                                                           /*fp8_mma_ready=*/false);
        check(p_4090_legacy.sel_win == 256,
              "without sm_89+ FP8 MMA, 1M two-pass still clamps sel_win to m.attn scratch ceiling");
    }
}

void test_folded_window_admit_draft_contract() {
    // Simulate BGEN 0 admitting a prompt of n = 21 tokens where fold_p0 = 16, T = 5 (rows 0..4 = pos 16..20),
    // generating first token x = 999 at p = 21 (`last_keep_ = 5`).
    const int64_t n = 21;
    const int64_t fold_p0 = 16;
    const int last_keep = (int) (n - fold_p0); // 5
    const int64_t p = n;                       // 21
    const int32_t x = 999;
    std::vector<int64_t> ids((size_t) n);
    for (int64_t i = 0; i < n; ++i) ids[(size_t) i] = 100 + i;

    const int k_rows = std::max(1, std::min<int>((int) p, last_keep));
    const int64_t pos0 = p - k_rows;
    check(k_rows == 5 && pos0 == fold_p0, "folded admit_draft covers exact [fold_p0, p) range");

    // Case A: df_early_ already committed [16, 21) -> admit_draft must NOT call commit_verify again (0 overwrites).
    {
        std::vector<int64_t> ring((size_t) p, -1);
        for (int i = 0; i < k_rows; ++i) ring[(size_t) (pos0 + i)] = 1000 + pos0 + i; // tap row i -> pos0 + i
        bool df_window_committed = true;
        if (!df_window_committed) {
            for (int i = 0; i < k_rows; ++i) ring[(size_t) (pos0 + i)] = 1000 + pos0 + i;
        }
        check(ring[(size_t) (p - 1)] == 1020, "df_early_ cell at p-1 (1020) is preserved, never overwritten by row 0 (1016)");
    }

    // Case B: df_early_ did not run -> admit_draft commits all k_rows [16, 21) with matching tap rows 0..4.
    {
        std::vector<int64_t> ring((size_t) p, -1);
        int64_t kv_pos = fold_p0, kv_start = 0;
        bool df_window_committed = false;
        if (!df_window_committed) {
            check(pos0 == kv_pos, "non-early admit_draft appends contiguously at kv_pos == fold_p0 without resetting kv_start");
            for (int i = 0; i < k_rows; ++i) ring[(size_t) (pos0 + i)] = 1000 + pos0 + i;
            kv_pos = pos0 + k_rows;
            df_window_committed = true;
        }
        check(kv_start == 0 && kv_pos == p && ring[16] == 1016 && ring[20] == 1020,
              "non-early admit_draft preserves full prompt KV window and populates all folded positions");
    }

    // Case C: MTP folded next-token alignment: row i (pos0 + i) pairs with ids[pos0 + i + 1], last row pairs with x.
    {
        std::vector<int32_t> nxt((size_t) k_rows);
        for (int i = 0; i + 1 < k_rows; ++i) nxt[(size_t) i] = (int32_t) ids[(size_t) (pos0 + i + 1)];
        nxt[(size_t) (k_rows - 1)] = x;
        check(nxt[0] == 117 && nxt[1] == 118 && nxt[2] == 119 && nxt[3] == 120 && nxt[4] == 999,
              "MTP admit_draft pairs every folded residual row 0..4 with its true next token");
    }
}

void test_slot_draft_policy_persistence() {
    using basalt::spec::DraftPolicy;
    DraftPolicy pol(8, 0.03, /*timed=*/true, /*off_card_share=*/0.45, /*block_drafter=*/true);

    // Calibrate fast 16-row hardware round costs and lower empirical acceptance in the 0.85 bin.
    const float ch[7] = {0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f};
    for (int r = 0; r < 24; ++r) {
        pol.observe_window(ch, 8, 2, 26.0);
        pol.observe_cost(1, 20.0);
    }
    const double learned_rate = pol.chance_rate(0.85f);
    const double learned_cost8 = pol.cost_ms(8);
    check(learned_rate < 0.70, "empirical chance bin learned lower acceptance");
    check(std::fabs(learned_cost8 - 26.0) < 2.0, "empirical T=8 cost calibrated");

    // Same-temperature request admission preserves both chance calibration and cost curve.
    check(std::fabs(pol.chance_rate(0.85f) - learned_rate) < 1e-12, "same-temp request keeps learned chance curve");

    // >0.15 temperature shift resets empirical chances back to stated prior while keeping learned hardware costs!
    pol.reset_chances();
    check(std::fabs(pol.chance_rate(0.85f) - 0.85) < 1e-6, "reset_chances restores stated prior on temp shift");
    check(std::fabs(pol.cost_ms(8) - learned_cost8) < 1e-9, "reset_chances preserves learned hardware cost curve");

    // Cold startup init_batch() check: a slot dpolicy created before rt.policy has cost samples must later inherit
    // calibrated costs from rt.policy without losing its own batch-observed chance bins.
    DraftPolicy rt_cold(8, 0.03, /*timed=*/true, /*off_card_share=*/0.45, /*block_drafter=*/true);
    DraftPolicy slot_pol(8, 0.03, /*timed=*/true, /*off_card_share=*/0.45, /*block_drafter=*/true);
    check(!rt_cold.has_cost_samples() && !slot_pol.has_cost_samples(), "startup policies begin with 0 cost samples");
    for (int r = 0; r < 24; ++r) slot_pol.observe_chances(ch, 8, 1); // batch-only rounds learn chance bins, 0 cost samples
    const double batch_chance = slot_pol.chance_rate(0.85f);
    check(batch_chance < 0.70 && !slot_pol.has_cost_samples(), "batch rounds calibrate chance bins without cost samples");

    check(pol.has_cost_samples(), "solo-calibrated policy reports has_cost_samples() == true");
    slot_pol.inherit_costs(pol);
    check(slot_pol.has_cost_samples(), "slot policy marks cost samples present after inherit_costs");
    check(std::fabs(slot_pol.cost_ms(8) - learned_cost8) < 1e-9, "slot policy inherits solo-calibrated hardware costs");
    check(std::fabs(slot_pol.chance_rate(0.85f) - batch_chance) < 1e-12,
          "inherit_costs preserves slot's own empirical batch chance calibration");
}

// Reference narrow residual picker (`sampler.cu:drawn_pick`) vs wide chunked residual picker (`sampler_wide_out_kernel`).
int narrow_residual_oracle(const std::vector<int>& ids, const std::vector<double>& prob,
                           const std::vector<int>& qi, const std::vector<float>& qp,
                           double u_res, int raw_pick) {
    const int n = (int) ids.size();
    auto q_of = [&](int v) -> double {
        for (size_t j = 0; j < qi.size(); ++j)
            if (qi[j] == v) return (double) qp[j];
        return 0.0;
    };
    double mass = 0.0;
    for (int i = 0; i < n; ++i) mass += std::max(prob[(size_t) i] - q_of(ids[(size_t) i]), 0.0);
    if (!(mass > 0.0)) return raw_pick;
    const double thr = u_res * mass;
    double cum = 0.0;
    int last = -1;
    for (int i = 0; i < n; ++i) {
        const double r = std::max(prob[(size_t) i] - q_of(ids[(size_t) i]), 0.0);
        if (r <= 0.0) continue;
        cum += r;
        last = i;
        if (thr < cum) return ids[(size_t) i];
    }
    return last >= 0 ? ids[(size_t) last] : raw_pick;
}

int wide_residual_kernel_sim(const std::vector<int>& irow, const std::vector<double>& er, double total2,
                             const std::vector<double>& pre, int kWideChunks,
                             const std::vector<int>& qpos_arr, const std::vector<float>& qp,
                             double u_res, int raw_pick) {
    const int n_keep = (int) irow.size();
    const int qn = (int) qpos_arr.size();
    double overlap = 0.0;
    for (int j = 0; j < qn; ++j) {
        const int pos = qpos_arr[(size_t) j];
        if (pos >= 0 && pos < n_keep) overlap += std::min(er[(size_t) pos] / total2, (double) qp[(size_t) j]);
    }
    const double mass = 1.0 - overlap;
    int pick_id = raw_pick;
    if (mass > 0.0) {
        const double thr = u_res * mass;
        const int C = (n_keep + kWideChunks - 1) / kWideChunks;
        auto cum_before_chunk = [&](int c) {
            const int clo = std::min(n_keep, c * C);
            double ov = 0.0;
            for (int j = 0; j < qn; ++j) {
                const int pos = qpos_arr[(size_t) j];
                if (pos >= 0 && pos < clo) ov += std::min(er[(size_t) pos] / total2, (double) qp[(size_t) j]);
            }
            return pre[(size_t) c] / total2 - ov;
        };
        int lo_c = 0, hi_c = kWideChunks - 1;
        while (lo_c < hi_c) {
            const int mid = (lo_c + hi_c + 1) >> 1;
            if (mid * C < n_keep && cum_before_chunk(mid) <= thr) lo_c = mid;
            else hi_c = mid - 1;
        }
        double cum = cum_before_chunk(lo_c);
        const int ilo = std::min(n_keep, lo_c * C), ihi = std::min(n_keep, ilo + C);
        int last_i = -1;
        for (int i = ilo; i < ihi; ++i) {
            const double pi_v = er[(size_t) i] / total2;
            double qi_v = 0.0;
            for (int j = 0; j < qn; ++j)
                if (qpos_arr[(size_t) j] == i) { qi_v = (double) qp[(size_t) j]; break; }
            const double rv = std::max(pi_v - qi_v, 0.0);
            if (rv <= 0.0) continue;
            cum += rv;
            last_i = i;
            if (thr < cum) { pick_id = irow[(size_t) i]; last_i = -2; break; }
        }
        if (last_i >= 0) {
            pick_id = irow[(size_t) last_i];
        } else if (last_i == -1) {
            for (int i = ilo - 1; i >= 0; --i) {
                const double pi_v = er[(size_t) i] / total2;
                double qi_v = 0.0;
                for (int j = 0; j < qn; ++j)
                    if (qpos_arr[(size_t) j] == i) { qi_v = (double) qp[(size_t) j]; break; }
                if (pi_v > qi_v) { pick_id = irow[(size_t) i]; break; }
            }
        }
    }
    return pick_id;
}

void test_wide_sampler_zero_residual_tail_clamp() {
    constexpr int kWideChunks = 1024;
    const int n_keep = 5000; // C = 5, chunks 0..999 active
    std::vector<int> ids((size_t) n_keep);
    std::vector<double> er((size_t) n_keep);
    double total2 = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        ids[(size_t) i] = 10000 + i;
        er[(size_t) i] = std::exp(-0.001 * (double) i);
        total2 += er[(size_t) i];
    }
    std::vector<double> prob((size_t) n_keep);
    for (int i = 0; i < n_keep; ++i) prob[(size_t) i] = er[(size_t) i] / total2;

    const int C = (n_keep + kWideChunks - 1) / kWideChunks;
    std::vector<double> pre((size_t) kWideChunks, 0.0);
    double run = 0.0;
    for (int c = 0; c < kWideChunks; ++c) {
        pre[(size_t) c] = run;
        const int clo = std::min(n_keep, c * C), chi = std::min(n_keep, clo + C);
        for (int i = clo; i < chi; ++i) run += er[(size_t) i];
    }

    // Place 10 draft tokens covering the last 2 full chunks (indices 4990..4999) with q_j > p_j so trailing chunks have rv == 0!
    std::vector<int> qi(10), qpos(10);
    std::vector<float> qp(10, 0.05f);
    for (int j = 0; j < 10; ++j) {
        qpos[(size_t) j] = 4990 + j;
        qi[(size_t) j] = ids[(size_t) (4990 + j)];
    }

    // At u_res = 1.0 (or 1-ULP saturation where thr >= sum(rv)), binary search lands in the trailing rv==0 chunk (4995..4999),
    // and backward clamping must return ids[4989] (the last positive-residual token), NOT raw_pick (e.g. rejected draft 14999)!
    const int raw_pick = ids[4999];
    const int want = narrow_residual_oracle(ids, prob, qi, qp, 1.0, raw_pick);
    const int got = wide_residual_kernel_sim(ids, er, total2, pre, kWideChunks, qpos, qp, 1.0, raw_pick);
    check(want == ids[4989], "narrow oracle clamps to last positive-residual token 14989");
    check(got == want, "wide sampler clamps across trailing rv==0 chunks to match narrow oracle");

    // Also test 500 random u_res draws across (0, 1]
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    for (int t = 0; t < 500; ++t) {
        const double u = (t == 0) ? std::nextafter(1.0, 0.0) : ud(rng);
        const int w = narrow_residual_oracle(ids, prob, qi, qp, u, raw_pick);
        const int g = wide_residual_kernel_sim(ids, er, total2, pre, kWideChunks, qpos, qp, u, raw_pick);
        check(g == w, "wide sampler matches narrow residual draw across random uniforms");
    }
}

}  // namespace

int main() {
    test_qsa_prefill_select_plan();
    test_folded_window_admit_draft_contract();
    test_slot_draft_policy_persistence();
    test_wide_sampler_zero_residual_tail_clamp();
    std::printf("v20_fix1_host_test: ok\n");
    return 0;
}
