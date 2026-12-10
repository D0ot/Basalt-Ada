// tests/models/qwen4exp/dual_dflash2_plan_test.cpp - offline C++20 verification of iter/v19 dual-constant
// isolation (kVerifyMaxT = 8 solo vs kBatchVerifyMaxT = 16 dual-slot DFlash2), 2x8 batch_round fair-share planning,
// per-store Dflash2CtxRows dynamic draft-vocabulary isolation, and independent per-slot DraftPolicy calibration.
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "program/serve/batch_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_dual_constant_window_sizing() {
    using basalt::models::qwen4exp::Options;
    using basalt::models::qwen4exp::verify_window_max_t;
    check(basalt::kernels::kVerifyMaxT == 8, "kVerifyMaxT stays 8 for single-stream");
    check(basalt::kernels::kBatchVerifyMaxT == 16, "kBatchVerifyMaxT is 16 for dual-slot DFlash2");
    check(basalt::kernels::kQsaSegMaxRows == 16, "kQsaSegMaxRows covers 16-row segmented QSA windows");

    {
        Options o;
        o.spec = 8;
        o.batch = 0;
        o.dflash2 = true;
        check(verify_window_max_t(o, 8) == 8, "solo batch=0 DFlash2 stays at 8");
        o.batch = 1;
        check(verify_window_max_t(o, 8) == 8, "solo batch=1 DFlash2 stays at 8");
    }
    {
        Options o;
        o.spec = 8;
        o.batch = 2;
        o.dflash2 = true;
        check(verify_window_max_t(o, 8) == 16, "dual-slot batch=2 DFlash2 K=8 unlocks 16-row batch verifier");
    }
    {
        Options o;
        o.spec = 8;
        o.batch = 2;
        o.dflash2 = false;
        check(verify_window_max_t(o, 8) == 8, "dual-slot MTP stays at 8");
        o.dflash2 = true;
        check(verify_window_max_t(o, 10) == 8, "K=10 model stays at 8 (10*16 > 128 kDmCap)");
        o.batch = 4;
        check(verify_window_max_t(o, 8) == 8, "batch=4 stays at 8");
    }
}

void test_batch_round_dual_8x2_shares() {
    using basalt::program::serve::batch_fair_shares;
    using basalt::program::serve::batch_groups;

    auto slot_cap = [](int cap, int n_act) {
        return n_act >= 24 ? 2 : n_act >= 6 ? 3 : n_act >= 2 ? std::max(5, cap / n_act) : cap;
    };
    check(slot_cap(8, 2) == 5, "MTP cap=8 n_act=2 preserves legacy 5-row slot cap");
    check(slot_cap(16, 2) == 8, "DFlash2 cap=16 n_act=2 unlocks full 8-row slot cap per slot");

    const std::vector<int> want_full = {8, 8};
    const std::vector<int> shares_full = batch_fair_shares(want_full, 16);
    check(shares_full.size() == 2 && shares_full[0] == 8 && shares_full[1] == 8, "8+8 fair shares both get 8");
    const auto groups_full = batch_groups(shares_full, 16);
    check(groups_full.size() == 1 && groups_full[0].size() == 2, "8+8 packs into 1 unified 16-row verify window");

    const std::vector<int> want_asym = {8, 3};
    const std::vector<int> shares_asym = batch_fair_shares(want_asym, 16);
    check(shares_asym[0] == 8 && shares_asym[1] == 3, "8+3 asymmetric shares preserved without clipping");
    const auto groups_asym = batch_groups(shares_asym, 16);
    check(groups_asym.size() == 1 && groups_asym[0].size() == 2, "8+3 packs into 1 unified 11-row verify window");
}

void test_per_store_ctx_vocab_isolation() {
    using basalt::core::Dflash2CtxRows;
    const int32_t base_vocab[] = {0, 1, 2, 3};
    Dflash2CtxRows stores[3];   // slot 0, slot 1, main_store = 2
    for (auto& st : stores) st.reset(/*n_vocab=*/4096, base_vocab, 4);

    // Prefill request A into main_store (2), then copy_store -> slot 0
    const int32_t prompt_a[] = {100, 101, 102};
    stores[2].note_prompt(prompt_a, 3);
    stores[0] = stores[2];
    stores[0].released();
    check(stores[0].noted() == 3 && stores[0].scored(101) == 2, "slot 0 inherited request A context vocabulary");

    // Overlapped prefill request B into main_store (2), then copy_store -> slot 1
    stores[2].reset(4096, base_vocab, 4);
    const int32_t prompt_b[] = {500, 501};
    stores[2].note_prompt(prompt_b, 2);
    stores[1] = stores[2];
    stores[1].released();
    check(stores[1].noted() == 2 && stores[1].scored(500) == 2, "slot 1 inherited request B context vocabulary");
    check(stores[0].noted() == 3 && stores[0].scored(500) == 0, "slot 0 isolated from main_store reset and slot 1");

    // Concurrent decode emits distinct tokens per slot
    stores[0].note(301);
    stores[0].note(302);
    stores[1].note(901);
    check(stores[0].scored(301) == 2 && stores[0].scored(901) == 0, "slot 0 holds only its own emitted tokens");
    check(stores[1].scored(901) == 2 && stores[1].scored(301) == 0, "slot 1 holds only its own emitted tokens");
}

void test_independent_slot_draft_policies() {
    basalt::spec::DraftPolicy pol0(/*max_t=*/8, 0.03, /*dflash2=*/true, /*off_card=*/0.80, /*online=*/true);
    basalt::spec::DraftPolicy pol1(/*max_t=*/8, 0.03, /*dflash2=*/true, /*off_card=*/0.80, /*online=*/true);
    const float hi_probs[7] = {0.96f, 0.94f, 0.92f, 0.90f, 0.88f, 0.86f, 0.84f};
    const float lo_probs[7] = {0.55f, 0.32f, 0.20f, 0.14f, 0.10f, 0.08f, 0.06f};
    for (int step = 0; step < 24; ++step) {
        pol0.observe_window(hi_probs, 8, /*accepted=*/7, /*window_ms=*/28.0);
        pol1.observe_window(lo_probs, 4, /*accepted=*/0, /*window_ms=*/28.0);
    }
    const int w0 = pol0.window(hi_probs, 7);
    const int w1 = pol1.window(lo_probs, 7);
    check(w0 >= 7, "high-acceptance slot 0 retains wide DFlash2 window (>= 7)");
    check(w1 < w0, "low-acceptance slot 1 contracts independently without throttling slot 0");

    // Multi-slot shared-window path: observe_chances calibrates acceptance without corrupting cost monotonicity.
    basalt::spec::DraftPolicy bpol0(/*max_t=*/8, 0.03, /*timed=*/true, /*off_card=*/0.40, /*block_drafter=*/true);
    basalt::spec::DraftPolicy bpol1(/*max_t=*/8, 0.03, /*timed=*/true, /*off_card=*/0.40, /*block_drafter=*/true);
    for (int step = 0; step < 24; ++step) {
        bpol0.observe_chances(hi_probs, 8, /*accepted=*/7);
        bpol1.observe_chances(lo_probs, 4, /*accepted=*/0);
    }
    check(bpol1.cost_ms(8) > bpol1.cost_ms(4), "observe_chances preserves positive marginal row cost");
    check(bpol0.window(hi_probs, 7) >= 7, "multi-slot high-acceptance slot keeps wide DFlash2 window");
    check(bpol1.window(lo_probs, 7) <= 3, "multi-slot low-acceptance slot contracts cleanly without over-drafting");
}

}  // namespace

int main() {
    test_dual_constant_window_sizing();
    test_batch_round_dual_8x2_shares();
    test_per_store_ctx_vocab_isolation();
    test_independent_slot_draft_policies();
    std::printf("dual_dflash2_plan_test: ok\n");
    return 0;
}
