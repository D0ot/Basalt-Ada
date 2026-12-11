// tests/models/qwen4exp/serve/draft_round_state_test.cpp - host tests for explicit KvFormat resolution,
// Dflash2WindowState transitions, and SlotDraftRound segment/draft invariants.
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "models/qwen4exp/serve/draft_round_state.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("state %-60s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

}  // namespace

int main() {
    using namespace basalt::kernels;
    using namespace basalt::models::qwen4exp::serve;

    // 1. Explicit KvFormat vs legacy pointer fallback on QsaAttnPools and QsaSegSlot.
    alignas(16) uint16_t dummy_u16[8] = {};
    alignas(16) int8_t dummy_i8[16] = {};
    alignas(16) uint8_t dummy_u8[16] = {};

    QsaAttnPools p_exp;
    p_exp.format = kKvNvfp4;
    p_exp.k_q4 = dummy_u8;
    p_exp.v_q4 = dummy_u8;
    p_exp.k_q = dummy_i8;   // stale pointer from union/scratch reuse must NOT hijack explicit format
    check(p_exp.resolved_format() == kKvNvfp4, "explicit KvFormat wins over non-null sibling pointers");

    QsaAttnPools p_hyb;
    p_hyb.k_q = dummy_i8;
    p_hyb.k_scale = dummy_u16;
    p_hyb.v_q4 = dummy_u8;
    check(p_hyb.resolved_format() == kKvHybrid, "kKvAuto infers kKvHybrid for K8V4 pointer layout");

    QsaAttnPools p_q4;
    p_q4.k_q4 = dummy_u8;
    p_q4.v_q4 = dummy_u8;
    check(p_q4.resolved_format() == kKvQ4, "kKvAuto infers kKvQ4 when nvfp4 == false");
    p_q4.nvfp4 = true;
    check(p_q4.resolved_format() == kKvNvfp4, "kKvAuto infers kKvNvfp4 when nvfp4 == true");

    QsaSegSlot seg;
    seg.format = kKvInt8;
    seg.k_q = dummy_i8;
    seg.v_q = dummy_i8;
    seg.k_scale = dummy_u16;
    seg.v_scale = dummy_u16;
    check(seg.kv_fmt() == kKvInt8 && seg.pools().format == kKvInt8, "QsaSegSlot propagates explicit KvFormat to pools()");

    KvHostPools empty_host{};
    check(!empty_host.present() && empty_host.format == kKvAuto,
          "unallocated resident KvHostPools keeps all-null + kKvAuto invariant");
    KvHostPools streamed_host{};
    streamed_host.k_q4 = dummy_u8;
    streamed_host.v_q4 = dummy_u8;
    streamed_host.nvfp4 = true;
    streamed_host.format = kKvNvfp4;
    check(streamed_host.present() && streamed_host.format == kKvNvfp4,
          "allocated streamed KvHostPools carries explicit KvFormat");

    // 2. Dflash2WindowState lifecycle & dynamic listed-head cap.
    Dflash2WindowState df;
    df.reset_request(true, 7);
    check(df.active_drafts(7) == 7 && !df.window_committed && df.last_keep == 1, "Dflash2WindowState reset_request");

    df.begin_window();
    df.note_early_launch(true, "");
    check(df.early_in_flight && df.early_err.empty(), "early taps commit recorded");
    check(df.note_phase2_keep(4) && df.window_committed && df.last_keep == 4, "phase2 marks early-committed window");
    df.finish_draft_commit(true);
    check(!df.early_in_flight && df.window_committed, "finish_draft_commit clears early_in_flight");

    const float low_probs[7] = {0.5f, 0.4f, 0.20f, 0.1f, 0.05f, 0.02f, 0.01f};
    df.snapshot_prev_probs(true, low_probs);
    check(df.choose_draft_width(true, 7, /*windows=*/3, /*e0=*/0, /*from_sfx=*/false,
                                /*full_ema=*/0.08, /*T=*/2, /*a=*/1) == 4,
          "low-acceptance regime caps listed draft head from 7 to 4");
    check(df.choose_draft_width(false, 7, 3, 0, false, 0.08, 2, 1) == 7,
          "dyn_head_on=false keeps full 7-column head");

    df.begin_window();
    df.note_early_launch(false, "");
    check(!df.early_in_flight && !df.early_err.empty(), "failed early commit populates default error");

    // 3. SlotDraftRound segment & want_capped ownership transitions.
    SlotDraftRound sr;
    const int32_t ids_in[4] = {101, 102, 103, 104};
    const float probs_in[4] = {0.9f, 0.8f, 0.7f, 0.6f};
    sr.store_drafts(ids_in, probs_in, 4, /*capped=*/true);
    sr.begin_segment(/*row0=*/8, /*n_tokens=*/5, /*pos=*/100, /*drawn_drafts=*/true);
    check(!sr.own, "capped draft round suppresses DraftPolicy length-observation ownership");
    check(!sr.record_kept(0) && !sr.record_kept(6) && sr.record_kept(3), "record_kept bounds check");
    check(sr.next_pos() == 103 && sr.anchor_row() == 10 && sr.last_row() == 12, "segment row and position arithmetic");

    sr.store_drafts(ids_in, probs_in, 4, /*capped=*/false);
    sr.begin_segment(0, 5, 103, true);
    check(sr.own, "uncapped draft round enables DraftPolicy observation");
    int taken = 0;
    int32_t out_ids[2] = {};
    float out_p[2] = {};
    sr.take_drafts(2, taken, out_ids, out_p);
    check(taken == 2 && out_ids[0] == 101 && out_ids[1] == 102, "take_drafts respects max_n");

    return failures;
}
