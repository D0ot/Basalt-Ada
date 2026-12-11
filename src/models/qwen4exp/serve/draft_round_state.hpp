// src/models/qwen4exp/serve/draft_round_state.hpp - explicit state machines for single-request DFlash2 verify/commit
// rounds (Dflash2WindowState) and per-slot segmented batch drafting rounds (SlotDraftRound).
//
// Header-only and CUDA-free so host unit tests exercise every state transition directly.
#pragma once

#include "basalt/spec/draft_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp::serve {

/// Request-scoped DFlash2 window/commit lifecycle for `QfnRequest`, replacing scattered ad-hoc booleans.
struct Dflash2WindowState {
    bool early_in_flight = false;      ///< early taps hook enqueued `commit_verify_early` during verify window
    bool window_committed = false;     ///< current window's verify rows are already committed to `main_store_`
    std::string early_err;             ///< deferred error reported from the asynchronous taps hook
    int last_keep = 1;                 ///< rows kept by phase-2 commit (`1..T`)
    int drafts_avail = 0;              ///< valid neural draft tokens produced for the upcoming window
    int prev_avail = 0;                ///< neural draft count of the window just verified
    float prev_prob[16] = {};          ///< draft confidences of the window just verified

    void reset_request(bool dflash2_on, int max_drafts) noexcept {
        early_in_flight = false;
        window_committed = false;
        early_err.clear();
        last_keep = 1;
        drafts_avail = dflash2_on ? std::max(0, max_drafts) : 0;
        prev_avail = 0;
        std::fill(std::begin(prev_prob), std::end(prev_prob), 0.0f);
    }

    void begin_window() noexcept {
        early_in_flight = false;
        window_committed = false;
        early_err.clear();
    }

    int active_drafts(int max_drafts) const noexcept {
        if (max_drafts <= 0) return 0;
        return drafts_avail > 0 ? std::min(max_drafts, drafts_avail) : max_drafts;
    }

    void note_early_launch(bool ok, const std::string& err) {
        early_in_flight = ok;
        early_err = err;
        if (!ok && early_err.empty()) early_err = "dflash2: early commit failed";
    }

    bool abort_early() noexcept {
        const bool was_active = early_in_flight;
        early_in_flight = false;
        return was_active;
    }

    /// Returns true when an early taps commit was active and now finishes phase-2 commit (`window_committed = true`).
    bool note_phase2_keep(int keep) noexcept {
        last_keep = keep;
        if (early_in_flight) {
            window_committed = true;
            return true;
        }
        return false;
    }

    void finish_draft_commit(bool committed) noexcept {
        if (committed) window_committed = true;
        early_in_flight = false;
    }

    void snapshot_prev_probs(bool active, const float* dprob) noexcept {
        prev_avail = active ? std::clamp(drafts_avail, 0, 16) : 0;
        for (int i = 0; i < prev_avail; ++i) prev_prob[i] = dprob[i];
    }

    /// Adaptive 4-vs-7 listed draft-head column cap (`BASALT_DF2_DYN_HEAD`) in low-acceptance thinking regimes.
    int choose_draft_width(bool dyn_head_on, int max_df, int64_t windows, int e0, bool from_sfx,
                           double full_ema, int T, int a) const noexcept {
        if (dyn_head_on && max_df >= 7 && windows > 1 && e0 == 0 && !from_sfx &&
            full_ema < 0.15 && T <= 3 && a <= 1 && prev_avail >= 3 && prev_prob[2] < 0.35f) {
            return 4;
        }
        return max_df;
    }
};

/// Per-slot verify segment & draft buffer lifecycle for `QfnSlotSession`.
struct SlotDraftRound {
    int r0 = 0;         ///< first row index of this slot's segment in the batch verify window
    int rows = 0;       ///< number of rows verified for this slot in the last window
    int kept = 0;       ///< number of verified rows accepted (`1..rows`)
    int64_t pos0 = 0;   ///< starting KV cell position of the verified segment
    bool own = false;   ///< true when the verified drafts came uncapped from this slot's own drafter
    bool want_capped = false;  ///< true when the caller capped `want` below the drafter's full width
    int32_t dr[basalt::spec::DraftPolicy::kMaxT] = {};
    float dp[basalt::spec::DraftPolicy::kMaxT] = {};
    int n_dr = 0;

    void reset_drafts() noexcept {
        want_capped = false;
        n_dr = 0;
    }

    void begin_segment(int row0, int n_tokens, int64_t pos, bool drawn_drafts) noexcept {
        r0 = row0;
        rows = n_tokens;
        pos0 = pos;
        own = drawn_drafts && !want_capped;
    }

    bool record_kept(int k) noexcept {
        if (k < 1 || k > rows) return false;
        kept = k;
        return true;
    }

    int64_t next_pos() const noexcept { return pos0 + kept; }
    int last_row() const noexcept { return r0 + rows - 1; }
    int anchor_row() const noexcept { return r0 + kept - 1; }

    void store_drafts(const int32_t* src_ids, const float* src_probs, int nd, bool capped) noexcept {
        const int clamped = std::clamp(nd, 0, basalt::spec::DraftPolicy::kMaxT);
        std::copy(src_ids, src_ids + clamped, dr);
        std::copy(src_probs, src_probs + clamped, dp);
        n_dr = clamped;
        want_capped = capped;
    }

    void take_drafts(int max_n, int& out_n, int32_t* dst_ids, float* dst_probs) const noexcept {
        out_n = std::max(0, std::min(n_dr, max_n));
        std::copy(dr, dr + out_n, dst_ids);
        std::copy(dp, dp + out_n, dst_probs);
    }
};

}  // namespace basalt::models::qwen4exp::serve
