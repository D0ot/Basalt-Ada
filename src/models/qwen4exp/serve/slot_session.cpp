// src/models/qwen4exp/serve/slot_session.cpp - a batch slot as a session of the shared batch driver: its windows on the
// verifier, its kept rows committed at once, its drafts from the drafter's store of the slot.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_state.hpp"
#include "basalt/platform/env.hpp"

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

namespace {
// stable insertion sort for the few slots a window holds
template <class Less>
void sort_small(int* v, int n, Less less) {
    for (int i = 1; i < n; ++i) {
        const int x = v[i];
        int j = i;
        for (; j > 0 && less(x, v[j - 1]); --j) v[j] = v[j - 1];
        v[j] = x;
    }
}

// BASALT_DUAL_MTP_TH controls multi-slot adaptive MTP cumulative cutoff when count >= 2 active slots draft serially:
//   unset / "auto" -> adaptive (-1.0f), "0" / "off" -> disabled (0.0f), "<float>" in (0, 0.99] -> explicit floor.
float dual_mtp_th_cfg() noexcept {
    static const float cfg = []() -> float {
        const auto raw = basalt::platform::env::get_raw("BASALT_DUAL_MTP_TH");
        if (!raw || *raw == "auto" || *raw == "AUTO") return -1.0f;
        if (const auto b = basalt::platform::env::parse_bool_opt(*raw); b && !*b) return 0.0f;
        const auto parsed = basalt::platform::env::parse_float_opt(*raw);
        if (!parsed || *parsed <= 0.0) return 0.0f;
        return (float) std::min(*parsed, 0.99);
    }();
    return cfg;
}

float slot_effective_cum_th(float base_th, double slot_acc, int active_count) noexcept {
    if (active_count < 2) return base_th;
    const float cfg = dual_mtp_th_cfg();
    if (cfg == 0.0f) return base_th;
    if (cfg > 0.0f) return std::max(base_th, cfg);
    const float floor_th = active_count >= 3 ? 0.58f : (slot_acc >= 0.80 ? 0.45f : 0.50f);
    const float scale = slot_acc >= 0.80 ? 1.25f : 1.45f;
    return std::min(0.85f, std::max(base_th * scale, floor_th));
}
}  // namespace

void QfnSlotSession::reset() {
    cum_ = basalt::core::DraftCumAdapt{};
    if (rt_.dflash2_on) {
        const double total_e = std::max(1.0, (double) rt_.g.n_layers * (double) rt_.g.n_expert);
        const double off_card = std::clamp(1.0 - (double) rt_.xcache.slots() / total_e, 0.0, 1.0);
        float req_temp = 0.0f;
        if ((size_t) b_ < rt_.slot_sampling.size()) {
            const auto& sp = rt_.slot_sampling[(size_t) b_];
            req_temp = sp.greedy ? 0.0f : std::max(0.0f, sp.temperature);
        }
        const bool can_inherit_rt_costs = rt_.policy.has_value() && rt_.policy->has_cost_samples() &&
                                          rt_.policy_off_card >= 0.0 &&
                                          std::fabs(off_card - rt_.policy_off_card) <= 0.15;
        if (!dpolicy_.has_value() || policy_off_card_ < 0.0 || std::fabs(off_card - policy_off_card_) > 0.15) {
            dpolicy_.emplace(rt_.S, 0.03, true, off_card, true);
            if (can_inherit_rt_costs) dpolicy_->inherit_costs(*rt_.policy);
            policy_off_card_ = off_card;
            policy_temp_ = req_temp;
        } else {
            if (!dpolicy_->has_cost_samples() && can_inherit_rt_costs) {
                dpolicy_->inherit_costs(*rt_.policy);
            }
            if (policy_temp_ >= 0.0f && std::fabs(req_temp - policy_temp_) > 0.15f) {
                dpolicy_->reset_chances();
            }
            policy_temp_ = req_temp;
        }
    } else {
        dpolicy_.reset();
        policy_temp_ = -1.0f;
        policy_off_card_ = -1.0;
    }
    eff_th_ = -1.0f;
    acc_ = 0.6;
    since_draft_ = 0;
    want_capped_ = false;
    n_dr_ = 0;
}

int QfnSlotSession::batch_rows() const { return std::min(basalt::kernels::kBatchVerifyMaxT, rt_.ver.max_t()); }
int QfnSlotSession::max_window() const { return rt_.batch_spec ? rt_.S : 1; }
int64_t QfnSlotSession::batch_context() const { return rt_.slot_cap[(size_t) b_]; }
basalt::model::BatchShared& QfnSlotSession::batch_shared() { return rt_.slot_shared; }
cudaStream_t QfnSlotSession::batch_stream() const { return rt_.ver.stream(); }

// the last window's commit lands before this window's rows are staged
bool QfnSlotSession::batch_reserve(const basalt::model::DecodeRequest&, std::string& err) { return rt_.commit_settle(err); }

bool QfnSlotSession::batch_forward(const basalt::model::BatchView& v, std::string& err) {
    QfnSlotSession* ss[basalt::kernels::kBatchVerifyMaxT] = {};
    if (v.n > basalt::kernels::kBatchVerifyMaxT) { err = "a batch of more slots than the verifier's window"; return false; }
    for (int i = 0; i < v.n; ++i) ss[i] = static_cast<QfnSlotSession*>(v.ss[i]);   // the driver checked they are this model's
    return rt_.slot_windows(ss, v.reqs, v.n, err);
}

void QfnSlotSession::batch_take(const basalt::model::BatchView& v, int i) {
    const basalt::model::DecodeRequest& r = v.reqs[i];
    if (r.logits != nullptr) rt_.ver.copy_logits(r0_ + rows_ - 1, r.logits);
}

// the window's picks are on the host already (the verifier draws every row with the slot's sampling)
const int32_t* QfnSlotSession::batch_draw(const basalt::model::BatchView& v, int i, std::string&) {
    return rt_.win_out + r0_ + rows_ - v.head[i];
}

Result QfnSlotSession::decode_window(const basalt::model::DecodeRequest& r) {
    QfnSlotSession* self = this;
    std::string err;
    if (!rt_.slot_windows(&self, &r, 1, err)) return {Status::Error, err};
    if (r.row_tokens != nullptr) std::copy(rt_.win_out, rt_.win_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = rt_.win_out[r.n_tokens - 1];
    if (r.logits != nullptr && !rt_.ver.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// The prompt through the slot's own windows, each kept whole: exact and slow, for the batch check (a served prompt is read
// by the runtime's prompt path and copied into the slot).
Result QfnSlotSession::prefill_chunk(const basalt::model::PrefillRequest& r) {
    const int step_cap = std::min(batch_rows(), basalt::kernels::kVerifyMaxT);
    std::vector<int32_t> picks((size_t) step_cap);
    for (int at = 0; at < r.n_tokens;) {
        basalt::model::DecodeRequest d;
        d.tokens = r.tokens + at;
        d.n_tokens = std::min(step_cap, r.n_tokens - at);
        d.pos = r.pos + at;
        d.row_tokens = picks.data();
        basalt::model::ModelSession* self = this;
        if (Result e = decode_window(d); !e.ok()) return e;
        if (Result e = decode_kept(&self, &d.n_tokens, 1); !e.ok()) return e;
        at += d.n_tokens;
    }
    std::string err;
    return rt_.commit_settle(err) ? Result{} : Result{Status::Error, err};
}

// The rows each segment of the last window keeps: the drafter's length rule and draft share learn from them, then the
// commit, beside the drafts when they follow (draft_batch waits for it), else at once.
Result QfnSlotSession::decode_kept(basalt::model::ModelSession* const* sessions, const int* kept, int n) {
    QfnRuntime& rt = rt_;
    if (n != rt.win_segs) return {Status::Error, "qwen4exp: the kept rows do not match the last window's segments"};
    int nk[basalt::kernels::kBatchVerifyMaxT] = {};
    basalt::core::Dflash2CommitSeg df_segs[basalt::kernels::kBatchVerifyMaxT] = {};
    const double solo_round_ms = n == 1 && rt.last_win_ms > 0.0
        ? std::clamp(rt.last_win_ms + rt.last_commit_ms + rt.last_draft_ms, 0.5, 250.0)
        : 0.0;
    for (int i = 0; i < n; ++i) {
        QfnSlotSession& s = *static_cast<QfnSlotSession*>(sessions[i]);
        if (kept[i] < 1 || kept[i] > s.rows_) return {Status::Error, "qwen4exp: a kept row count out of range"};
        nk[i] = s.kept_ = kept[i];
        const int a = kept[i] - 1, Tw = s.rows_;
        if (rt.dflash2_on) {
            rt.dflash2.note_tokens(rt.win_out + s.r0_, kept[i], s.b_);
            df_segs[i] = {s.b_, s.r0_, kept[i], s.pos0_};
            if (s.dpolicy_.has_value()) {
                // Multi-slot windows share time across partners; calibrate only this slot's chance curve (DraftPolicy::observe_chances)
                // so partner rows and admission pauses never invert per-row cost slopes. Single-slot windows observe clean round ms.
                if (n == 1) {
                    if (Tw > 1 && s.own_) s.dpolicy_->observe_window(s.dp_, Tw, a, solo_round_ms);
                    else if (solo_round_ms > 0.0) s.dpolicy_->observe_cost(Tw, solo_round_ms);
                } else if (Tw > 1 && s.own_) {
                    s.dpolicy_->observe_chances(s.dp_, Tw, a);
                }
            }
        } else {
            if (Tw > 1 && s.own_) s.cum_.observe(s.dp_, Tw - 1, a);
        }
        if (Tw > 1) s.acc_ = 0.8 * s.acc_ + 0.2 * ((double) a / (double) (Tw - 1));
        rt.bt_slotwin += 1;
        rt.bt_tokens += kept[i];
        rt.bt_dr_off += Tw - 1;
        rt.bt_dr_acc += a;
        if (rt.logit_hash)
            for (int e = 0; e < kept[i]; ++e)
                basalt::log::raw("LH %d %lld %016llx\n", s.b_, (long long) (s.pos0_ + e), (unsigned long long) rt.row_hash(s.r0_ + e));
    }
    std::string err;
    const Clock::time_point c0 = Clock::now();
    if (rt.batch_spec) {
        if (rt.dflash2_on && !rt.dflash2.commit_verify_segs(df_segs, n, nullptr, err))
            return {Status::Error, err};
        if (!rt.ver.commit_slots_begin(nk, err)) return {Status::Error, err};
        rt.commit_open = true;
    } else {
        if (rt.dflash2_on && rt.dflash2.main_store() > 0 &&
            (!rt.dflash2.commit_verify_segs(df_segs, n, nullptr, err) ||
             !rt.dflash2.sync_commit(rt.ver.stream(), err)))
            return {Status::Error, err};
        if (!rt.ver.commit_slots(nk, err)) return {Status::Error, err};
    }
    rt.bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    return {};
}

Result QfnSlotSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    basalt::model::ModelSession* self = this;
    return draft_batch(&self, &anchor, &pos, &n, 1);
}

// The next windows' drafts of the slots that go on, one slot at a time on its own draft K/V, beside the last window's
// commit.  When not every slot can verify drafts (the window holds as many rows as slots), the slots likeliest to use
// them draft and the others only advance their draft K/V.
Result QfnSlotSession::draft_batch(basalt::model::ModelSession* const* peers, const int32_t*, const int64_t* pos, const int* want, int count) {
    constexpr int MR = basalt::kernels::kBatchVerifyMaxT;
    QfnRuntime& rt = rt_;
    if (!rt.batch_spec) return {Status::NotImplemented, "qwen4exp: the slots draft nothing"};
    if (count < 1 || count > MR) return {Status::Error, "qwen4exp: drafts for more slots than a window holds"};
    QfnSlotSession* ss[MR] = {};
    for (int i = 0; i < count; ++i) {
        ss[i] = static_cast<QfnSlotSession*>(peers[i]);
        if (pos[i] != ss[i]->pos0_ + ss[i]->kept_) return {Status::Error, "qwen4exp: drafts after a window the slot did not keep"};
    }
    const Clock::time_point d0 = Clock::now();
    std::string err;
    if (rt.dflash2_on) {
        const int max_dr = std::min(rt.S_mtp - 1, rt.dflash2.max_drafts());
        if (max_dr <= 0 || count > basalt::core::QfnDflash2::kMaxBatchSlots) {
            for (int i = 0; i < count; ++i) {
                ss[i]->n_dr_ = 0;
                ss[i]->want_capped_ = false;
            }
            if (!rt.commit_settle(err)) return {Status::Error, err};
            return {};
        }
        constexpr int kOutStride = basalt::spec::DraftPolicy::kMaxT;
        int stores[basalt::core::QfnDflash2::kMaxBatchSlots] = {};
        int32_t anchors_df[basalt::core::QfnDflash2::kMaxBatchSlots] = {};
        int64_t pos_df[basalt::core::QfnDflash2::kMaxBatchSlots] = {};
        int req_df[basalt::core::QfnDflash2::kMaxBatchSlots] = {};
        float temps_df[basalt::core::QfnDflash2::kMaxBatchSlots] = {};
        uint64_t seeds_df[basalt::core::QfnDflash2::kMaxBatchSlots] = {};
        int32_t out_ids[basalt::core::QfnDflash2::kMaxBatchSlots * kOutStride] = {};
        float out_probs[basalt::core::QfnDflash2::kMaxBatchSlots * kOutStride] = {};
        for (int i = 0; i < count; ++i) {
            QfnSlotSession& s = *ss[i];
            stores[i] = s.b_;
            anchors_df[i] = rt.win_out[s.r0_ + s.kept_ - 1];
            pos_df[i] = pos[i];
            req_df[i] = (want != nullptr && want[i] > 0) ? std::min(max_dr, want[i]) : max_dr;
            const auto& sp = rt.slot_sampling[(size_t) s.b_];
            temps_df[i] = 0.0f;   // greedy DFlash2 drafts maximize lossless target acceptance and enable CUDA graph capture
            seeds_df[i] = sp.seed;
        }
        if (!rt.dflash2.draft_batch(stores, anchors_df, pos_df, req_df, count,
                                    out_ids, out_probs, kOutStride, rt.dflash2.draft_stream(), err,
                                    temps_df, seeds_df))
            return {Status::Error, err};
        for (int i = 0; i < count; ++i) {
            QfnSlotSession& s = *ss[i];
            const int nd = req_df[i];
            std::copy(out_ids + i * kOutStride, out_ids + i * kOutStride + nd, s.dr_);
            std::copy(out_probs + i * kOutStride, out_probs + i * kOutStride + nd, s.dp_);
            s.want_capped_ = (want != nullptr && want[i] > 0 && want[i] < max_dr);
            s.n_dr_ = nd;
            s.since_draft_ = 0;
        }
        const double d_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
        rt.bt_draft += d_ms;
        rt.last_draft_ms = d_ms;
        if (!rt.commit_settle(err)) return {Status::Error, err};
        return {};
    }
    int ord[MR];
    for (int i = 0; i < count; ++i) ord[i] = i;
    sort_small(ord, count, [&](int x1, int x2) {
        return ss[x1]->acc_ + 0.05 * (double) ss[x1]->since_draft_ > ss[x2]->acc_ + 0.05 * (double) ss[x2]->since_draft_;
    });
    const int mtp_cap = std::min(MR, basalt::kernels::kVerifyMaxT);
    const int nfull = std::max(0, std::min(count, mtp_cap - count));
    const float* Rw = rt.mtp.keep_rows(rt.ver.final_R_all(), rt.win_rows, err);
    if (Rw == nullptr) return {Status::Error, err};
    const int64_t HCN = (int64_t) rt.g.hc * rt.g.n_embd;
    struct MtpStateGuard {
        QfnRuntime& rt;
        ~MtpStateGuard() {
            rt.mtp.set_cum_th(-1.0f);
            rt.mtp.set_ple_session(rt.rsp);
        }
    } mtp_guard{rt};
    for (int ci = 0; ci < count; ++ci) {
        QfnSlotSession& s = *ss[ord[ci]];
        const float* rows = Rw + (size_t) s.r0_ * HCN;
        const int32_t* picks = rt.win_out + s.r0_;
        rt.mtp.set_ple_session(rt.bslot_ss[0][(size_t) s.b_].get());
        s.n_dr_ = 0;
        s.want_capped_ = false;
        if (ci < nfull) {
            const int idx = ord[ci];
            const float eff_th = slot_effective_cum_th(s.cum_.th(), s.acc_, count);
            s.eff_th_ = eff_th;
            rt.mtp.set_cum_th(eff_th);
            int nd = 0;
            if (!rt.mtp.draft_seq(s.b_, rows, s.rows_, picks, s.pos0_, s.kept_ - 1, s.dr_, err, s.dp_, &nd)) {
                return {Status::Error, err};
            }
            if (want != nullptr && want[idx] > 0 && nd > want[idx]) {
                nd = want[idx];
                s.want_capped_ = true;
            }
            s.n_dr_ = nd;
            s.since_draft_ = 0;
        } else {
            s.eff_th_ = -1.0f;
            ++s.since_draft_;
            if (!rt.mtp.defer_rows(s.b_, rows, picks, s.kept_, s.pos0_, err)) return {Status::Error, err};
        }
    }
    if (!rt.mtp.idle(err)) return {Status::Error, err};   // (the kept rows are copied)
    rt.bt_draft += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
    if (!rt.commit_settle(err)) return {Status::Error, err};
    return {};
}

// every draft the chain made (a lookup proposal is matched against the first)
Result QfnSlotSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = std::min(n_dr_, max_n);
    std::copy(dr_, dr_ + n, ids);
    std::copy(dp_, dp_ + n, conf);
    return {};
}

// the drafts the draft-length rule keeps, as the chain applied it, within the drafter's windows
int QfnSlotSession::own_window(const float* chance, int n) const {
    if (rt_.dflash2_on && dpolicy_.has_value()) {
        const int max_dr = std::min({n, rt_.S_mtp - 1, rt_.dflash2.max_drafts()});
        return max_dr > 0 ? std::clamp(dpolicy_->window(chance, max_dr), 1, 1 + max_dr) : 1;
    }
    const float th = eff_th_ > 0.0f ? eff_th_ : cum_.th();
    int T = 1;
    while (T < rt_.S_mtp && T - 1 < n && basalt::core::draft_keep(chance, T - 1, th)) ++T;
    return T;
}

Result QfnSlotSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || row0 + n > rows_) return {Status::Error, "qwen4exp: logprobs of rows outside the slot's window"};
    if (!rt_.ver.row_logprobs(r0_ + row0, n, picks, top, out)) return {Status::Error, "logprobs: the head logits read failed"};
    return {};
}

Result QfnSlotSession::copy_logits(int row, float* out) {
    if (row < 0 || row >= rows_ || !rt_.ver.copy_logits(r0_ + row, out)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

Result QfnSlotSession::resample_row(int row, const float* bias, int32_t& token) {
    if (row < 0 || row >= rows_) return {Status::Error, "qwen4exp: a draw outside the slot's window"};
    const std::vector<float> b(bias, bias + rt_.n_vocab);
    std::string err;
    if (!rt_.ver.resample_row(r0_ + row, pos0_, b, token, err)) return {Status::Error, err};
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
