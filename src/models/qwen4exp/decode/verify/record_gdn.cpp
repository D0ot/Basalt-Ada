#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

namespace basalt::core {
using namespace verify_detail;

bool Verifier::WindowRecorder::gdn(int64_t l, const LayerView& v, bool read_q8, bool gs_split) {
    (void) l;
    using namespace basalt::kernels;
    const int n = T;
    float* xm = v_.mixed_;
    // ======================= GDN =======================
    const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                    *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                    *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                    *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                    *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    if (!proj_ok(wqkv, v.name("attn_qkv.weight"), err) || !proj_ok(wg, v.name("attn_gate.weight"), err) ||
        !proj_ok(wout, v.name("ssm_out.weight"), err))
        return false;
    const int64_t gi = gdn_idx[(size_t) cur_step];
    float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    float* qkv = v_.qkv_L_ + (size_t) gi * MT * C;
    float* hb = v_.h_L_ + (size_t) gi * MT * C;
    float* gate = v_.gate_L_ + (size_t) gi * MT * HV;
    float* beta = v_.beta_L_ + (size_t) gi * MT * HV;
    PdlScope ps(pdl);   // the layer's GDN kernels, after the hc read
    if (gs_split) {   // CUDA0's key heads in place (dec_gdn_rec's head map); the peer's arrive in the combine
        const GsLayer& GL = v_.gs_layers_[(size_t) gi];
        const int C0 = (int) (C / HK * v_.gs_nk0_), Z0 = (int) (ZV / HK * v_.gs_nk0_);
        kernels::dense_tc_pair(GL.tq, GL.wqkv0, v_.gs_qkv0_, C0, GL.tz, GL.wz0, v_.gs_z0_, Z0, v_.xq_, (int) N, n, cs);
        DecRecArgs ra;
        ra.state = state; ra.qkv = v_.gs_qkv0_; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.gs_z0_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta; ra.yq = v_.xq_;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS;
        ra.k0 = 0; ra.nk = v_.gs_nk0_; ra.qkv_out = qkv;
#if BASALT_CUDA_CC >= 90
        dec_gdn_rec(ra, n, cs);
#else
        ra.o = v_.y_;
        dec_gdn_rec_split(ra, n, cs);
        dec_gdn_rec_norm(ra, n, cs);
#endif
        dense_proj(4, GL.to, GL.wo0, v_.xq_, v_.bo_, Z0, (int) N, n, cs);
        return true;
    }
    const bool want_pair = [&] {
        static basalt::platform::EnvLatch mode_latch([] {
            return basalt::platform::env_tristate("BASALT_GDN_PAIR", basalt::platform::TriState::Auto);
        });
        const auto m = mode_latch.get();
        if (m != basalt::platform::TriState::Auto) return m == basalt::platform::TriState::On;
        if (BASALT_CUDA_CC >= 90) return true;
        static basalt::platform::PerDeviceEnvLatch dev_latch([](int dev) {
            int sms = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            return sms >= 96;   // RTX 4090 (128 SMs) / 6000 Ada win with dense_tc_pair; 46-SM 4070 / 56-SM 4070S prefer z_fork
        });
        return dev_latch.get(v_.device_);
    }();
    const bool pair_ok = want_pair && wqkv->native_data != nullptr && wg->native_data != nullptr &&
                         kernels::dense_tc_pair_supported(wqkv->native_type, wg->native_type, (int) N) &&
                         ((uintptr_t) wqkv->native_data & 15) == 0 && ((uintptr_t) wg->native_data & 15) == 0;
    const bool ab_aligned = (((uintptr_t) wa->data | (uintptr_t) wb->data | (uintptr_t) xm) & 15u) == 0;
    if (v_.batch_rec_ && batch_gdn_in_place(N) && ab_aligned &&
        v_.seg_gates_ != nullptr && v_.segf_ != nullptr) {
        const bool z_fork = !pair_ok && !v_.prof_on_ && v_.sh_cs_ != nullptr && v_.ev_fork_ != nullptr &&
                            v_.ev_join_ != nullptr;
        DecRecArgs ra;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta;
        ra.yq = wout->native_data != nullptr ? v_.xq_ : nullptr;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS;
        ra.y = v_.y_; ra.o = v_.y_; ra.single_in_place = true;
        if (!read_q8 && (wqkv->native_data != nullptr || wg->native_data != nullptr))
            native_quantize_q8_1(xm, v_.xq_, (int) N, n, cs);
        if (z_fork) {
            cudaEventRecord(v_.ev_fork_, cs);
            cudaStreamWaitEvent(v_.sh_cs_, v_.ev_fork_, 0);
            dense_proj_w(2, wg, xm, v_.xq_, v_.z_, (int) N, (int) ZV, n, v_.sh_cs_);
            cudaEventRecord(v_.ev_join_, v_.sh_cs_);
        }
        dec_gdn_gates(ra, n, v_.seg_gates_, cs);
        if (pair_ok) {
            kernels::dense_tc_pair(wqkv->native_type, wqkv->native_data, qkv, (int) C, wg->native_type, wg->native_data,
                                   v_.z_, (int) ZV, v_.xq_, (int) N, n, cs);
        } else {
            dense_proj_w(1, wqkv, xm, v_.xq_, qkv, (int) N, (int) C, n, cs);
            if (!z_fork) dense_proj_w(2, wg, xm, v_.xq_, v_.z_, (int) N, (int) ZV, n, cs);
        }
        dec_gdn_rec_seg_split(ra, v_.segf_, (size_t) gi * gdn_floats, std::min(n, v_.segf_cap_),
                              std::min(n, kVerifyMaxT), n, cs, nullptr, 0, 0, v_.seg_gates_, !z_fork);
        if (z_fork) {
            cudaStreamWaitEvent(cs, v_.ev_join_, 0);
            dec_gdn_rec_norm(ra, n, cs);
        }
        dense_proj_w(4, wout, v_.y_, v_.xq_, v_.bo_, (int) ZV, (int) N, n, cs);
        return true;
    }
    // conv, gates, recurrence, gated norm and the output's q8_1 in dec_gdn_rec's one or two launches; at
    // 2/3 the z projection runs on the side stream beside the recurrence (gdn_window.hpp)
    {
    const bool seg_split_ok = v_.batch_rec_ && v_.seg_gates_ != nullptr && n <= kDecMaxT;
    const int gdnf = ((!v_.batch_rec_ || seg_split_ok || (BASALT_CUDA_CC >= 90 && pair_ok)) &&
                      dec_gdn_rec_supported((int) N) && ab_aligned &&
                      (seg_split_ok ? n <= kDecMaxT : n <= kVerifyMaxT))
                         ? dec_gdnf_mode()
                         : 0;
#if BASALT_CUDA_CC >= 90
    auto rec = [&](DecRecArgs ra) {
        if (v_.batch_rec_) {
            if (v_.seg_gates_ != nullptr && n <= kDecMaxT) {
                ra.o = v_.y_;
                dec_gdn_gates(ra, n, v_.seg_gates_, cs);
                dec_gdn_rec_seg_split(ra, v_.segb_, (size_t) gi * gdn_floats, n, n, n, cs, nullptr, 0, 0, v_.seg_gates_, true);
            } else {
                dec_gdn_rec_seg(ra, v_.segb_, (size_t) gi * gdn_floats, n, n, cs);
            }
        } else {
            dec_gdn_rec(ra, n, cs);
        }
    };
#else
    auto rec = [&](DecRecArgs ra) {
        ra.o = v_.y_;
        if (v_.batch_rec_) {
            dec_gdn_gates(ra, n, v_.seg_gates_, cs);
            dec_gdn_rec_seg_split(ra, v_.segb_, (size_t) gi * gdn_floats, n, n, n, cs, nullptr, 0, 0, v_.seg_gates_, true);
        } else {
            dec_gdn_rec_split(ra, n, cs);
            dec_gdn_rec_norm(ra, n, cs);
        }
    };
#endif
    const bool gdnf_fork = gdnf >= 2 && v_.sh_cs_ != nullptr && v_.ev_fork_ != nullptr && v_.ev_join_ != nullptr;
    auto gdnf_z_side = [&] {
        cudaEventRecord(v_.ev_fork_, cs);
        cudaStreamWaitEvent(v_.sh_cs_, v_.ev_fork_, 0);
        PdlScope pz(pdl, true);
        dense_proj_w(2, wg, xm, v_.xq_, v_.z_, (int) N, (int) ZV, n, v_.sh_cs_);
        cudaEventRecord(v_.ev_join_, v_.sh_cs_);
    };
    if (!read_q8 && (wqkv->native_data != nullptr || wg->native_data != nullptr))
        native_quantize_q8_1(xm, v_.xq_, (int) N, n, cs);
    // qkv and z in one dense_tc_pair launch for every window width, then the
    // one-launch recurrence with the gated norm
    if (gdnf && !pair_ok && BASALT_CUDA_CC >= 90)
        note_fallback("GDN qkv + z without dense_tc_pair", wqkv->native_type,
                      wg->native_type);
    if (gdnf && pair_ok) {
        {
            PdlScope pp(pdl);   // after the hc read or the q8_1 kernel
            kernels::dense_tc_pair(wqkv->native_type, wqkv->native_data, qkv, (int) C,
                                   wg->native_type, wg->native_data, v_.z_, (int) ZV, v_.xq_, (int) N, n, cs);
        }
        for (int i = 2; i <= 5; ++i) stamp(cur_step, i);
        DecRecArgs ra;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta;
        ra.y = wout->native_data == nullptr ? v_.y_ : nullptr;
        ra.yq = wout->native_data != nullptr ? v_.xq_ : nullptr;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS;
        ra.early_trigger = pdl && wout->native_data != nullptr;
        {
            PdlScope pr(pdl);
            rec(ra);
        }
        stamp(cur_step, 6);
        dense_proj_w(4, wout, v_.y_, v_.xq_, v_.bo_, (int) ZV, (int) N, n, cs);
        return true;
    }
    const bool pk_z = (BASALT_CUDA_CC >= 90) && gdnf_fork && v_.sh_hi_ != nullptr && n <= 2;
    if (pk_z) {   // z at the greatest priority beside qkv, then the one-launch recurrence
        cudaEventRecord(v_.ev_fork_, cs);
        cudaStreamWaitEvent(v_.sh_hi_, v_.ev_fork_, 0);
        {
            PdlScope pz(pdl, true);
            dense_proj_w(2, wg, xm, v_.xq_, v_.z_, (int) N, (int) ZV, n, v_.sh_hi_);
        }
        cudaEventRecord(v_.ev_join_, v_.sh_hi_);
        dense_proj_w(1, wqkv, xm, v_.xq_, qkv, (int) N, (int) C, n, cs);
        stamp(cur_step, 2);
        DecRecArgs ra;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta;
        ra.y = wout->native_data == nullptr ? v_.y_ : nullptr;
        ra.yq = wout->native_data != nullptr ? v_.xq_ : nullptr;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS;
        cudaStreamWaitEvent(cs, v_.ev_join_, 0);
        for (int i = 3; i <= 5; ++i) stamp(cur_step, i);
        {
            PdlScope pr(pdl, true);   // after the join
            dec_gdn_rec(ra, n, cs);
        }
        stamp(cur_step, 6);
        dense_proj_w(4, wout, v_.y_, v_.xq_, v_.bo_, (int) ZV, (int) N, n, cs);
        return true;
    }
    if (gdnf_fork && gdnf == 3) gdnf_z_side();
    dense_proj_w(1, wqkv, xm, v_.xq_, qkv, (int) N, (int) C, n, cs);
    stamp(cur_step, 2);
    if (gdnf) {
        DecRecArgs ra;
        ra.state = state; ra.qkv = qkv; ra.conv_w = (const float*) wc->data; ra.x = xm;
        ra.w_alpha = (const uint16_t*) wa->data; ra.w_beta = (const uint16_t*) wb->data;
        ra.dt = (const float*) wdt->data; ra.ssm_a = (const float*) wsa->data; ra.z = v_.z_;
        ra.gamma = (const float*) wnm->data; ra.h = hb; ra.gate = gate; ra.beta = beta;
        ra.y = wout->native_data == nullptr ? v_.y_ : nullptr;
        ra.yq = wout->native_data != nullptr ? v_.xq_ : nullptr;
        ra.C = (int) C; ra.n_embd = (int) N; ra.h_k = (int) HK; ra.h_v = (int) HV; ra.eps = EPS;
        ra.early_trigger = pdl && wout->native_data != nullptr;
        if (gdnf_fork) {
            if (gdnf == 2) gdnf_z_side();
            ra.o = v_.y_;
            if (v_.batch_rec_) {
                dec_gdn_gates(ra, n, v_.seg_gates_, cs);
                dec_gdn_rec_seg_split(ra, v_.segb_, (size_t) gi * gdn_floats, n, n, n, cs, nullptr, 0, 0, v_.seg_gates_, false);
            } else {
                dec_gdn_rec_split(ra, n, cs);
            }
            for (int i = 3; i <= 5; ++i) stamp(cur_step, i);
            cudaStreamWaitEvent(cs, v_.ev_join_, 0);
            PdlScope pn(pdl, true);   // the norm follows the join
            dec_gdn_rec_norm(ra, n, cs);
            stamp(cur_step, 6);
            dense_proj_w(4, wout, v_.y_, v_.xq_, v_.bo_, (int) ZV, (int) N, n, cs);
        } else {
            dense_proj_w(2, wg, xm, v_.xq_, v_.z_, (int) N, (int) ZV, n, cs);
            for (int i = 3; i <= 5; ++i) stamp(cur_step, i);
            rec(ra);
            stamp(cur_step, 6);
            dense_proj_w(4, wout, v_.y_, v_.xq_, v_.bo_, (int) ZV, (int) N, n, cs);
        }
        return true;
    }
    }
    if (v_.batch_rec_) {   // each row from its segment's conv history, the slots read from the table
        gdn_conv_l2_seg(v_.segb_, (size_t) gi * gdn_floats + (size_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size,
                        qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs);
    } else
    gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, 0);
    stamp(cur_step, 3);
    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                 (const float*) wsa->data, gate, beta, (int) N, (int) HV,
                 n, cs);
    stamp(cur_step, 4);
    dense_proj_w(2, wg, xm, v_.xq_, v_.z_, (int) N, (int) ZV, n, cs);
    stamp(cur_step, 5);
    // the recurrence from the untouched state over tokens [0, T); outputs only for this group's
    if (v_.batch_rec_) {   // each segment's recurrence from its own slot's state
        gdn_step_norm_seg(v_.segb_, (size_t) gi * gdn_floats, hb, (int) C, gate, beta, v_.z_, (const float*) wnm->data,
                          EPS, v_.y_, (int) HK, (int) HV, n, cs);
    } else
    gdn_step_norm_multi(state, hb, (int) C, gate, beta, v_.z_, (const float*) wnm->data, EPS, v_.y_, (int) HK,
                        (int) HV, T, nullptr, cs, 0);
    stamp(cur_step, 6);
    if (wout->native_data != nullptr) native_quantize_q8_1(v_.y_, v_.xq_, (int) ZV, n, cs);
    dense_proj_w(4, wout, v_.y_, v_.xq_, v_.bo_, (int) ZV, (int) N, n, cs);
    return true;
}

}  // namespace basalt::core
