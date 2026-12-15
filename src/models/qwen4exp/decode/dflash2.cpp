#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/q5k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/env.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::core {
namespace {

uint64_t q8_bytes(int64_t rows, int64_t cols) {
    return (uint64_t) rows * (uint64_t) (cols / 32) * 34ull;
}

int env_shift() {
    static basalt::platform::EnvLatch latch([] {
        return basalt::platform::env_int("BASALT_DFLASH2_SHIFT", 1, -64, 64);
    });
    return latch.get();
}

bool env_graphs_on() {
    static basalt::platform::EnvLatch latch([] {
        return basalt::platform::env_bool("BASALT_DFLASH2_GRAPH", true);
    });
    return latch.get();
}

bool env_head_whole() {
    enum class HeadSel { Listed = 0, Whole = 1 };
    static basalt::platform::EnvLatch latch([] {
        return basalt::platform::env_enum<HeadSel>("BASALT_DFLASH2_HEAD", HeadSel::Listed, {
            {"listed", HeadSel::Listed}, {"target", HeadSel::Listed},
            {"0", HeadSel::Listed}, {"false", HeadSel::Listed},
            {"whole", HeadSel::Whole}, {"1", HeadSel::Whole}, {"true", HeadSel::Whole},
        }) == HeadSel::Whole;
    });
    return latch.get();
}

bool cells_apart(int64_t cpos, int n, int64_t bpos, int b, int64_t cap) {
    return bpos >= cpos + n ? bpos + b - cpos <= cap : cpos >= bpos + b && cpos + n - bpos <= cap;
}

void fill_pos3(int32_t* out, int n, int64_t pos0) {
    for (int i = 0; i < n; ++i) {
        const int32_t p = (int32_t) (pos0 + i);
        out[i * 3 + 0] = p;
        out[i * 3 + 1] = p;
        out[i * 3 + 2] = p;
    }
}

}  // namespace

QfnDflash2::~QfnDflash2() { release(); }

void QfnDflash2::release() {
    if (draft_stream_) { cudaStreamSynchronize(draft_stream_); cudaStreamDestroy(draft_stream_); draft_stream_ = nullptr; }
    if (commit_stream_) { cudaStreamSynchronize(commit_stream_); cudaStreamDestroy(commit_stream_); commit_stream_ = nullptr; }
    if (commit_start_ev_) { cudaEventDestroy(commit_start_ev_); commit_start_ev_ = nullptr; }
    if (commit_done_ev_) { cudaEventDestroy(commit_done_ev_); commit_done_ev_ = nullptr; }
    for (cudaEvent_t e : commit_ev_) {
        if (e) cudaEventDestroy(e);
    }
    commit_ev_.clear();
    for (cudaGraphExec_t g : full_draft_graphs_) {
        if (g) cudaGraphExecDestroy(g);
    }
    full_draft_graphs_.clear();
    for (cudaGraphExec_t g : draft_graphs_) {
        if (g) cudaGraphExecDestroy(g);
    }
    draft_graphs_.clear();
    for (cudaGraphExec_t g : batch2_draft_graphs_) {
        if (g) cudaGraphExecDestroy(g);
    }
    batch2_draft_graphs_.clear();
    graphs_on_ = env_graphs_on();
    draft_rounds_ = 0;
    head_warm_mask_.clear();
    batch2_warm_mask_ = 0;
    commit_pending_ = false;
    commit_store_ = 0;
    commit_n_ = 0;
    commit_pos0_ = 0;
    commit_next_l_ = 0;
    defer_prefill_commit_ = false;
    deferred_prefill_pending_ = false;
    deferred_p0_ = deferred_T_ = deferred_prompt_end_ = 0;
    batch_count_ = 0;
    mask_x_set_ = false;
    d_mask_x_ = nullptr;
    d_pairs_ = nullptr;
    d_c_act_ = nullptr;
    d_c_xn_ = nullptr;
    d_c_k_ = nullptr;
    d_c_v_ = nullptr;
    d_c_pos_ = nullptr;
    d_tok_ = d_pos_ = d_kv_start_ = nullptr;
    d_bpos_ = d_bkv_start_ = d_btok_ = nullptr;
    c_wg_ws_ = basalt::kernels::wgemm::Workspace{};
    h_c_pos_ = nullptr;
    for (StoreState& st : stores_) {
        if (st.ctx_ev) { cudaEventDestroy(st.ctx_ev); st.ctx_ev = nullptr; }
        if (st.ctx_stage) { cudaFreeHost(st.ctx_stage); st.ctx_stage = nullptr; }
        st.d_row_ids = nullptr;
        st.dk.clear();
        st.dv.clear();
    }
    stores_.clear();
    base_ids_.clear();
    head_mode_ = Dflash2Head::Whole;
    n_base_ = n_scored_ = 0;
    n_slots_ = 0;
    n_stores_ = 1;
    main_store_ = 0;
    max_batch_draft_ = 1;
    for (void* p : owned_dev_) {
        if (p) cudaFree(p);
    }
    owned_dev_.clear();
    if (pred_host_) { cudaFreeHost(pred_host_); pred_host_ = nullptr; }
    if (succ_host_) { cudaFreeHost(succ_host_); succ_host_ = nullptr; }
    if (host_io_) { cudaFreeHost(host_io_); host_io_ = nullptr; }
    d_pred_ = d_succ_ = nullptr;
    d_vhead_scratch_ = nullptr;
    h_commit_pos_ = h_draft_pos_ = h_tok_ = h_bpos_ = h_bkv_start_ = h_btok_ = h_out_ids_ = nullptr;
    h_out_probs_ = nullptr;
    loaded_ = false;
}

void* QfnDflash2::dev_alloc(size_t bytes, std::string& err) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        err = std::string("dflash2 cudaMalloc (") + std::to_string(bytes >> 20) + " MiB): " + cudaGetErrorString(e);
        return nullptr;
    }
    owned_dev_.push_back(p);
    vram_bytes_ += (uint64_t) bytes;
    return p;
}

bool QfnDflash2::present(const ModelFile& mf) {
    return mf.find("dflash2/data") != nullptr && mf.meta().get("dflash2") != nullptr;
}

bool QfnDflash2::plan_bytes(const ModelFile& mf, const ModelGeometry& g, int max_verify_S,
                            uint64_t& out_bytes, std::string& err, int n_slots) {
    out_bytes = 0;
    const Json* df = mf.meta().get("dflash2");
    if (!df || !df->is_object()) {
        err = "dflash2: missing meta[\"dflash2\"]";
        return false;
    }
    auto get_i = [&](const char* k, int def) -> int {
        const Json* j = df->get(k);
        return (j && j->is_number()) ? (int) j->i64() : def;
    };
    const int n_layers = get_i("n_layers", 5);
    const int H = get_i("hidden_size", (int) g.n_embd);
    const int FF = get_i("intermediate_size", 6144);
    const int n_head = get_i("n_head", 16);
    const int n_kv = get_i("n_head_kv", 2);
    const int head_dim = get_i("head_dim", 128);
    const int sw = get_i("sliding_window", 2048);
    const int B = get_i("block_size", 8);
    const int cg = get_i("conv_group_size", 16);
    const int sel_rank = get_i("selector_rank", 256);
    const Json* t_arr = df->get("target_layer_ids");
    const int n_targets = (t_arr && t_arr->is_array() && !t_arr->items.empty()) ? (int) t_arr->items.size() : 5;

    const int aq = n_head * head_dim;
    const int kv = n_kv * head_dim;
    const int dyn_rows = 4 * (H / cg);
    const int ring_cap = sw + kRingExtra;
    const int clamped_slots = std::max(0, std::min(n_slots, kMaxBatchSlots));
    const int n_stores = clamped_slots > 0 ? (clamped_slots + 1) : 1;
    const int mb = std::max(1, clamped_slots);

    uint64_t b = 0;
    // Q8_0 projections on GPU (fc + 5 layers' attn/ffn/conv)
    b += (uint64_t) n_targets * q8_bytes(H, H);
    b += (uint64_t) n_layers * (q8_bytes(aq, H) + 2 * q8_bytes(kv, H) + q8_bytes(H, aq) +
                                2 * q8_bytes(FF, H) + q8_bytes(H, FF) + 2 * q8_bytes(dyn_rows, H));
    // Norms + conv bases + selector.hidden (pred/succ live in mapped pinned host RAM)
    b += (uint64_t) (2 + n_layers * 10) * (uint64_t) H * sizeof(float);
    b += (uint64_t) sel_rank * (uint64_t) H * sizeof(uint16_t);
    // Per-store fixed FP16 sliding-window KV rings + taps + scratch/workspace margin
    b += (uint64_t) n_stores * (uint64_t) n_layers * 2 * (uint64_t) ring_cap * (uint64_t) kv * sizeof(uint16_t);
    b += (uint64_t) n_targets * ((uint64_t) std::max(8, max_verify_S) * (uint64_t) H * sizeof(float) +
                                 (uint64_t) sw * (uint64_t) H * sizeof(uint16_t));
    b += (uint64_t) mb * (uint64_t) (B - 1) * 262144ull * sizeof(float);  // upper bound (listed mode uses ~1.2 MiB/slot)
    b += (uint64_t) (B - 1) * (uint64_t) H * sizeof(float);  // d_mask_x_
    b += (uint64_t) basalt::kernels::candidate_path_pair_floats(std::max(1, B - 1), 16) * sizeof(float);  // d_pairs_
    b += (uint64_t) (26 + 4 * (mb - 1)) << 20;  // scratch + commit/draft wgemm workspaces
    out_bytes = b;
    return true;
}

void QfnDflash2::note_prompt(const int32_t* ids, int64_t n, int store) {
    if (!loaded_ || head_mode_ != Dflash2Head::Listed || !ids || n <= 0) return;
    stores_[(size_t) resolve_store(store)].ctx_rows.note_prompt(ids, n);
}

void QfnDflash2::note_prompt(const int64_t* ids, int64_t n, int store) {
    if (!loaded_ || head_mode_ != Dflash2Head::Listed || !ids || n <= 0) return;
    stores_[(size_t) resolve_store(store)].ctx_rows.note_prompt(ids, n);
}

void QfnDflash2::note_tokens(const int32_t* ids, int64_t n, int store) {
    if (!loaded_ || head_mode_ != Dflash2Head::Listed || !ids || n <= 0) return;
    Dflash2CtxRows& cr = stores_[(size_t) resolve_store(store)].ctx_rows;
    for (int64_t i = 0; i < n; ++i) cr.note(ids[i]);
}

int QfnDflash2::tap_slot(int layer) const {
    for (size_t i = 0; i < tap_layers_.size(); ++i) {
        if (tap_layers_[i] == layer) return (int) i;
    }
    return -1;
}

float* QfnDflash2::verify_tap_ptr(int slot) {
    if (slot < 0 || slot >= (int) verify_tap_.size()) return nullptr;
    return verify_tap_[(size_t) slot];
}

void QfnDflash2::invalidate(int store) {
    if (commit_pending_ && commit_stream_) {
        cudaStreamSynchronize(commit_stream_);
        commit_pending_ = false;
        commit_next_l_ = 0;
    }
    if (stores_.empty()) return;
    StoreState& st = stores_[(size_t) resolve_store(store)];
    st.kv_valid = false;
    st.kv_pos = 0;
    st.kv_start = 0;
}

void QfnDflash2::invalidate_all() {
    if (commit_pending_ && commit_stream_) {
        cudaStreamSynchronize(commit_stream_);
        commit_pending_ = false;
        commit_next_l_ = 0;
    }
    graphs_on_ = env_graphs_on();
    for (StoreState& st : stores_) {
        st.kv_valid = false;
        st.kv_pos = 0;
        st.kv_start = 0;
    }
}

void QfnDflash2::reset(int64_t resume_pos, int store) {
    if (commit_pending_ && commit_stream_) {
        cudaStreamSynchronize(commit_stream_);
        commit_pending_ = false;
        commit_next_l_ = 0;
    }
    if (resume_pos <= 0) graphs_on_ = env_graphs_on();
    if (stores_.empty()) return;
    StoreState& st = stores_[(size_t) resolve_store(store)];
    const int64_t pos = std::max<int64_t>(0, resume_pos);
    if (st.kv_valid && pos >= st.kv_start && pos <= st.kv_pos) {
        st.kv_pos = pos;
        st.kv_start = std::max(st.kv_start, st.kv_pos - sliding_window_);
    } else {
        st.kv_start = pos;
        st.kv_pos = pos;
        st.kv_valid = true;
    }
    if (pos == 0 && head_mode_ == Dflash2Head::Listed && !base_ids_.empty()) {
        if (st.ctx_rows.busy() && st.ctx_ev) cudaEventSynchronize(st.ctx_ev);
        st.ctx_rows.reset(n_vocab_, base_ids_.data(), n_base_);
    }
}

bool QfnDflash2::store_kv_valid(int store) const {
    return !stores_.empty() && stores_[(size_t) resolve_store(store)].kv_valid;
}

int64_t QfnDflash2::store_kv_pos(int store) const {
    return stores_.empty() ? 0 : stores_[(size_t) resolve_store(store)].kv_pos;
}

int64_t QfnDflash2::store_kv_start(int store) const {
    return stores_.empty() ? 0 : stores_[(size_t) resolve_store(store)].kv_start;
}

void QfnDflash2::upload_ctx_rows(StoreState& st, int32_t anchor, cudaStream_t stream) {
    if (head_mode_ != Dflash2Head::Listed || !st.d_row_ids || !st.ctx_stage) return;
    if (st.ctx_rows.busy() && cudaEventQuery(st.ctx_ev) == cudaSuccess) st.ctx_rows.released();
    if (anchor >= 0) st.ctx_rows.note(anchor);
    const Dflash2CtxRows::Upload up = st.ctx_rows.stage(st.ctx_stage);
    if (up.spans > 0) {
        bool copy_ok = true;
        for (int s = 0; s < up.spans; ++s) {
            if (cudaMemcpyAsync(st.d_row_ids + n_base_ + up.first[s], st.ctx_stage + up.first[s],
                                (size_t) up.n[s] * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                copy_ok = false;
                break;
            }
        }
        if (copy_ok && cudaEventRecord(st.ctx_ev, stream) == cudaSuccess) st.ctx_rows.sent(up);
        else st.ctx_rows.released();
    }
}

bool QfnDflash2::flush_ctx_rows_sync(StoreState& st, cudaStream_t stream) {
    if (head_mode_ != Dflash2Head::Listed || !st.d_row_ids || !st.ctx_stage) return true;
    if (st.ctx_rows.busy()) {
        if (st.ctx_ev && cudaEventSynchronize(st.ctx_ev) != cudaSuccess) return false;
        st.ctx_rows.released();
    }
    const Dflash2CtxRows::Upload up = st.ctx_rows.stage(st.ctx_stage);
    if (up.spans > 0) {
        for (int s = 0; s < up.spans; ++s) {
            if (cudaMemcpyAsync(st.d_row_ids + n_base_ + up.first[s], st.ctx_stage + up.first[s],
                                (size_t) up.n[s] * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                st.ctx_rows.released();
                return false;
            }
        }
        st.ctx_rows.sent(up);
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            st.ctx_rows.released();
            return false;
        }
        st.ctx_rows.released();
    }
    return true;
}

bool QfnDflash2::copy_store(int from_store, int to_store, int64_t upto, std::string& err) {
    if (!loaded_) return true;
    if (from_store < 0 || from_store >= n_stores_ || to_store < 0 || to_store >= n_stores_) {
        err = "dflash2 copy_store: store index out of range";
        return false;
    }
    if (commit_pending_ && commit_stream_) {
        if (commit_next_l_ < n_layers_ && !flush_commit_tail(n_layers_, commit_stream_, false, err)) return false;
        if (cudaStreamSynchronize(commit_stream_) != cudaSuccess) {
            err = "dflash2 copy_store: commit_stream sync failed";
            return false;
        }
        commit_pending_ = false;
        commit_next_l_ = 0;
    }
    if (from_store == to_store) {
        reset(upto, to_store);
        return true;
    }
    StoreState& src = stores_[(size_t) from_store];
    StoreState& dst = stores_[(size_t) to_store];

    // Copy dynamic Listed draft-vocabulary ring + device row IDs.
    if (head_mode_ == Dflash2Head::Listed) {
        if (!flush_ctx_rows_sync(src, commit_stream_)) {
            err = "dflash2 copy_store: failed to flush source ctx_rows";
            return false;
        }
        if (dst.ctx_rows.busy() && dst.ctx_ev) {
            (void) cudaEventSynchronize(dst.ctx_ev);
            dst.ctx_rows.released();
        }
        dst.ctx_rows = src.ctx_rows;
        dst.ctx_rows.released();
        if (cudaMemcpyAsync(dst.d_row_ids + n_base_, src.d_row_ids + n_base_,
                            (size_t) Dflash2CtxRows::kRows * sizeof(int32_t),
                            cudaMemcpyDeviceToDevice, commit_stream_) != cudaSuccess) {
            err = "dflash2 copy_store: ctx row IDs D2D copy failed";
            return false;
        }
    }

    const int64_t target_pos = std::max<int64_t>(0, upto);
    if (src.kv_valid && target_pos > 0 && src.kv_start < target_pos && target_pos <= src.kv_pos) {
        const int64_t start = std::max<int64_t>(src.kv_start, target_pos - sliding_window_);
        const int64_t len = target_pos - start;
        const size_t row_bytes = (size_t) (n_kv_ * head_dim_) * sizeof(uint16_t);
        const int64_t r0 = start % ring_cap_;
        const int64_t n1 = std::min<int64_t>(len, ring_cap_ - r0);
        const int64_t n2 = len - n1;
        for (int l = 0; l < n_layers_; ++l) {
            const uint8_t* sk = reinterpret_cast<const uint8_t*>(src.dk[(size_t) l]);
            const uint8_t* sv = reinterpret_cast<const uint8_t*>(src.dv[(size_t) l]);
            uint8_t* tk = reinterpret_cast<uint8_t*>(dst.dk[(size_t) l]);
            uint8_t* tv = reinterpret_cast<uint8_t*>(dst.dv[(size_t) l]);
            if (cudaMemcpyAsync(tk + (size_t) r0 * row_bytes, sk + (size_t) r0 * row_bytes,
                                (size_t) n1 * row_bytes, cudaMemcpyDeviceToDevice, commit_stream_) != cudaSuccess ||
                cudaMemcpyAsync(tv + (size_t) r0 * row_bytes, sv + (size_t) r0 * row_bytes,
                                (size_t) n1 * row_bytes, cudaMemcpyDeviceToDevice, commit_stream_) != cudaSuccess) {
                err = "dflash2 copy_store: KV ring D2D copy failed";
                return false;
            }
            if (n2 > 0) {
                if (cudaMemcpyAsync(tk, sk, (size_t) n2 * row_bytes, cudaMemcpyDeviceToDevice, commit_stream_) != cudaSuccess ||
                    cudaMemcpyAsync(tv, sv, (size_t) n2 * row_bytes, cudaMemcpyDeviceToDevice, commit_stream_) != cudaSuccess) {
                    err = "dflash2 copy_store: KV ring wrap D2D copy failed";
                    return false;
                }
            }
        }
        dst.kv_valid = true;
        dst.kv_start = start;
        dst.kv_pos = target_pos;
    } else {
        dst.kv_valid = true;
        dst.kv_start = target_pos;
        dst.kv_pos = target_pos;
    }
    const cudaError_t se = cudaStreamSynchronize(commit_stream_);
    if (se != cudaSuccess) {
        err = std::string("dflash2 copy_store sync: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

bool QfnDflash2::load(const ModelFile& mf, const ModelGeometry& g, const NativeHead* head,
                      int max_verify_S, LoadPlan& reads, std::string& err, int n_slots) {
    release();
    vram_bytes_ = 0;
    host_bytes_ = 0;

    const Json* df = mf.meta().get("dflash2");
    if (!df || !df->is_object() || mf.find("dflash2/data") == nullptr) {
        err = "dflash2: missing dflash2/data section or meta[\"dflash2\"]";
        return false;
    }
    if (!head || !head->loaded()) {
        err = "dflash2: native_head must be loaded first";
        return false;
    }
    head_ = head;
    n_vocab_ = head_->n_out();
    max_verify_S_ = std::max(8, max_verify_S);
    n_slots_ = std::max(0, std::min(n_slots, kMaxBatchSlots));
    n_stores_ = n_slots_ > 0 ? (n_slots_ + 1) : 1;
    main_store_ = n_slots_ > 0 ? n_slots_ : 0;
    max_batch_draft_ = std::max(1, n_slots_);

    auto get_i = [&](const char* k, int def) -> int {
        const Json* j = df->get(k);
        return (j && j->is_number()) ? (int) j->i64() : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const Json* j = df->get(k);
        return (j && j->is_number()) ? (float) j->num() : def;
    };

    n_layers_ = get_i("n_layers", 5);
    hidden_size_ = get_i("hidden_size", (int) g.n_embd);
    intermediate_size_ = get_i("intermediate_size", 6144);
    n_head_ = get_i("n_head", 16);
    n_kv_ = get_i("n_head_kv", 2);
    head_dim_ = get_i("head_dim", 128);
    sliding_window_ = get_i("sliding_window", 2048);
    ring_cap_ = sliding_window_ + kRingExtra;
    block_size_ = get_i("block_size", 8);
    const Json* causal_j = df->get("is_causal");
    is_causal_ = causal_j ? causal_j->b : true;
    rope_theta_ = get_f("rope_theta", 10000000.0f);
    eps_ = get_f("rms_norm_eps", 1e-6f);
    mask_token_id_ = get_i("mask_token_id", 248077);
    conv_group_ = get_i("conv_group_size", 16);
    selector_rank_ = get_i("selector_rank", 256);
    selector_top_k_ = get_i("selector_top_k", 16);

    if (hidden_size_ != g.n_embd || hidden_size_ % conv_group_ != 0 || head_->n_in() != hidden_size_) {
        err = "dflash2: incompatible hidden_size or conv_group_size";
        return false;
    }

    const Json* t_arr = df->get("target_layer_ids");
    if (!t_arr || !t_arr->is_array() || t_arr->items.empty() || (int) t_arr->items.size() > kMaxTargets) {
        err = "dflash2: invalid target_layer_ids";
        return false;
    }
    const int shift = env_shift();
    target_layers_.clear();
    tap_layers_.clear();
    for (const Json& it : t_arr->items) {
        const int tid = (int) it.i64();
        target_layers_.push_back(tid);
        tap_layers_.push_back(tid + shift);
    }

    const Json* tensors = df->get("tensors");
    if (!tensors || !tensors->is_object()) {
        err = "dflash2: missing tensors table in meta[\"dflash2\"]";
        return false;
    }

    const FileRange sec = mf.range("dflash2/data");
    const int fidx = reads.file(sec.path);
    int dev = 0;
    cudaGetDevice(&dev);

    auto queue_dev = [&](const std::string& name, void* dst, uint64_t expect_bytes) -> bool {
        const Json* tj = tensors->get(name);
        if (!tj || !tj->is_object()) {
            err = "dflash2: missing tensor " + name;
            return false;
        }
        const uint64_t off = (uint64_t) tj->get("offset")->u64();
        const uint64_t nb = (uint64_t) tj->get("bytes")->u64();
        if (expect_bytes != 0 && nb != expect_bytes) {
            err = "dflash2: tensor " + name + " size mismatch (" + std::to_string(nb) + " vs " + std::to_string(expect_bytes) + ")";
            return false;
        }
        LoadItem it;
        it.file = fidx;
        it.off = sec.offset + off;
        it.bytes = nb;
        it.dev = dst;
        it.device = dev;
        reads.add(it);
        return true;
    };

    auto alloc_q8 = [&](const std::string& name, int64_t rows, int64_t cols, uint8_t*& out_ptr) -> bool {
        const uint64_t nb = q8_bytes(rows, cols);
        out_ptr = (uint8_t*) dev_alloc((size_t) nb, err);
        if (!out_ptr) return false;
        pending_q8_.push_back({out_ptr, rows, cols});
        return queue_dev(name, out_ptr, nb);
    };

    auto alloc_f32 = [&](const std::string& name, int64_t count, float*& out_ptr) -> bool {
        const uint64_t nb = (uint64_t) count * sizeof(float);
        out_ptr = (float*) dev_alloc((size_t) nb, err);
        if (!out_ptr) return false;
        return queue_dev(name, out_ptr, nb);
    };

    const int n_targets = (int) target_layers_.size();
    fc_.assign((size_t) n_targets, nullptr);
    for (int j = 0; j < n_targets; ++j) {
        if (!alloc_q8("fc." + std::to_string(j) + ".weight", hidden_size_, hidden_size_, fc_[(size_t) j])) return false;
    }
    if (!alloc_f32("hidden_norm.weight", hidden_size_, hidden_norm_)) return false;
    if (!alloc_f32("norm.weight", hidden_size_, norm_)) return false;

    const int groups = hidden_size_ / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const int aq = n_head_ * head_dim_;
    const int kv = n_kv_ * head_dim_;

    layers_.resize((size_t) n_layers_);
    for (int l = 0; l < n_layers_; ++l) {
        LayerWeights& L = layers_[(size_t) l];
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!alloc_q8(p + "attn_q.weight", aq, hidden_size_, L.attn_q)) return false;
        if (!alloc_q8(p + "attn_k.weight", kv, hidden_size_, L.attn_k)) return false;
        if (!alloc_q8(p + "attn_v.weight", kv, hidden_size_, L.attn_v)) return false;
        if (!alloc_q8(p + "attn_output.weight", hidden_size_, aq, L.attn_output)) return false;
        if (!alloc_q8(p + "ffn_gate.weight", intermediate_size_, hidden_size_, L.ffn_gate)) return false;
        if (!alloc_q8(p + "ffn_up.weight", intermediate_size_, hidden_size_, L.ffn_up)) return false;
        if (!alloc_q8(p + "ffn_down.weight", hidden_size_, intermediate_size_, L.ffn_down)) return false;
        if (!alloc_q8(p + "attn_conv.weight", dyn_rows, hidden_size_, L.attn_conv)) return false;
        if (!alloc_q8(p + "ffn_conv.weight", dyn_rows, hidden_size_, L.ffn_conv)) return false;
        if (!alloc_f32(p + "attn_norm.weight", hidden_size_, L.attn_norm)) return false;
        if (!alloc_f32(p + "ffn_norm.weight", hidden_size_, L.ffn_norm)) return false;
        if (!alloc_f32(p + "attn_q_norm.weight", head_dim_, L.q_norm)) return false;
        if (!alloc_f32(p + "attn_k_norm.weight", head_dim_, L.k_norm)) return false;
        if (!alloc_f32(p + "attn_conv.base", 4ll * hidden_size_, L.attn_conv_base)) return false;
        if (!alloc_f32(p + "ffn_conv.base", 4ll * hidden_size_, L.ffn_conv_base)) return false;
    }

    {
        const uint64_t nb = (uint64_t) selector_rank_ * (uint64_t) hidden_size_ * sizeof(uint16_t);
        sel_hidden_ = (uint16_t*) dev_alloc((size_t) nb, err);
        if (!sel_hidden_ || !queue_dev("selector.hidden.weight", sel_hidden_, nb)) return false;
    }

    auto alloc_mapped_cb = [&](const std::string& name, uint16_t*& host_ptr, const uint16_t*& dev_ptr) -> bool {
        const Json* tj = tensors->get(name);
        if (!tj || !tj->is_object()) {
            err = "dflash2: missing tensor " + name;
            return false;
        }
        const uint64_t off = (uint64_t) tj->get("offset")->u64();
        const uint64_t nb = (uint64_t) tj->get("bytes")->u64();
        const uint64_t expect = (uint64_t) n_vocab_ * (uint64_t) selector_rank_ * sizeof(uint16_t);
        if (nb != expect) {
            err = "dflash2: codebook " + name + " size mismatch";
            return false;
        }
        if (cudaHostAlloc((void**) &host_ptr, (size_t) nb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            err = "dflash2: cudaHostAllocMapped failed for " + name;
            return false;
        }
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, host_ptr, 0) != cudaSuccess) {
            err = "dflash2: cudaHostGetDevicePointer failed for " + name;
            return false;
        }
        dev_ptr = (const uint16_t*) dp;
        host_bytes_ += nb;
        LoadItem it;
        it.file = fidx;
        it.off = sec.offset + off;
        it.bytes = nb;
        it.host = (uint8_t*) host_ptr;
        reads.add(it);
        return true;
    };
    if (!alloc_mapped_cb("selector.pred", pred_host_, d_pred_)) return false;
    if (!alloc_mapped_cb("selector.succ", succ_host_, d_succ_)) return false;

    // Per-store fixed sliding-window FP16 KV rings: [n_stores_][n_layers_][ring_cap_ * kv].
    const size_t kv_bytes = (size_t) ring_cap_ * (size_t) kv * sizeof(uint16_t);
    stores_.resize((size_t) n_stores_);
    head_warm_mask_.assign((size_t) n_stores_, 0u);
    for (int s = 0; s < n_stores_; ++s) {
        StoreState& st = stores_[(size_t) s];
        st.dk.resize((size_t) n_layers_, nullptr);
        st.dv.resize((size_t) n_layers_, nullptr);
        for (int l = 0; l < n_layers_; ++l) {
            st.dk[(size_t) l] = (uint16_t*) dev_alloc(kv_bytes, err);
            st.dv[(size_t) l] = (uint16_t*) dev_alloc(kv_bytes, err);
            if (!st.dk[(size_t) l] || !st.dv[(size_t) l]) return false;
        }
    }

    // Tap buffers (verify F32 + prefill tail BF16).
    verify_tap_.resize((size_t) n_targets, nullptr);
    prefill_tap_.resize((size_t) n_targets, nullptr);
    for (int j = 0; j < n_targets; ++j) {
        verify_tap_[(size_t) j] = (float*) dev_alloc((size_t) max_verify_S_ * (size_t) hidden_size_ * sizeof(float), err);
        prefill_tap_[(size_t) j] = (uint16_t*) dev_alloc((size_t) sliding_window_ * (size_t) hidden_size_ * sizeof(uint16_t), err);
        if (!verify_tap_[(size_t) j] || !prefill_tap_[(size_t) j]) return false;
    }

    // Scratch buffers (sized for kRows=64 commit_prefill chunks and max_batch_draft_ * block_size_ drafting).
    const int max_c = basalt::kernels::wgemm::kRows;  // 64
    const int mb = max_batch_draft_;                  // 1 (solo) or 2 (--batch 2)
    const int B_all = mb * block_size_;               // 8 or 16
    const int D_all = mb * std::max(1, block_size_ - 1);
    const size_t act_b = std::max(basalt::kernels::wgemm::act_bytes(hidden_size_),
                                  basalt::kernels::wgemm::act_bytes(intermediate_size_));
    // wgemm::act_bytes(K) is [16][K] bf16; for up to 64 rows we allocate 4 * act_bytes.
    d_act_ = dev_alloc(act_b * 4, err);
    d_acc_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_x_ = (float*) dev_alloc((size_t) B_all * (size_t) hidden_size_ * sizeof(float), err);
    d_xn_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_tmp_ = (float*) dev_alloc((size_t) B_all * (size_t) hidden_size_ * sizeof(float), err);
    d_dyn_ = (float*) dev_alloc((size_t) B_all * (size_t) dyn_rows * sizeof(float), err);
    d_q_ = (float*) dev_alloc((size_t) B_all * (size_t) aq * sizeof(float), err);
    d_qo_ = (float*) dev_alloc((size_t) B_all * (size_t) aq * sizeof(float), err);
    d_k_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_v_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_gate_ = (float*) dev_alloc((size_t) B_all * (size_t) intermediate_size_ * sizeof(float), err);
    d_up_ = (float*) dev_alloc((size_t) B_all * (size_t) intermediate_size_ * sizeof(float), err);

    // Decide head scoring mode (#1423): Listed (4.9x faster) with per-store 1,024-entry dynamic context ring.
    head_mode_ = Dflash2Head::Whole;
    n_base_ = 0;
    n_scored_ = n_vocab_;
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    const bool i8p_rows_ok = cc_major >= 8 && head_->i8p() != nullptr &&
                             basalt::kernels::i8p_supported(hidden_size_);
    const bool q80_rows_ok = cc_major >= 8 && head_->type() == 8 &&
                             (!head_->planes() || basalt::kernels::q80p_supported(hidden_size_, 1)) &&
                             hidden_size_ >= 1024 && (hidden_size_ % 32) == 0;
    const bool q6k_rows_ok = head_->type() == 14 && basalt::kernels::q6k_head_supported(hidden_size_, 1);
    if (!env_head_whole() && (i8p_rows_ok || q80_rows_ok || q6k_rows_ok)) {
        std::vector<int32_t> base_ids;
        if (mf.find("mtp/draft_vocab") != nullptr) {
            if (!dflash2_read_list(mf.range("mtp/draft_vocab"), n_vocab_, selector_top_k_, base_ids, err)) {
                return false;
            }
        } else {
            base_ids = dflash2_default_bpe_list(n_vocab_);
        }
        if ((int) base_ids.size() >= selector_top_k_ && (int64_t) base_ids.size() + Dflash2CtxRows::kRows <= n_vocab_) {
            head_mode_ = Dflash2Head::Listed;
            n_base_ = (int) base_ids.size();
            n_scored_ = n_base_ + (int) Dflash2CtxRows::kRows;
            base_ids_ = base_ids;
            std::vector<int32_t> init_ids((size_t) n_scored_, -1);
            std::copy(base_ids_.begin(), base_ids_.end(), init_ids.begin());
            for (int s = 0; s < n_stores_; ++s) {
                StoreState& st = stores_[(size_t) s];
                st.ctx_rows.reset(n_vocab_, base_ids_.data(), n_base_);
                st.d_row_ids = (int32_t*) dev_alloc((size_t) n_scored_ * sizeof(int32_t), err);
                if (!st.d_row_ids) return false;
                if (cudaMemcpy(st.d_row_ids, init_ids.data(), (size_t) n_scored_ * sizeof(int32_t),
                               cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaHostAlloc((void**) &st.ctx_stage, (size_t) Dflash2CtxRows::kRows * sizeof(int32_t),
                                  cudaHostAllocDefault) != cudaSuccess ||
                    cudaEventCreateWithFlags(&st.ctx_ev, cudaEventDisableTiming) != cudaSuccess) {
                    err = "dflash2: failed to initialize listed draft-vocab buffers";
                    return false;
                }
            }
            basalt::log::info("basalt dflash2", "draft head: listed (%d base + %lld ctx = %d of %d rows, %s, %d stores)",
                              n_base_, (long long) Dflash2CtxRows::kRows, n_scored_, n_vocab_,
                              mf.find("mtp/draft_vocab") != nullptr ? "pack mtp/draft_vocab" : "default BPE+special",
                              n_stores_);
        }
    }

    const size_t attn_sc = basalt::kernels::gqa_decode_scratch_floats(ring_cap_, block_size_, n_head_, head_dim_);
    d_attn_scratch_ = (float*) dev_alloc(attn_sc * sizeof(float), err);
    d_head_xq_ = dev_alloc(basalt::kernels::native_q8_1_bytes(hidden_size_, B_all), err);
    d_vhead_scratch_ = nullptr;
    if (head_mode_ == Dflash2Head::Whole && head_->vproxy() != nullptr) {
        const size_t vsc = basalt::kernels::q6k_vhead_scratch_bytes(std::max(1, block_size_ - 1));
        d_vhead_scratch_ = dev_alloc(vsc, err);
        if (!d_vhead_scratch_) return false;
        cudaMemset(d_vhead_scratch_, 0, vsc);
    }
    d_logits_ = (float*) dev_alloc((size_t) D_all * (size_t) n_scored_ * sizeof(float), err);
    d_sel_h_ = (float*) dev_alloc((size_t) D_all * (size_t) selector_rank_ * sizeof(float), err);
    d_lp_ = (float*) dev_alloc((size_t) D_all * (size_t) basalt::kernels::kLogprobStride * sizeof(float), err);
    d_lp_scratch_ = (float*) dev_alloc(basalt::kernels::row_logprobs_scratch_floats(std::max(1, block_size_ - 1), n_scored_) * sizeof(float), err);
    // Single-slot draft input block [d_pos_(3*B) | d_kv_start_(1) | d_tok_(B)] + batch2 input block [d_bpos_(mb*3*B) | d_bkv_start_(mb) | d_btok_(mb*B)].
    const size_t single_meta_ints = (size_t) (std::max(max_c, block_size_) * 3 + 1 + block_size_);
    const size_t batch_meta_ints = (size_t) mb * (size_t) (3 * block_size_ + 1 + block_size_);
    d_pos_ = (int32_t*) dev_alloc((single_meta_ints + batch_meta_ints) * sizeof(int32_t), err);
    if (d_pos_) {
        d_kv_start_ = d_pos_ + 3 * block_size_;
        d_tok_ = d_kv_start_ + 1;
        d_bpos_ = d_pos_ + single_meta_ints;
        d_bkv_start_ = d_bpos_ + mb * 3 * block_size_;
        d_btok_ = d_bkv_start_ + mb;
    }
    d_out_ids_ = (int32_t*) dev_alloc((size_t) D_all * sizeof(int32_t), err);
    d_out_probs_ = (float*) dev_alloc((size_t) D_all * sizeof(float), err);
    d_mask_x_ = (float*) dev_alloc((size_t) std::max(1, block_size_ - 1) * (size_t) hidden_size_ * sizeof(float), err);
    d_pairs_ = (float*) dev_alloc(
        basalt::kernels::candidate_path_pair_floats(std::max(1, block_size_ - 1), selector_top_k_) * sizeof(float), err);

    // Disjoint commit scratch + stream/events for overlapped commit_verify (#1490).
    d_c_act_ = dev_alloc(act_b * 4, err);
    d_c_xn_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_c_k_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_c_v_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_c_pos_ = (int32_t*) dev_alloc((size_t) max_c * 3 * sizeof(int32_t), err);

    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (cudaStreamCreateWithPriority(&commit_stream_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
        cudaStreamCreateWithPriority(&draft_stream_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
        cudaEventCreateWithFlags(&commit_start_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&commit_done_ev_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: failed to create commit/draft streams/events";
        return false;
    }
    commit_ev_.assign((size_t) n_layers_, nullptr);
    for (cudaEvent_t& ev : commit_ev_) {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "dflash2: failed to create commit layer event";
            return false;
        }
    }
    if (!d_act_ || !d_acc_ || !d_x_ || !d_xn_ || !d_tmp_ || !d_dyn_ || !d_q_ || !d_qo_ ||
        !d_k_ || !d_v_ || !d_gate_ || !d_up_ || !d_attn_scratch_ || !d_head_xq_ ||
        !d_logits_ || !d_sel_h_ || !d_lp_ || !d_lp_scratch_ || !d_tok_ || !d_pos_ || !d_out_ids_ || !d_out_probs_ ||
        !d_mask_x_ || !d_pairs_ || !d_c_act_ || !d_c_xn_ || !d_c_k_ || !d_c_v_ || !d_c_pos_) {
        return false;
    }

    // Resident pinned host I/O slices: commit_pos, h_c_pos, draft_pos/tok, batch_pos/kv_start/tok, out_ids, out_probs.
    {
        auto align16 = [](size_t n) -> size_t { return (n + 15u) & ~size_t(15u); };
        const size_t off_cpos = 0;
        const size_t off_vcpos = align16(off_cpos + (size_t) std::max(sliding_window_, max_c) * 3 * sizeof(int32_t));
        const size_t off_dpos = align16(off_vcpos + (size_t) max_c * 3 * sizeof(int32_t));
        const size_t off_bpos = align16(off_dpos + (size_t) (block_size_ * 4 + 1) * sizeof(int32_t));
        const size_t off_oids = align16(off_bpos + batch_meta_ints * sizeof(int32_t));
        const size_t off_oprobs = align16(off_oids + (size_t) D_all * sizeof(int32_t));
        const size_t total_io = align16(off_oprobs + (size_t) D_all * sizeof(float));
        if (cudaHostAlloc(&host_io_, total_io, cudaHostAllocPortable) != cudaSuccess) {
            err = "dflash2: cudaHostAlloc failed for pinned host I/O";
            return false;
        }
        std::memset(host_io_, 0, total_io);
        uint8_t* base = (uint8_t*) host_io_;
        h_commit_pos_ = reinterpret_cast<int32_t*>(base + off_cpos);
        h_c_pos_ = reinterpret_cast<int32_t*>(base + off_vcpos);
        h_draft_pos_ = reinterpret_cast<int32_t*>(base + off_dpos);
        h_tok_ = h_draft_pos_ + 3 * block_size_ + 1;
        h_bpos_ = reinterpret_cast<int32_t*>(base + off_bpos);
        h_bkv_start_ = h_bpos_ + mb * 3 * block_size_;
        h_btok_ = h_bkv_start_ + mb;
        h_out_ids_ = reinterpret_cast<int32_t*>(base + off_oids);
        h_out_probs_ = reinterpret_cast<float*>(base + off_oprobs);
    }

    // Size wgemm workspace across all calls QfnDflash2 makes (up to kRows=64 rows, covering 2*8=16 batch drafting).
    namespace wg = basalt::kernels::wgemm;
    size_t max_p = 0, max_t = 0;
    auto need = [&](wg::Format fmt, int64_t K, std::initializer_list<int64_t> rows) {
        wg::Call c;
        c.fmt = fmt;
        c.K = K;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        max_p = std::max(max_p, p);
        max_t = std::max(max_t, t);
    };
    need(wg::Format::Q8, hidden_size_, {hidden_size_});
    need(wg::Format::Q8, hidden_size_, {kv, kv});
    need(wg::Format::Q8, hidden_size_, {dyn_rows});
    need(wg::Format::Q8, hidden_size_, {aq, kv, kv});
    need(wg::Format::Q8, hidden_size_, {intermediate_size_, intermediate_size_});
    need(wg::Format::Q8, intermediate_size_, {hidden_size_});
    need(wg::Format::Bf16, hidden_size_, {selector_rank_});
    wg_ws_.partial_floats = max_p;
    wg_ws_.tickets_n = max_t;
    wg_ws_.partial = (float*) dev_alloc(max_p * sizeof(float), err);
    wg_ws_.tickets = (int32_t*) dev_alloc(max_t * sizeof(int32_t), err);
    c_wg_ws_.partial_floats = max_p;
    c_wg_ws_.tickets_n = max_t;
    c_wg_ws_.partial = (float*) dev_alloc(max_p * sizeof(float), err);
    c_wg_ws_.tickets = (int32_t*) dev_alloc(max_t * sizeof(int32_t), err);
    if (!wg_ws_.partial || !wg_ws_.tickets || !c_wg_ws_.partial || !c_wg_ws_.tickets) return false;
    cudaMemset(wg_ws_.tickets, 0, max_t * sizeof(int32_t));
    cudaMemset(c_wg_ws_.tickets, 0, max_t * sizeof(int32_t));

    rope_ = basalt::kernels::RopeSpec{};
    rope_.rot = head_dim_;
    rope_.theta = rope_theta_;
    rope_.scaling = basalt::kernels::rope_scaling();
    rope_.scaling.freq_base = rope_theta_;

    invalidate_all();
    return true;
}

bool QfnDflash2::prewarm_commit(std::string& err) {
    if (fc_.empty() || layers_.empty() || verify_tap_.empty() || stores_.empty() || commit_stream_ == nullptr) return true;
    namespace wg = basalt::kernels::wgemm;
    const int cap = std::min(max_verify_S_, wg::kRows);
    const int kv = n_kv_ * head_dim_;
    const LayerWeights& L0 = layers_[0];
    if (cudaMemsetAsync(verify_tap_[0], 0, (size_t) cap * (size_t) hidden_size_ * sizeof(float),
                        commit_stream_) != cudaSuccess) {
        err = std::string("dflash2 prewarm memset: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    fill_pos3(h_c_pos_, cap, 0);
    if (cudaMemcpyAsync(d_c_pos_, h_c_pos_, (size_t) cap * 3 * sizeof(int32_t),
                        cudaMemcpyHostToDevice, commit_stream_) != cudaSuccess) {
        err = std::string("dflash2 prewarm pos copy: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const int widths[] = {1, 9, 16, 17, 33};
    for (int n_test : widths) {
        if (n_test > cap) continue;
        {
            basalt::kernels::PdlScope pdl(true, true);
            wg::pack(verify_tap_[0], hidden_size_, hidden_size_, n_test, d_c_act_, commit_stream_);
            wg::Call c_fc;
            c_fc.fmt = wg::Format::Q8;
            c_fc.K = hidden_size_;
            c_fc.epi = wg::Epilogue::Store;
            c_fc.n = 1;
            c_fc.m[0] = {fc_[0], hidden_size_, nullptr, d_acc_, hidden_size_};
            wg::gemm(c_fc, d_c_act_, n_test, c_wg_ws_, commit_stream_);
            if (fc_.size() > 1) {
                c_fc.epi = wg::Epilogue::Add;
                c_fc.m[0] = {fc_[1], hidden_size_, nullptr, d_acc_, hidden_size_};
                wg::gemm(c_fc, d_c_act_, n_test, c_wg_ws_, commit_stream_);
            }
            wg::norm_pack(d_acc_, hidden_norm_, eps_, hidden_size_, n_test, d_c_act_, d_c_xn_, commit_stream_);
            wg::Call c_kv;
            c_kv.fmt = wg::Format::Q8;
            c_kv.K = hidden_size_;
            c_kv.n = 2;
            c_kv.m[0] = {L0.attn_k, kv, nullptr, d_c_k_, kv};
            c_kv.m[1] = {L0.attn_v, kv, nullptr, d_c_v_, kv};
            wg::gemm(c_kv, d_c_act_, n_test, c_wg_ws_, commit_stream_);
        }
        basalt::kernels::attn_qk_prepare(nullptr, d_c_k_, d_c_v_, nullptr, L0.k_norm, eps_, rope_, d_c_pos_,
                                         n_test, 0, n_kv_, nullptr, stores_[0].dk[0], stores_[0].dv[0], 0, commit_stream_,
                                         head_dim_, false, ring_cap_);
    }
    const cudaError_t e = cudaStreamSynchronize(commit_stream_);
    if (e != cudaSuccess) {
        err = std::string("dflash2 prewarm_commit: ") + cudaGetErrorString(e);
        return false;
    }
    invalidate_all();
    return true;
}

bool QfnDflash2::finish(std::string& err) {
    if (!pending_q8_.empty()) {
        uint64_t max_bytes = 0;
        for (const auto& q : pending_q8_) max_bytes = std::max(max_bytes, q8_bytes(q.rows, q.cols));
        void* tmp = nullptr;
        if (cudaMalloc(&tmp, (size_t) max_bytes) != cudaSuccess) {
            err = "dflash2: out of VRAM converting Q8_0 weights to planes";
            return false;
        }
        for (const auto& q : pending_q8_) {
            const uint64_t nb = q8_bytes(q.rows, q.cols);
            if (cudaMemcpy(tmp, q.ptr, (size_t) nb, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                cudaFree(tmp);
                err = "dflash2: cudaMemcpy failed during q8_planes";
                return false;
            }
            basalt::kernels::wgemm::q8_planes(tmp, q.rows, q.cols, q.ptr, nullptr);
        }
        const cudaError_t e = cudaDeviceSynchronize();
        cudaFree(tmp);
        pending_q8_.clear();
        if (e != cudaSuccess) {
            err = std::string("dflash2 finish: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (!prewarm_commit(err)) return false;
    loaded_ = true;
    basalt::log::info("basalt", "dflash2: %d layers, block=%d, window=%d, causal=%d, stores=%d, taps=[%d,%d,%d,%d,%d], "
                      "%.1f MiB VRAM + %.1f MiB mapped host codebooks",
                      n_layers_, block_size_, sliding_window_, is_causal_ ? 1 : 0, n_stores_,
                      tap_layers_.size() > 0 ? tap_layers_[0] : -1,
                      tap_layers_.size() > 1 ? tap_layers_[1] : -1,
                      tap_layers_.size() > 2 ? tap_layers_[2] : -1,
                      tap_layers_.size() > 3 ? tap_layers_[3] : -1,
                      tap_layers_.size() > 4 ? tap_layers_[4] : -1,
                      (double) vram_bytes_ / 1048576.0, (double) host_bytes_ / 1048576.0);
    return true;
}

bool QfnDflash2::commit_kv_from_acc(int store, int n, int64_t pos0, cudaStream_t stream, std::string& err, int64_t host_pos_off) {
    namespace wg = basalt::kernels::wgemm;
    StoreState& st = stores_[(size_t) resolve_store(store)];
    int32_t* hp = h_commit_pos_ + (size_t) host_pos_off * 3;
    fill_pos3(hp, n, pos0);
    cudaMemcpyAsync(d_c_pos_, hp, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    basalt::kernels::PdlScope pdl(true, true);
    wg::norm_pack(d_acc_, hidden_norm_, eps_, hidden_size_, n, d_c_act_, d_c_xn_, stream);
    const int kv = n_kv_ * head_dim_;
    for (int l = 0; l < n_layers_; ++l) {
        const LayerWeights& L = layers_[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = hidden_size_;
        c.n = 2;
        c.m[0] = {L.attn_k, kv, nullptr, d_c_k_, kv};
        c.m[1] = {L.attn_v, kv, nullptr, d_c_v_, kv};
        wg::gemm(c, d_c_act_, n, c_wg_ws_, stream);
        basalt::kernels::attn_qk_prepare(nullptr, d_c_k_, d_c_v_, nullptr, L.k_norm, eps_, rope_, d_c_pos_, n, 0, n_kv_,
                                         nullptr, st.dk[(size_t) l], st.dv[(size_t) l], pos0, stream, head_dim_, false,
                                         ring_cap_);
    }
    if (!st.kv_valid || pos0 > st.kv_pos || pos0 + n < st.kv_start) {
        st.kv_start = pos0;
    }
    st.kv_pos = pos0 + n;
    st.kv_start = std::max(st.kv_start, st.kv_pos - sliding_window_);
    st.kv_valid = true;
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        err = std::string("dflash2 commit_kv: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::flush_commit_tail(int upto, cudaStream_t cstream, bool record_ev, std::string& err) {
    namespace wg = basalt::kernels::wgemm;
    const int n = commit_n_;
    const int64_t pos0 = commit_pos0_;
    const int kv = n_kv_ * head_dim_;
    StoreState& st = stores_[(size_t) resolve_store(commit_store_)];
    basalt::kernels::PdlScope pdl(true, true);
    if (commit_next_l_ == 0 && upto > 0) {
        wg::norm_pack(d_acc_, hidden_norm_, eps_, hidden_size_, n, d_c_act_, d_c_xn_, cstream);
    }
    while (commit_next_l_ < upto && commit_next_l_ < n_layers_) {
        const int l = commit_next_l_;
        const LayerWeights& L = layers_[(size_t) l];
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = hidden_size_;
        c.n = 2;
        c.m[0] = {L.attn_k, kv, nullptr, d_c_k_, kv};
        c.m[1] = {L.attn_v, kv, nullptr, d_c_v_, kv};
        wg::gemm(c, d_c_act_, n, c_wg_ws_, cstream);
        basalt::kernels::attn_qk_prepare(nullptr, d_c_k_, d_c_v_, nullptr, L.k_norm, eps_, rope_, d_c_pos_, n, 0, n_kv_,
                                         nullptr, st.dk[(size_t) l], st.dv[(size_t) l], pos0, cstream, head_dim_, false,
                                         ring_cap_);
        if (record_ev && cudaEventRecord(commit_ev_[(size_t) l], cstream) != cudaSuccess) {
            err = "dflash2: failed to record commit layer event";
            return false;
        }
        ++commit_next_l_;
    }
    if (commit_next_l_ >= n_layers_) {
        if (cudaEventRecord(commit_done_ev_, cstream) != cudaSuccess) {
            err = "dflash2: failed to record commit done event";
            return false;
        }
    }
    return true;
}

bool QfnDflash2::join_commit(cudaStream_t stream, std::string& err) {
    if (!commit_pending_) return true;
    if (commit_next_l_ < n_layers_) {
        if (!flush_commit_tail(n_layers_, commit_stream_, false, err)) return false;
    }
    if (stream != commit_stream_ && cudaStreamWaitEvent(stream, commit_done_ev_, 0) != cudaSuccess) {
        err = "dflash2: stream wait for commit_done_ev failed";
        return false;
    }
    commit_pending_ = false;
    commit_next_l_ = 0;
    return true;
}

bool QfnDflash2::commit_verify(int n_accepted, int64_t pos0, cudaStream_t stream, std::string& err, int store) {
    if (!loaded_ || n_accepted <= 0) return true;
    if (n_accepted > max_verify_S_) {
        err = "dflash2 commit_verify: n_accepted exceeds max_verify_S";
        return false;
    }
    if (!join_commit(stream, err)) return false;
    if (cudaEventRecord(commit_start_ev_, stream) != cudaSuccess ||
        cudaStreamWaitEvent(commit_stream_, commit_start_ev_, 0) != cudaSuccess) {
        err = "dflash2: failed to fork commit_verify";
        return false;
    }

    const int sidx = resolve_store(store);
    StoreState& st = stores_[(size_t) sidx];
    namespace wg = basalt::kernels::wgemm;
    fill_pos3(h_c_pos_, n_accepted, pos0);
    cudaMemcpyAsync(d_c_pos_, h_c_pos_, (size_t) n_accepted * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, commit_stream_);
    basalt::kernels::PdlScope pdl(true, true);
    const int n_targets = (int) fc_.size();
    for (int j = 0; j < n_targets; ++j) {
        wg::pack(verify_tap_[(size_t) j], hidden_size_, hidden_size_, n_accepted, d_c_act_, commit_stream_);
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = hidden_size_;
        c.epi = (j == 0) ? wg::Epilogue::Store : wg::Epilogue::Add;
        c.n = 1;
        c.m[0] = {fc_[(size_t) j], hidden_size_, nullptr, d_acc_, hidden_size_};
        wg::gemm(c, d_c_act_, n_accepted, c_wg_ws_, commit_stream_);
    }
    commit_store_ = sidx;
    commit_n_ = n_accepted;
    commit_pos0_ = pos0;
    commit_next_l_ = 0;
    commit_pending_ = true;
    if (!flush_commit_tail(n_layers_, commit_stream_, true, err)) return false;
    if (!st.kv_valid || pos0 > st.kv_pos || pos0 + n_accepted < st.kv_start) {
        st.kv_start = pos0;
    }
    st.kv_pos = pos0 + n_accepted;
    st.kv_start = std::max(st.kv_start, st.kv_pos - sliding_window_);
    st.kv_valid = true;
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        err = std::string("dflash2 commit_verify: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::commit_verify_early(cudaEvent_t after_taps, int n_window, int64_t pos0, std::string& err, int store) {
    if (!loaded_ || n_window <= 0) return true;
    if (after_taps == nullptr) {
        err = "dflash2 commit_verify_early: missing taps event";
        return false;
    }
    if (n_window > max_verify_S_) {
        err = "dflash2 commit_verify_early: n_window exceeds max_verify_S";
        return false;
    }
    if (commit_pending_ && commit_next_l_ < n_layers_) {
        if (!flush_commit_tail(n_layers_, commit_stream_, false, err)) return false;
    }
    commit_pending_ = false;
    commit_next_l_ = 0;
    if (cudaStreamWaitEvent(commit_stream_, after_taps, 0) != cudaSuccess) {
        err = "dflash2: failed to wait on solo window taps event";
        return false;
    }

    namespace wg = basalt::kernels::wgemm;
    fill_pos3(h_c_pos_, n_window, pos0);
    cudaMemcpyAsync(d_c_pos_, h_c_pos_, (size_t) n_window * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, commit_stream_);
    {
        basalt::kernels::PdlScope pdl(true, true);
        const int n_targets = (int) fc_.size();
        for (int j = 0; j < n_targets; ++j) {
            wg::pack(verify_tap_[(size_t) j], hidden_size_, hidden_size_, n_window, d_c_act_, commit_stream_);
            wg::Call c;
            c.fmt = wg::Format::Q8;
            c.K = hidden_size_;
            c.epi = (j == 0) ? wg::Epilogue::Store : wg::Epilogue::Add;
            c.n = 1;
            c.m[0] = {fc_[(size_t) j], hidden_size_, nullptr, d_acc_, hidden_size_};
            wg::gemm(c, d_c_act_, n_window, c_wg_ws_, commit_stream_);
        }
    }
    commit_store_ = resolve_store(store);
    commit_n_ = n_window;
    commit_pos0_ = pos0;
    commit_next_l_ = 0;
    commit_pending_ = true;
    if (!flush_commit_tail(n_layers_, commit_stream_, true, err)) return false;
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        err = std::string("dflash2 commit_verify_early: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

void QfnDflash2::finish_early_commit(int n_accepted, int64_t pos0, int store) {
    if (!loaded_ || n_accepted <= 0) return;
    StoreState& st = stores_[(size_t) resolve_store(store)];
    if (!st.kv_valid || pos0 > st.kv_pos || pos0 + n_accepted < st.kv_start) {
        st.kv_start = pos0;
    }
    st.kv_pos = pos0 + n_accepted;
    st.kv_start = std::max(st.kv_start, st.kv_pos - sliding_window_);
    st.kv_valid = true;
}

bool QfnDflash2::commit_verify_segs(const Dflash2CommitSeg* segs, int n_seg, cudaStream_t after_stream, std::string& err) {
    if (!loaded_ || n_seg <= 0 || segs == nullptr) return true;
    int total_kept = 0;
    for (int i = 0; i < n_seg; ++i) {
        if (segs[i].store < 0 || segs[i].store >= n_stores_ || segs[i].kept < 0 ||
            segs[i].row0 < 0 || segs[i].row0 + segs[i].kept > max_verify_S_) {
            err = "dflash2 commit_verify_segs: segment out of bounds";
            return false;
        }
        total_kept += segs[i].kept;
    }
    if (total_kept <= 0) return true;
    if (total_kept > max_verify_S_) {
        err = "dflash2 commit_verify_segs: total_kept exceeds max_verify_S";
        return false;
    }
    if (commit_pending_ && commit_next_l_ < n_layers_) {
        if (!flush_commit_tail(n_layers_, commit_stream_, false, err)) return false;
    }
    commit_pending_ = false;
    commit_next_l_ = 0;
    if (after_stream != nullptr) {
        if (cudaEventRecord(commit_start_ev_, after_stream) != cudaSuccess ||
            cudaStreamWaitEvent(commit_stream_, commit_start_ev_, 0) != cudaSuccess) {
            err = "dflash2: failed to fork commit_verify_segs";
            return false;
        }
    }

    namespace wg = basalt::kernels::wgemm;
    const int H = hidden_size_;
    const int kv = n_kv_ * head_dim_;
    int off = 0;
    for (int i = 0; i < n_seg; ++i) {
        if (segs[i].kept <= 0) continue;
        fill_pos3(h_c_pos_ + off * 3, segs[i].kept, segs[i].pos0);
        off += segs[i].kept;
    }
    cudaMemcpyAsync(d_c_pos_, h_c_pos_, (size_t) total_kept * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, commit_stream_);

    {
        basalt::kernels::PdlScope pdl(true, true);
        const int n_targets = (int) fc_.size();
        for (int j = 0; j < n_targets; ++j) {
            int p_off = 0;
            for (int i = 0; i < n_seg; ++i) {
                if (segs[i].kept <= 0) continue;
                wg::pack(verify_tap_[(size_t) j] + (size_t) segs[i].row0 * (size_t) H, H, H, segs[i].kept,
                         static_cast<uint16_t*>(d_c_act_) + (size_t) p_off * (size_t) H, commit_stream_);
                p_off += segs[i].kept;
            }
            wg::Call c;
            c.fmt = wg::Format::Q8;
            c.K = H;
            c.epi = (j == 0) ? wg::Epilogue::Store : wg::Epilogue::Add;
            c.n = 1;
            c.m[0] = {fc_[(size_t) j], H, nullptr, d_acc_, H};
            wg::gemm(c, d_c_act_, total_kept, c_wg_ws_, commit_stream_);
        }
        wg::norm_pack(d_acc_, hidden_norm_, eps_, H, total_kept, d_c_act_, d_c_xn_, commit_stream_);
        for (int l = 0; l < n_layers_; ++l) {
            const LayerWeights& L = layers_[(size_t) l];
            wg::Call c;
            c.fmt = wg::Format::Q8;
            c.K = H;
            c.n = 2;
            c.m[0] = {L.attn_k, kv, nullptr, d_c_k_, kv};
            c.m[1] = {L.attn_v, kv, nullptr, d_c_v_, kv};
            wg::gemm(c, d_c_act_, total_kept, c_wg_ws_, commit_stream_);
            int k_off = 0;
            for (int i = 0; i < n_seg; ++i) {
                const int k_n = segs[i].kept;
                if (k_n <= 0) continue;
                StoreState& st = stores_[(size_t) segs[i].store];
                basalt::kernels::attn_qk_prepare(nullptr,
                                                 d_c_k_ + (size_t) k_off * (size_t) kv,
                                                 d_c_v_ + (size_t) k_off * (size_t) kv,
                                                 nullptr, L.k_norm, eps_, rope_,
                                                 d_c_pos_ + (size_t) k_off * 3,
                                                 k_n, 0, n_kv_, nullptr,
                                                 st.dk[(size_t) l], st.dv[(size_t) l],
                                                 segs[i].pos0, commit_stream_, head_dim_, false, ring_cap_);
                k_off += k_n;
            }
            if (cudaEventRecord(commit_ev_[(size_t) l], commit_stream_) != cudaSuccess) {
                err = "dflash2: failed to record segmented commit layer event";
                return false;
            }
        }
    }
    if (cudaEventRecord(commit_done_ev_, commit_stream_) != cudaSuccess) {
        err = "dflash2: failed to record segmented commit done event";
        return false;
    }
    for (int i = 0; i < n_seg; ++i) {
        const int k_n = segs[i].kept;
        if (k_n <= 0) continue;
        StoreState& st = stores_[(size_t) segs[i].store];
        const int64_t p0 = segs[i].pos0;
        if (!st.kv_valid || p0 > st.kv_pos || p0 + k_n < st.kv_start) {
            st.kv_start = p0;
        }
        st.kv_pos = p0 + k_n;
        st.kv_start = std::max(st.kv_start, st.kv_pos - sliding_window_);
        st.kv_valid = true;
    }
    commit_n_ = total_kept;
    commit_next_l_ = n_layers_;
    commit_pending_ = true;
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        err = std::string("dflash2 commit_verify_segs: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::prefill_tap_bf16(int slot, const uint16_t* mixed_bf, int64_t T, int64_t p0, int64_t prompt_end,
                                  cudaStream_t stream, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= (int) prefill_tap_.size()) return true;
    const int64_t keep_from = std::max<int64_t>(0, prompt_end - sliding_window_);
    const int64_t ov_a = std::max(p0, keep_from);
    const int64_t ov_b = std::min(p0 + T, prompt_end);
    if (ov_a >= ov_b) return true;
    const int64_t count = ov_b - ov_a;
    const int64_t src_off = ov_a - p0;
    const int64_t dst_off = ov_a - keep_from;
    if (dst_off < 0 || dst_off + count > sliding_window_) {
        err = "dflash2 prefill_tap_bf16: tail slice out of bounds";
        return false;
    }
    const cudaError_t e = cudaMemcpyAsync(
        prefill_tap_[(size_t) slot] + (size_t) dst_off * (size_t) hidden_size_,
        mixed_bf + (size_t) src_off * (size_t) hidden_size_,
        (size_t) count * (size_t) hidden_size_ * sizeof(uint16_t),
        cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) {
        err = std::string("dflash2 prefill_tap_bf16: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

void QfnDflash2::note_deferred_prefill(int64_t p0, int64_t T, int64_t prompt_end) {
    deferred_p0_ = p0;
    deferred_T_ = T;
    deferred_prompt_end_ = prompt_end;
    deferred_prefill_pending_ = true;
}

bool QfnDflash2::flush_deferred_prefill(cudaStream_t stream, std::string& err) {
    if (!deferred_prefill_pending_) return true;
    deferred_prefill_pending_ = false;
    if (!commit_prefill(deferred_p0_, deferred_T_, deferred_prompt_end_, stream, err)) return false;
    const cudaError_t se = cudaStreamSynchronize(stream);
    if (se != cudaSuccess) {
        err = std::string("dflash2 flush_deferred_prefill: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

bool QfnDflash2::commit_prefill(int64_t p0, int64_t T, int64_t prompt_end, cudaStream_t stream, std::string& err) {
    if (!loaded_) return true;
    if (!join_commit(stream, err)) return false;
    const int64_t keep_from = std::max<int64_t>(0, prompt_end - sliding_window_);
    const int64_t ov_a = std::max(p0, keep_from);
    const int64_t ov_b = std::min(p0 + T, prompt_end);
    if (ov_a >= ov_b) return true;

    namespace wg = basalt::kernels::wgemm;
    const int64_t total = ov_b - ov_a;
    const int64_t base_dst = ov_a - keep_from;
    const int n_targets = (int) fc_.size();
    const int max_c = wg::kRows;  // 64

    for (int64_t off = 0; off < total; off += max_c) {
        const int c = (int) std::min<int64_t>(max_c, total - off);
        {
            basalt::kernels::PdlScope pdl(true, true);
            for (int j = 0; j < n_targets; ++j) {
                const uint16_t* src = prefill_tap_[(size_t) j] + (size_t) (base_dst + off) * (size_t) hidden_size_;
                wg::Call call;
                call.fmt = wg::Format::Q8;
                call.K = hidden_size_;
                call.epi = (j == 0) ? wg::Epilogue::Store : wg::Epilogue::Add;
                call.n = 1;
                call.m[0] = {fc_[(size_t) j], hidden_size_, nullptr, d_acc_, hidden_size_};
                wg::gemm(call, src, c, wg_ws_, stream);
            }
        }
        if (!commit_kv_from_acc(main_store_, c, ov_a + off, stream, err, base_dst + off)) return false;
    }
    return true;
}

void QfnDflash2::draft_pre_attn(int l, int b_rows, cudaStream_t stream) {
    namespace wg = basalt::kernels::wgemm;
    const int B = b_rows;
    const int H = hidden_size_;
    const int AQ = n_head_ * head_dim_;
    const int KV = n_kv_ * head_dim_;
    const int groups = H / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const LayerWeights& L = layers_[(size_t) l];

    basalt::kernels::PdlScope pdl(true, true);
    wg::norm_pack(d_x_, L.attn_norm, eps_, H, B, d_act_, d_xn_, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = H;
        c.n = 1;
        c.m[0] = {L.attn_conv, dyn_rows, nullptr, d_dyn_, dyn_rows};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2_bf16(d_xn_, d_dyn_, dyn_rows, L.attn_conv_base, d_act_, B, H, conv_group_, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = H;
        c.n = 3;
        c.m[0] = {L.attn_q, AQ, nullptr, d_q_, AQ};
        c.m[1] = {L.attn_k, KV, nullptr, d_k_, KV};
        c.m[2] = {L.attn_v, KV, nullptr, d_v_, KV};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
}

void QfnDflash2::draft_post_attn(int l, int b_rows, cudaStream_t stream) {
    namespace wg = basalt::kernels::wgemm;
    const int B = b_rows;
    const int H = hidden_size_;
    const int FF = intermediate_size_;
    const int AQ = n_head_ * head_dim_;
    const int groups = H / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const LayerWeights& L = layers_[(size_t) l];

    basalt::kernels::PdlScope pdl(true, true);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = AQ;
        c.n = 1;
        c.m[0] = {L.attn_output, H, nullptr, d_tmp_, H};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2_add(d_tmp_, d_dyn_ + 2 * groups, dyn_rows, L.attn_conv_base + 2 * H, d_x_, B, H, conv_group_, stream);

    wg::norm_pack(d_x_, L.ffn_norm, eps_, H, B, d_act_, d_xn_, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = H;
        c.n = 1;
        c.m[0] = {L.ffn_conv, dyn_rows, nullptr, d_dyn_, dyn_rows};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2_bf16(d_xn_, d_dyn_, dyn_rows, L.ffn_conv_base, d_act_, B, H, conv_group_, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = H;
        c.n = 2;
        c.m[0] = {L.ffn_gate, FF, nullptr, d_gate_, FF};
        c.m[1] = {L.ffn_up, FF, nullptr, d_up_, FF};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::swiglu_bf16(d_gate_, d_up_, d_act_, B, FF, FF, stream);
    {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.K = FF;
        c.n = 1;
        c.m[0] = {L.ffn_down, H, nullptr, d_tmp_, H};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2_add(d_tmp_, d_dyn_ + 2 * groups, dyn_rows, L.ffn_conv_base + 2 * H, d_x_, B, H, conv_group_, stream);
}

void QfnDflash2::draft_head(int store, int n_draft, cudaStream_t stream, bool& head_ok) {
    namespace wg = basalt::kernels::wgemm;
    const int H = hidden_size_;
    const StoreState& st = stores_[(size_t) resolve_store(store)];
    basalt::kernels::PdlScope pdl(true, true);
    wg::norm_pack(d_x_ + H, norm_, eps_, H, n_draft, d_act_, d_xn_, stream);
    if (head_mode_ == Dflash2Head::Listed) {
        if (head_->i8p() != nullptr) {
            basalt::kernels::w8a8_quantize(d_xn_, d_head_xq_, H, n_draft, stream);
            basalt::kernels::i8p_head_rows(head_->i8p(), H, n_vocab_, st.d_row_ids, n_scored_, d_head_xq_, n_draft,
                                           d_logits_, stream);
            for (int t = 0; t < n_draft; ++t)
                basalt::kernels::q5k_head_mask_unmapped(
                    d_logits_ + (size_t) t * (size_t) n_scored_ + (size_t) n_base_, st.d_row_ids + n_base_,
                    (int) Dflash2CtxRows::kRows, stream);
            head_ok = true;
        } else {
            basalt::kernels::native_quantize_q8_1(d_xn_, d_head_xq_, H, n_draft, stream);
            if (head_->type() == 14) {
                head_ok = basalt::kernels::q6k_head_mmvq_rows_multi(head_->weights(), st.d_row_ids, d_head_xq_,
                                                                    d_logits_, H, n_scored_, n_draft, stream);
            } else {
                head_ok = head_->planes()
                    ? basalt::kernels::q80p_mmvq_rows_multi(head_->weights(), st.d_row_ids, d_head_xq_,
                                                            d_logits_, H, n_scored_, n_draft, stream)
                    : basalt::kernels::native_q8_0_mmvq_rows(head_->weights(), st.d_row_ids, d_head_xq_,
                                                             d_logits_, H, n_scored_, n_draft, stream);
            }
        }
    } else {
        std::string ignored;
        head_ok = head_->run_rows_approx(d_xn_, n_draft, d_head_xq_, d_vhead_scratch_, d_logits_, stream, ignored);
    }
    {
        wg::Call c;
        c.fmt = wg::Format::Bf16;
        c.K = H;
        c.n = 1;
        c.m[0] = {(const uint8_t*) sel_hidden_, selector_rank_, nullptr, d_sel_h_, selector_rank_};
        wg::gemm(c, d_act_, n_draft, wg_ws_, stream);
    }
    basalt::kernels::row_logprobs(d_logits_, n_draft, head_mode_ == Dflash2Head::Listed ? n_scored_ : n_vocab_,
                                  d_tok_ + 1, selector_top_k_, d_lp_, d_lp_scratch_, stream,
                                  head_mode_ == Dflash2Head::Listed ? st.d_row_ids : nullptr);
}

void QfnDflash2::draft_part(int store, int k, const NativeEmbed* emb, int b_rows, int n_draft, cudaStream_t stream, bool& head_ok) {
    if (k == 0) emb->gather_dev(d_tok_, 1, d_x_, stream);
    else draft_post_attn(k - 1, b_rows, stream);
    if (k < n_layers_) draft_pre_attn(k, b_rows, stream);
    else draft_head(store, n_draft, stream, head_ok);
}

void QfnDflash2::run_draft_part(int store, int k, const NativeEmbed* emb, int b_rows, int n_draft, cudaStream_t stream, bool& head_ok) {
    const int D1 = block_size_ - 1;
    const int sidx = resolve_store(store);
    const bool is_head = (k == n_layers_);
    const int w_idx = (n_draft >= 1 && n_draft <= D1) ? (n_draft - 1) : -1;
    const uint32_t wbit = (w_idx >= 0 && n_draft <= 31) ? (1u << n_draft) : 0u;
    const size_t stride = (size_t) (n_layers_ + 1);
    const size_t per_store = (size_t) D1 * stride;
    if (graphs_on_ && D1 > 0 && w_idx >= 0 && (head_warm_mask_[(size_t) sidx] & wbit) != 0u &&
        draft_graphs_.size() == (size_t) n_stores_ * per_store) {
        cudaGraphExec_t& g = draft_graphs_[(size_t) sidx * per_store + (size_t) w_idx * stride + (size_t) k];
        if (!g && !defer_prefill_commit_) {
            cudaGraph_t graph = nullptr;
            bool ok = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess;
            if (ok) {
                draft_part(sidx, k, emb, b_rows, n_draft, stream, head_ok);
                ok = head_ok && cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
                     cudaGraphInstantiateWithFlags(&g, graph, 0) == cudaSuccess;
            }
            if (graph) cudaGraphDestroy(graph);
            if (!ok) {
                (void) cudaGetLastError();
                if (g) cudaGraphExecDestroy(g);
                g = nullptr;
                graphs_on_ = false;
                basalt::log::warn("basalt dflash2", "drafter stage graph failed to capture; falling back to direct launches");
            }
        }
        if (g) {
            if (cudaGraphLaunch(g, stream) == cudaSuccess) return;
            (void) cudaGetLastError();
            graphs_on_ = false;
        }
    }
    draft_part(sidx, k, emb, b_rows, n_draft, stream, head_ok);
    if (is_head && head_ok && wbit != 0u) head_warm_mask_[(size_t) sidx] |= wbit;
}

void QfnDflash2::draft_full_greedy(int store, const NativeEmbed* emb, int n_draft, int b_rows, cudaStream_t stream, bool& head_ok) {
    const int H = hidden_size_;
    const int sidx = resolve_store(store);
    StoreState& st = stores_[(size_t) sidx];
    if (b_rows > 1) {
        cudaMemcpyAsync(d_x_ + H, d_mask_x_, (size_t) (b_rows - 1) * (size_t) H * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream);
    }
    emb->gather_dev(d_tok_, 1, d_x_, stream);
    for (int l = 0; l < n_layers_; ++l) {
        draft_pre_attn(l, b_rows, stream);
        const LayerWeights& L = layers_[(size_t) l];
        basalt::kernels::attn_qk_prepare(d_q_, d_k_, d_v_, L.q_norm, L.k_norm, eps_, rope_, d_pos_, b_rows,
                                         n_head_, n_kv_, d_qo_, st.dk[(size_t) l], st.dv[(size_t) l], 0, stream,
                                         head_dim_, false, ring_cap_, d_pos_);
        {
            basalt::kernels::PdlScope pdl(true, true);
            basalt::kernels::gqa_window_attn(d_qo_, st.dk[(size_t) l], st.dv[(size_t) l], n_head_, n_kv_, head_dim_,
                                             0, b_rows, b_rows, sliding_window_, ring_cap_, d_attn_scratch_, ring_cap_,
                                             nullptr, stream, false, {}, is_causal_, (uint16_t*) d_act_,
                                             d_pos_, d_kv_start_);
        }
        draft_post_attn(l, b_rows, stream);
    }
    draft_head(sidx, n_draft, stream, head_ok);
    if (!head_ok) return;

    basalt::kernels::CandidateDraw draw{};
    basalt::kernels::candidate_path(d_lp_, basalt::kernels::kLogprobStride, selector_top_k_, d_sel_h_,
                                    d_pred_, d_succ_, selector_rank_, d_tok_, n_draft,
                                    d_out_ids_, d_out_probs_, draw, stream, d_pairs_);
    cudaMemcpyAsync(h_out_ids_, d_out_ids_, (size_t) n_draft * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_out_probs_, d_out_probs_, (size_t) n_draft * sizeof(float), cudaMemcpyDeviceToHost, stream);
}

bool QfnDflash2::run_full_draft_greedy(int store, const NativeEmbed* emb, int n_draft, int b_rows, cudaStream_t stream, bool& head_ok) {
    const int D1 = block_size_ - 1;
    const int sidx = resolve_store(store);
    const uint32_t wbit = (n_draft >= 1 && n_draft <= 31) ? (1u << n_draft) : 0u;
    if (graphs_on_ && D1 > 0 && n_draft >= 1 && n_draft <= D1 && (head_warm_mask_[(size_t) sidx] & wbit) != 0u) {
        if (full_draft_graphs_.empty()) full_draft_graphs_.assign((size_t) n_stores_ * (size_t) D1, nullptr);
        cudaGraphExec_t& g = full_draft_graphs_[(size_t) sidx * (size_t) D1 + (size_t) (n_draft - 1)];
        if (!g && !defer_prefill_commit_) {
            cudaGraph_t graph = nullptr;
            bool ok = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess;
            if (ok) {
                draft_full_greedy(sidx, emb, n_draft, b_rows, stream, head_ok);
                ok = head_ok && cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
                     cudaGraphInstantiateWithFlags(&g, graph, 0) == cudaSuccess;
            }
            if (graph) cudaGraphDestroy(graph);
            if (!ok) {
                (void) cudaGetLastError();
                if (g) cudaGraphExecDestroy(g);
                g = nullptr;
                graphs_on_ = false;
                basalt::log::warn("basalt dflash2", "monolithic drafter graph failed to capture; falling back to direct launches");
            }
        }
        if (g) {
            if (cudaGraphLaunch(g, stream) == cudaSuccess) return true;
            (void) cudaGetLastError();
            graphs_on_ = false;
        }
    }
    draft_full_greedy(sidx, emb, n_draft, b_rows, stream, head_ok);
    if (head_ok && wbit != 0u) head_warm_mask_[(size_t) sidx] |= wbit;
    return head_ok;
}

bool QfnDflash2::draft_launch(int32_t anchor, int64_t pos, int max_drafts, cudaStream_t stream, std::string& err,
                              float temp, uint64_t seed, int store) {
    if (!loaded_) {
        err = "dflash2: not loaded";
        return false;
    }
    if (stream == nullptr) stream = draft_stream_;
    if (stream == nullptr) {
        err = "dflash2: missing non-null CUDA stream";
        return false;
    }
    const NativeEmbed* emb = native_embed();
    if (!emb) {
        err = "dflash2: native_embed is null";
        return false;
    }

    const int sidx = resolve_store(store);
    StoreState& st = stores_[(size_t) sidx];
    const int B = block_size_;  // 8
    const int D1 = B - 1;
    const int H = hidden_size_;
    const int n_draft = std::min(D1, max_drafts);
    const int B_eff = (is_causal_ && n_draft > 0) ? (1 + n_draft) : B;

    if (!mask_x_set_) {
        for (int i = 1; i < B; ++i) h_tok_[i] = mask_token_id_;
        cudaMemcpyAsync(d_tok_ + 1, h_tok_ + 1, (size_t) D1 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        emb->gather_dev(d_tok_ + 1, D1, d_mask_x_, stream);
        mask_x_set_ = true;
    }

    // Overlap commit_verify's K/V ring writes layer-by-layer unless the ring cells overlap or stores differ (#1490).
    bool forked = commit_pending_;
    if (forked && (commit_store_ != sidx || commit_next_l_ >= n_layers_ ||
                   !cells_apart(commit_pos0_, commit_n_, pos, B_eff, ring_cap_))) {
        if (!join_commit(stream, err)) return false;
        forked = false;
    }

    fill_pos3(h_draft_pos_, B_eff, pos);
    h_draft_pos_[3 * B] = (int32_t) st.kv_start;
    h_tok_[0] = anchor;
    cudaMemcpyAsync(d_pos_, h_draft_pos_, (size_t) (3 * B + 2) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    if (n_draft > 0 && head_mode_ == Dflash2Head::Listed) {
        upload_ctx_rows(st, anchor, stream);
    }

    if (n_draft > 0) ++draft_rounds_;

    bool head_ok = true;
    if (!forked && n_draft >= 1 && n_draft <= D1 && temp <= 0.0f) {
        if (!run_full_draft_greedy(sidx, emb, n_draft, B_eff, stream, head_ok) || !head_ok) {
            err = head_mode_ == Dflash2Head::Listed
                ? "dflash2: listed draft head kernel unavailable"
                : "dflash2: head run_rows failed";
            return false;
        }
        return true;
    }

    if (B_eff > 1) {
        cudaMemcpyAsync(d_x_ + H, d_mask_x_, (size_t) (B_eff - 1) * (size_t) H * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream);
    }
    if (graphs_on_ && draft_graphs_.empty() && D1 > 0) {
        draft_graphs_.assign((size_t) n_stores_ * (size_t) D1 * (size_t) (n_layers_ + 1), nullptr);
    }

    for (int l = 0; l < n_layers_; ++l) {
        run_draft_part(sidx, l, emb, B_eff, n_draft > 0 ? n_draft : D1, stream, head_ok);
        const LayerWeights& L = layers_[(size_t) l];
        basalt::kernels::attn_qk_prepare(d_q_, d_k_, d_v_, L.q_norm, L.k_norm, eps_, rope_, d_pos_, B_eff,
                                         n_head_, n_kv_, d_qo_, st.dk[(size_t) l], st.dv[(size_t) l], 0, stream,
                                         head_dim_, false, ring_cap_, d_pos_);
        if (forked) {
            if (!flush_commit_tail(l + 1, commit_stream_, true, err) ||
                cudaStreamWaitEvent(stream, commit_ev_[(size_t) l], 0) != cudaSuccess) {
                if (err.empty()) err = "dflash2: stream wait for commit layer event failed";
                return false;
            }
        }
        {
            basalt::kernels::PdlScope pdl(true, true);
            basalt::kernels::gqa_window_attn(d_qo_, st.dk[(size_t) l], st.dv[(size_t) l], n_head_, n_kv_, head_dim_,
                                             0, B_eff, B_eff, sliding_window_, ring_cap_, d_attn_scratch_, ring_cap_,
                                             nullptr, stream, false, {}, is_causal_, (uint16_t*) d_act_,
                                             d_pos_, d_kv_start_);
        }
    }
    if (forked) {
        commit_pending_ = false;
        commit_next_l_ = 0;
    }

    if (n_draft <= 0) return true;

    run_draft_part(sidx, n_layers_, emb, B_eff, n_draft, stream, head_ok);
    if (!head_ok) {
        err = head_mode_ == Dflash2Head::Listed
            ? "dflash2: listed draft head kernel unavailable"
            : "dflash2: head run_rows failed";
        return false;
    }

    basalt::kernels::CandidateDraw draw;
    draw.temperature = temp;
    draw.seed = seed;
    draw.pos0 = pos + 1;
    basalt::kernels::candidate_path(d_lp_, basalt::kernels::kLogprobStride, selector_top_k_, d_sel_h_,
                                    d_pred_, d_succ_, selector_rank_, d_tok_, n_draft,
                                    d_out_ids_, d_out_probs_, draw, stream, d_pairs_);

    cudaMemcpyAsync(h_out_ids_, d_out_ids_, (size_t) n_draft * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_out_probs_, d_out_probs_, (size_t) n_draft * sizeof(float), cudaMemcpyDeviceToHost, stream);
    return true;
}

bool QfnDflash2::draft_wait(int max_drafts, int32_t* out_ids, float* out_probs, cudaStream_t stream, std::string& err) {
    const int n_draft = std::min(block_size_ - 1, max_drafts);
    if (n_draft <= 0) return true;
    if (stream == nullptr) stream = draft_stream_;
    const cudaError_t e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) {
        err = std::string("dflash2 draft sync: ") + cudaGetErrorString(e);
        return false;
    }
    std::memcpy(out_ids, h_out_ids_, (size_t) n_draft * sizeof(int32_t));
    std::memcpy(out_probs, h_out_probs_, (size_t) n_draft * sizeof(float));
    return true;
}

bool QfnDflash2::draft(int32_t anchor, int64_t pos, int max_drafts, int32_t* out_ids, float* out_probs,
                       cudaStream_t stream, std::string& err, float temp, uint64_t seed, int store) {
    return draft_launch(anchor, pos, max_drafts, stream, err, temp, seed, store) &&
           draft_wait(max_drafts, out_ids, out_probs, stream, err);
}

void QfnDflash2::draft_batch2_body(int s0, int s1, const NativeEmbed* emb, int n_draft, int b_rows,
                                   const basalt::kernels::CandidateDraw& draw0,
                                   const basalt::kernels::CandidateDraw& draw1,
                                   cudaStream_t stream, bool& head_ok) {
    namespace wg = basalt::kernels::wgemm;
    const int B = block_size_;
    const int D1 = B - 1;
    const int H = hidden_size_;
    const int FF = intermediate_size_;
    const int AQ = n_head_ * head_dim_;
    const int KV = n_kv_ * head_dim_;
    const int groups = H / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const int R = 2 * b_rows;      // <= 16
    const int D_tot = 2 * n_draft; // <= 14
    const int stores[2] = {s0, s1};

    for (int c = 0; c < 2; ++c) {
        float* xb = d_x_ + (size_t) c * (size_t) b_rows * (size_t) H;
        if (b_rows > 1) {
            cudaMemcpyAsync(xb + H, d_mask_x_, (size_t) (b_rows - 1) * (size_t) H * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream);
        }
        emb->gather_dev(d_btok_ + c * B, 1, xb, stream);
    }

    for (int l = 0; l < n_layers_; ++l) {
        const LayerWeights& L = layers_[(size_t) l];
        {
            basalt::kernels::PdlScope pdl(true, true);
            wg::norm_pack(d_x_, L.attn_norm, eps_, H, R, d_act_, d_xn_, stream);
            {
                wg::Call call;
                call.fmt = wg::Format::Q8;
                call.K = H;
                call.n = 1;
                call.m[0] = {L.attn_conv, dyn_rows, nullptr, d_dyn_, dyn_rows};
                wg::gemm(call, d_act_, R, wg_ws_, stream);
            }
            for (int c = 0; c < 2; ++c) {
                basalt::kernels::dyn_conv2_bf16(d_xn_ + (size_t) c * (size_t) b_rows * (size_t) H,
                                                d_dyn_ + (size_t) c * (size_t) b_rows * (size_t) dyn_rows,
                                                dyn_rows, L.attn_conv_base,
                                                static_cast<uint16_t*>(d_act_) + (size_t) c * (size_t) b_rows * (size_t) H,
                                                b_rows, H, conv_group_, stream);
            }
            {
                wg::Call call;
                call.fmt = wg::Format::Q8;
                call.K = H;
                call.n = 3;
                call.m[0] = {L.attn_q, AQ, nullptr, d_q_, AQ};
                call.m[1] = {L.attn_k, KV, nullptr, d_k_, KV};
                call.m[2] = {L.attn_v, KV, nullptr, d_v_, KV};
                wg::gemm(call, d_act_, R, wg_ws_, stream);
            }
        }
        for (int c = 0; c < 2; ++c) {
            StoreState& st = stores_[(size_t) stores[c]];
            int32_t* pos_c = d_bpos_ + c * 3 * B;
            basalt::kernels::attn_qk_prepare(d_q_ + (size_t) c * (size_t) b_rows * (size_t) AQ,
                                             d_k_ + (size_t) c * (size_t) b_rows * (size_t) KV,
                                             d_v_ + (size_t) c * (size_t) b_rows * (size_t) KV,
                                             L.q_norm, L.k_norm, eps_, rope_, pos_c, b_rows,
                                             n_head_, n_kv_,
                                             d_qo_ + (size_t) c * (size_t) b_rows * (size_t) AQ,
                                             st.dk[(size_t) l], st.dv[(size_t) l], 0, stream,
                                             head_dim_, false, ring_cap_, pos_c);
            basalt::kernels::PdlScope pdl(true, true);
            basalt::kernels::gqa_window_attn(d_qo_ + (size_t) c * (size_t) b_rows * (size_t) AQ,
                                             st.dk[(size_t) l], st.dv[(size_t) l], n_head_, n_kv_, head_dim_,
                                             0, b_rows, b_rows, sliding_window_, ring_cap_, d_attn_scratch_, ring_cap_,
                                             nullptr, stream, false, {}, is_causal_,
                                             static_cast<uint16_t*>(d_act_) + (size_t) c * (size_t) b_rows * (size_t) AQ,
                                             pos_c, d_bkv_start_ + c);
        }
        {
            basalt::kernels::PdlScope pdl(true, true);
            {
                wg::Call call;
                call.fmt = wg::Format::Q8;
                call.K = AQ;
                call.n = 1;
                call.m[0] = {L.attn_output, H, nullptr, d_tmp_, H};
                wg::gemm(call, d_act_, R, wg_ws_, stream);
            }
            for (int c = 0; c < 2; ++c) {
                basalt::kernels::dyn_conv2_add(d_tmp_ + (size_t) c * (size_t) b_rows * (size_t) H,
                                               d_dyn_ + (size_t) c * (size_t) b_rows * (size_t) dyn_rows + 2 * groups,
                                               dyn_rows, L.attn_conv_base + 2 * H,
                                               d_x_ + (size_t) c * (size_t) b_rows * (size_t) H,
                                               b_rows, H, conv_group_, stream);
            }
            wg::norm_pack(d_x_, L.ffn_norm, eps_, H, R, d_act_, d_xn_, stream);
            {
                wg::Call call;
                call.fmt = wg::Format::Q8;
                call.K = H;
                call.n = 1;
                call.m[0] = {L.ffn_conv, dyn_rows, nullptr, d_dyn_, dyn_rows};
                wg::gemm(call, d_act_, R, wg_ws_, stream);
            }
            for (int c = 0; c < 2; ++c) {
                basalt::kernels::dyn_conv2_bf16(d_xn_ + (size_t) c * (size_t) b_rows * (size_t) H,
                                                d_dyn_ + (size_t) c * (size_t) b_rows * (size_t) dyn_rows,
                                                dyn_rows, L.ffn_conv_base,
                                                static_cast<uint16_t*>(d_act_) + (size_t) c * (size_t) b_rows * (size_t) H,
                                                b_rows, H, conv_group_, stream);
            }
            {
                wg::Call call;
                call.fmt = wg::Format::Q8;
                call.K = H;
                call.n = 2;
                call.m[0] = {L.ffn_gate, FF, nullptr, d_gate_, FF};
                call.m[1] = {L.ffn_up, FF, nullptr, d_up_, FF};
                wg::gemm(call, d_act_, R, wg_ws_, stream);
            }
            basalt::kernels::swiglu_bf16(d_gate_, d_up_, d_act_, R, FF, FF, stream);
            {
                wg::Call call;
                call.fmt = wg::Format::Q8;
                call.K = FF;
                call.n = 1;
                call.m[0] = {L.ffn_down, H, nullptr, d_tmp_, H};
                wg::gemm(call, d_act_, R, wg_ws_, stream);
            }
            for (int c = 0; c < 2; ++c) {
                basalt::kernels::dyn_conv2_add(d_tmp_ + (size_t) c * (size_t) b_rows * (size_t) H,
                                               d_dyn_ + (size_t) c * (size_t) b_rows * (size_t) dyn_rows + 2 * groups,
                                               dyn_rows, L.ffn_conv_base + 2 * H,
                                               d_x_ + (size_t) c * (size_t) b_rows * (size_t) H,
                                               b_rows, H, conv_group_, stream);
            }
        }
    }

    // Draft head across both slots' draft rows [1..n_draft] (2 * n_draft <= 14 rows).
    const size_t xq_row_bytes = basalt::kernels::native_q8_1_bytes(H, 1);
    const int vocab_stride = head_mode_ == Dflash2Head::Listed ? n_scored_ : n_vocab_;
    head_ok = true;
    {
        basalt::kernels::PdlScope pdl(true, true);
        for (int c = 0; c < 2; ++c) {
            wg::norm_pack(d_x_ + ((size_t) c * (size_t) b_rows + 1) * (size_t) H, norm_, eps_, H, n_draft,
                          static_cast<uint16_t*>(d_act_) + (size_t) c * (size_t) n_draft * (size_t) H,
                          d_xn_ + (size_t) c * (size_t) n_draft * (size_t) H, stream);
        }
        if (head_mode_ == Dflash2Head::Listed) {
            if (head_->i8p() != nullptr) {
                for (int c = 0; c < 2 && head_ok; ++c) {
                    const StoreState& st = stores_[(size_t) stores[c]];
                    float* log_c = d_logits_ + (size_t) c * (size_t) n_draft * (size_t) n_scored_;
                    // Reuse constant d_head_xq_ as the w8a8 plane key across both slots (sequential on stream).
                    basalt::kernels::w8a8_quantize(d_xn_ + (size_t) c * (size_t) n_draft * (size_t) H, d_head_xq_, H,
                                                   n_draft, stream);
                    basalt::kernels::i8p_head_rows(head_->i8p(), H, n_vocab_, st.d_row_ids, n_scored_, d_head_xq_,
                                                   n_draft, log_c, stream);
                    for (int t = 0; t < n_draft; ++t)
                        basalt::kernels::q5k_head_mask_unmapped(
                            log_c + (size_t) t * (size_t) n_scored_ + (size_t) n_base_, st.d_row_ids + n_base_,
                            (int) Dflash2CtxRows::kRows, stream);
                }
            } else {
                basalt::kernels::native_quantize_q8_1(d_xn_, d_head_xq_, H, D_tot, stream);
                for (int c = 0; c < 2 && head_ok; ++c) {
                    const StoreState& st = stores_[(size_t) stores[c]];
                    const void* xq_c = static_cast<const uint8_t*>(d_head_xq_) + (size_t) c * (size_t) n_draft * xq_row_bytes;
                    float* log_c = d_logits_ + (size_t) c * (size_t) n_draft * (size_t) n_scored_;
                    if (head_->type() == 14) {
                        head_ok = basalt::kernels::q6k_head_mmvq_rows_multi(head_->weights(), st.d_row_ids, xq_c,
                                                                            log_c, H, n_scored_, n_draft, stream);
                    } else {
                        head_ok = head_->planes()
                            ? basalt::kernels::q80p_mmvq_rows_multi(head_->weights(), st.d_row_ids, xq_c,
                                                                    log_c, H, n_scored_, n_draft, stream)
                            : basalt::kernels::native_q8_0_mmvq_rows(head_->weights(), st.d_row_ids, xq_c,
                                                                     log_c, H, n_scored_, n_draft, stream);
                    }
                }
            }
        } else {
            for (int c = 0; c < 2 && head_ok; ++c) {
                std::string ignored;
                void* xq_c = head_->i8p() != nullptr
                                 ? d_head_xq_
                                 : static_cast<uint8_t*>(d_head_xq_) + (size_t) c * (size_t) n_draft * xq_row_bytes;
                float* log_c = d_logits_ + (size_t) c * (size_t) n_draft * (size_t) n_vocab_;
                head_ok = head_->run_rows_approx(d_xn_ + (size_t) c * (size_t) n_draft * (size_t) H,
                                                 n_draft, xq_c, d_vhead_scratch_, log_c, stream, ignored);
            }
        }
        if (!head_ok) return;
        {
            wg::Call call;
            call.fmt = wg::Format::Bf16;
            call.K = H;
            call.n = 1;
            call.m[0] = {(const uint8_t*) sel_hidden_, selector_rank_, nullptr, d_sel_h_, selector_rank_};
            wg::gemm(call, d_act_, D_tot, wg_ws_, stream);
        }
        const basalt::kernels::CandidateDraw draws[2] = {draw0, draw1};
        for (int c = 0; c < 2; ++c) {
            const StoreState& st = stores_[(size_t) stores[c]];
            float* log_c = d_logits_ + (size_t) c * (size_t) n_draft * (size_t) vocab_stride;
            float* lp_c = d_lp_ + (size_t) c * (size_t) n_draft * (size_t) basalt::kernels::kLogprobStride;
            float* sel_c = d_sel_h_ + (size_t) c * (size_t) n_draft * (size_t) selector_rank_;
            basalt::kernels::row_logprobs(log_c, n_draft, vocab_stride,
                                          d_btok_ + c * B + 1, selector_top_k_, lp_c, d_lp_scratch_, stream,
                                          head_mode_ == Dflash2Head::Listed ? st.d_row_ids : nullptr);
            basalt::kernels::candidate_path(lp_c, basalt::kernels::kLogprobStride, selector_top_k_, sel_c,
                                            d_pred_, d_succ_, selector_rank_, d_btok_ + c * B, n_draft,
                                            d_out_ids_ + c * D1, d_out_probs_ + c * D1, draws[c], stream, d_pairs_);
        }
    }
    cudaMemcpyAsync(h_out_ids_, d_out_ids_, (size_t) (2 * D1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_out_probs_, d_out_probs_, (size_t) (2 * D1) * sizeof(float), cudaMemcpyDeviceToHost, stream);
}

bool QfnDflash2::run_batch2_greedy(int s0, int s1, const NativeEmbed* emb, int n_draft, int b_rows,
                                   cudaStream_t stream, bool& head_ok) {
    const int D1 = block_size_ - 1;
    const basalt::kernels::CandidateDraw greedy_draw{};
    const int pair_idx = (s0 == 0 && s1 == 1) ? 0 : (s0 == 1 && s1 == 0) ? 1 : -1;
    const uint32_t wbit = (pair_idx >= 0 && n_draft >= 1 && n_draft <= 15)
                              ? (1u << (pair_idx * 16 + n_draft))
                              : 0u;
    if (graphs_on_ && pair_idx >= 0 && D1 > 0 && n_draft >= 1 && n_draft <= D1 && (batch2_warm_mask_ & wbit) != 0u) {
        if (batch2_draft_graphs_.empty()) batch2_draft_graphs_.assign((size_t) (2 * D1), nullptr);
        cudaGraphExec_t& g = batch2_draft_graphs_[(size_t) (pair_idx * D1 + (n_draft - 1))];
        if (!g && !defer_prefill_commit_) {
            cudaGraph_t graph = nullptr;
            bool ok = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess;
            if (ok) {
                draft_batch2_body(s0, s1, emb, n_draft, b_rows, greedy_draw, greedy_draw, stream, head_ok);
                ok = head_ok && cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
                     cudaGraphInstantiateWithFlags(&g, graph, 0) == cudaSuccess;
            }
            if (graph) cudaGraphDestroy(graph);
            if (!ok) {
                (void) cudaGetLastError();
                if (g) cudaGraphExecDestroy(g);
                g = nullptr;
                graphs_on_ = false;
                basalt::log::warn("basalt dflash2", "dual-slot drafter graph failed to capture; falling back to direct launches");
            }
        }
        if (g) {
            if (cudaGraphLaunch(g, stream) == cudaSuccess) return true;
            (void) cudaGetLastError();
            graphs_on_ = false;
        }
    }
    draft_batch2_body(s0, s1, emb, n_draft, b_rows, greedy_draw, greedy_draw, stream, head_ok);
    if (head_ok && wbit != 0u) batch2_warm_mask_ |= wbit;
    return head_ok;
}

bool QfnDflash2::draft_batch_launch(const int* stores, const int32_t* anchors, const int64_t* pos,
                                    const int* max_drafts, int count, cudaStream_t stream, std::string& err,
                                    const float* temps, const uint64_t* seeds) {
    batch_count_ = 0;
    if (!loaded_) {
        err = "dflash2: not loaded";
        return false;
    }
    if (stream == nullptr) stream = draft_stream_;
    if (stream == nullptr) {
        err = "dflash2: missing non-null CUDA stream";
        return false;
    }
    if (count <= 0) return true;
    if (count > max_batch_draft_ || count > kMaxBatchSlots) {
        err = "dflash2: draft_batch count exceeds max_batch_draft";
        return false;
    }
    const int B = block_size_;
    const int D1 = std::max(0, B - 1);
    if (count == 1) {
        const int s0 = stores ? stores[0] : main_store_;
        const int nd = std::clamp(max_drafts ? max_drafts[0] : D1, 0, D1);
        const float t0 = temps ? temps[0] : 0.0f;
        const uint64_t sd0 = seeds ? seeds[0] : 0;
        if (!draft_launch(anchors[0], pos[0], nd, stream, err, t0, sd0, s0)) return false;
        batch_count_ = 1;
        batch_n_draft_[0] = nd;
        batch_out_off_[0] = 0;
        return true;
    }

    // count == 2: dual-slot batched 16-row forward pass.
    const NativeEmbed* emb = native_embed();
    if (!emb) {
        err = "dflash2: native_embed is null";
        return false;
    }
    const int s0 = resolve_store(stores[0]);
    const int s1 = resolve_store(stores[1]);
    if (s0 == s1) {
        err = "dflash2: draft_batch requires distinct slot stores";
        return false;
    }
    const int n0 = std::clamp(max_drafts ? max_drafts[0] : D1, 0, D1);
    const int n1 = std::clamp(max_drafts ? max_drafts[1] : D1, 0, D1);
    const int n_draft = std::max(n0, n1);
    batch_count_ = 2;
    batch_n_draft_[0] = n0;
    batch_n_draft_[1] = n1;
    batch_out_off_[0] = 0;
    batch_out_off_[1] = D1;
    if (n_draft <= 0) return true;

    const int B_eff = is_causal_ ? (1 + n_draft) : B;
    if (!mask_x_set_) {
        for (int i = 1; i < B; ++i) h_tok_[i] = mask_token_id_;
        cudaMemcpyAsync(d_tok_ + 1, h_tok_ + 1, (size_t) D1 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        emb->gather_dev(d_tok_ + 1, D1, d_mask_x_, stream);
        mask_x_set_ = true;
    }

    if (!join_commit(stream, err)) return false;

    const int s_pair[2] = {s0, s1};
    for (int c = 0; c < 2; ++c) {
        StoreState& st = stores_[(size_t) s_pair[c]];
        fill_pos3(h_bpos_ + c * 3 * B, B_eff, pos[c]);
        h_bkv_start_[c] = (int32_t) st.kv_start;
        h_btok_[c * B] = anchors[c];
        for (int i = 1; i < B; ++i) h_btok_[c * B + i] = mask_token_id_;
        if (head_mode_ == Dflash2Head::Listed) upload_ctx_rows(st, anchors[c], stream);
    }
    const size_t upload_ints = (size_t) (2 * (3 * B + 1 + B));
    cudaMemcpyAsync(d_bpos_, h_bpos_, upload_ints * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    ++draft_rounds_;
    const float t0 = temps ? temps[0] : 0.0f;
    const float t1 = temps ? temps[1] : 0.0f;
    bool head_ok = true;
    if (t0 <= 0.0f && t1 <= 0.0f) {
        if (!run_batch2_greedy(s0, s1, emb, n_draft, B_eff, stream, head_ok) || !head_ok) {
            err = head_mode_ == Dflash2Head::Listed
                ? "dflash2: listed draft head kernel unavailable"
                : "dflash2: head run_rows failed";
            return false;
        }
        return true;
    }

    basalt::kernels::CandidateDraw draw0{}, draw1{};
    draw0.temperature = t0;
    draw0.seed = seeds ? seeds[0] : 0;
    draw0.pos0 = pos[0] + 1;
    draw1.temperature = t1;
    draw1.seed = seeds ? seeds[1] : 0;
    draw1.pos0 = pos[1] + 1;
    draft_batch2_body(s0, s1, emb, n_draft, B_eff, draw0, draw1, stream, head_ok);
    if (!head_ok) {
        err = head_mode_ == Dflash2Head::Listed
            ? "dflash2: listed draft head kernel unavailable"
            : "dflash2: head run_rows failed";
        return false;
    }
    return true;
}

bool QfnDflash2::draft_batch_wait(int32_t* out_ids, float* out_probs, int out_stride,
                                  cudaStream_t stream, std::string& err) {
    if (batch_count_ <= 0) return true;
    if (stream == nullptr) stream = draft_stream_;
    bool any = false;
    for (int i = 0; i < batch_count_; ++i) any = any || batch_n_draft_[i] > 0;
    if (any) {
        const cudaError_t e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) {
            err = std::string("dflash2 draft_batch sync: ") + cudaGetErrorString(e);
            batch_count_ = 0;
            return false;
        }
    }
    for (int i = 0; i < batch_count_; ++i) {
        const int n = std::min(batch_n_draft_[i], out_stride);
        if (n > 0) {
            std::memcpy(out_ids + (size_t) i * (size_t) out_stride,
                        h_out_ids_ + batch_out_off_[i], (size_t) n * sizeof(int32_t));
            std::memcpy(out_probs + (size_t) i * (size_t) out_stride,
                        h_out_probs_ + batch_out_off_[i], (size_t) n * sizeof(float));
        }
    }
    batch_count_ = 0;
    return true;
}

bool QfnDflash2::draft_batch(const int* stores, const int32_t* anchors, const int64_t* pos, const int* max_drafts,
                             int count, int32_t* out_ids, float* out_probs, int out_stride,
                             cudaStream_t stream, std::string& err,
                             const float* temps, const uint64_t* seeds) {
    return draft_batch_launch(stores, anchors, pos, max_drafts, count, stream, err, temps, seeds) &&
           draft_batch_wait(out_ids, out_probs, out_stride, stream, err);
}

}  // namespace basalt::core
