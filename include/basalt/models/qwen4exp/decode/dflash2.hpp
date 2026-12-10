#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// Segment descriptor for multi-slot DFlash2 KV commit from a batched verify window.
struct Dflash2CommitSeg {
    int store = 0;      ///< target store index (0 .. n_stores - 1)
    int row0 = 0;       ///< first row in verify_tap_[0..4]
    int kept = 0;       ///< accepted row count (1 .. block_size)
    int64_t pos0 = 0;   ///< starting sequence position of row0
};

/// Block-diffusion drafter (DFlash2) for qwen4exp: 5 causal sliding-window layers (window=2048, block=8),
/// tapping 5 target layers' post-HC-attention mixed residuals and proposing 7 parallel tokens per step.
/// Supports both single-stream (`n_slots = 0`, 1 store) and dual-slot concurrent batching (`n_slots <= 2`,
/// `n_slots + 1` isolated stores where `main_store() == n_slots` isolates overlapped prefill from active slots).
class QfnDflash2 {
public:
    static constexpr int kMaxTargets = 8;
    static constexpr int kRingExtra = 16;
    static constexpr int kMaxBatchSlots = 2;

    QfnDflash2() = default;
    ~QfnDflash2();
    QfnDflash2(const QfnDflash2&) = delete;
    QfnDflash2& operator=(const QfnDflash2&) = delete;

    static bool present(const ModelFile& mf);
    static bool plan_bytes(const ModelFile& mf, const ModelGeometry& g, int max_verify_S,
                           uint64_t& out_bytes, std::string& err, int n_slots = 0);

    bool load(const ModelFile& mf, const ModelGeometry& g, const NativeHead* head,
              int max_verify_S, LoadPlan& reads, std::string& err, int n_slots = 0);
    bool finish(std::string& err);

    /// Store topology: when `n_slots > 0`, stores `[0, n_slots)` belong to batch slots and `main_store() == n_slots`
    /// belongs to the main/prefill request sequence (mirroring `MtpDrafter::main_store()`).
    int n_stores() const { return n_stores_; }
    int main_store() const { return main_store_; }
    int max_batch_draft() const { return max_batch_draft_; }
    /// Dedicated non-blocking CUDA stream owned by QfnDflash2 for batch drafting (disjoint from main_stream/Prefill).
    cudaStream_t draft_stream() const { return draft_stream_; }

    /// Copy valid sliding-window KV tail up to `upto` and dynamic draft-vocab context ring between stores.
    bool copy_store(int from_store, int to_store, int64_t upto, std::string& err);

    /// Note prompt/generated tokens into a store's listed-head context ring (`store < 0` -> `main_store()`).
    void note_prompt(const int32_t* ids, int64_t n, int store = -1);
    void note_prompt(const int64_t* ids, int64_t n, int store = -1);
    void note_tokens(const int32_t* ids, int64_t n, int store = -1);

    bool loaded() const { return loaded_; }
    int block_size() const { return block_size_; }
    int max_drafts() const { return std::max(0, block_size_ - 1); }
    int sliding_window() const { return sliding_window_; }
    int max_verify_S() const { return max_verify_S_; }
    int tap_slot(int layer) const;

    /// Device pointer [max_verify_S][hidden_size] written by Verifier on tapped layers.
    float* verify_tap_ptr(int slot);

    /// Commit `n_accepted` tapped rows from verify_tap_ptr(0..4) into `store`'s KV (`store < 0` -> `main_store()`).
    bool commit_verify(int n_accepted, int64_t pos0, cudaStream_t stream, std::string& err, int store = -1);
    /// Start committing all `n_window` tapped rows on `commit_stream_` once `after_taps` fires (solo decode only).
    bool commit_verify_early(cudaEvent_t after_taps, int n_window, int64_t pos0, std::string& err, int store = -1);
    void finish_early_commit(int n_accepted, int64_t pos0, int store = -1);
    /// Multi-segment batched KV commit across 1..kMaxBatchSlots active batch segments on `commit_stream_`.
    /// When `after_stream` is null (caller already synchronized the verify window), starts immediately beside slot commit.
    bool commit_verify_segs(const Dflash2CommitSeg* segs, int n_seg, cudaStream_t after_stream, std::string& err);
    bool sync_commit(cudaStream_t stream, std::string& err) { return join_commit(stream, err); }

    /// Tap BF16 mixed residuals during batched prefill, keeping only [max(0, prompt_end - sliding_window), prompt_end).
    bool prefill_tap_bf16(int slot, const uint16_t* mixed_bf, int64_t T, int64_t p0, int64_t prompt_end,
                          cudaStream_t stream, std::string& err);

    /// Commit the overlapping tail of prefill chunk [p0, p0 + T) into `main_store()`'s DFlash2 KV.
    bool commit_prefill(int64_t p0, int64_t T, int64_t prompt_end, cudaStream_t stream, std::string& err);

    /// Defer `commit_prefill` from the background prefill worker thread onto the main thread (`on_chunk`) while
    /// overlapped batch decode windows (`ov_active`) are running concurrently on `commit_stream_` / `ver.stream()`.
    void set_defer_prefill_commit(bool on) {
        defer_prefill_commit_ = on;
        if (!on) deferred_prefill_pending_ = false;
    }
    bool defer_prefill_commit() const { return defer_prefill_commit_; }
    void note_deferred_prefill(int64_t p0, int64_t T, int64_t prompt_end);
    bool flush_deferred_prefill(cudaStream_t stream, std::string& err);

    /// Run 5-layer causal block-diffusion drafting from `anchor` at `pos` on `store` (`< 0` -> `main_store()`).
    bool draft(int32_t anchor, int64_t pos, int max_drafts, int32_t* out_ids, float* out_probs,
               cudaStream_t stream, std::string& err, float temp = 0.0f, uint64_t seed = 0, int store = -1);

    /// Split draft into async GPU launch + wait so caller can overlap host emit/commit/adapt with GPU drafting.
    bool draft_launch(int32_t anchor, int64_t pos, int max_drafts, cudaStream_t stream, std::string& err,
                      float temp = 0.0f, uint64_t seed = 0, int store = -1);
    bool draft_wait(int max_drafts, int32_t* out_ids, float* out_probs, cudaStream_t stream, std::string& err);

    /// Multi-slot batched 5-layer drafting (`count` in `1 .. kMaxBatchSlots`):
    /// - `count == 1`: delegates to single-slot `draft_launch` on `stores[0]`.
    /// - `count == 2`: packs both slots' causal blocks (`2 * B_eff <= 16` rows) into one Tensor Core `wgemm` pass per
    ///   projection while isolating each slot's causal `dyn_conv2`, KV ring, and dynamic context vocabulary.
    /// `out_ids` / `out_probs` hold `count * out_stride` elements (`out_stride >= max_drafts[i]`).
    bool draft_batch_launch(const int* stores, const int32_t* anchors, const int64_t* pos, const int* max_drafts,
                            int count, cudaStream_t stream, std::string& err,
                            const float* temps = nullptr, const uint64_t* seeds = nullptr);
    bool draft_batch_wait(int32_t* out_ids, float* out_probs, int out_stride, cudaStream_t stream, std::string& err);
    bool draft_batch(const int* stores, const int32_t* anchors, const int64_t* pos, const int* max_drafts,
                     int count, int32_t* out_ids, float* out_probs, int out_stride,
                     cudaStream_t stream, std::string& err,
                     const float* temps = nullptr, const uint64_t* seeds = nullptr);

    void invalidate(int store = -1);
    void invalidate_all();
    void reset(int64_t resume_pos = 0, int store = -1);

    bool store_kv_valid(int store = -1) const;
    int64_t store_kv_pos(int store = -1) const;
    int64_t store_kv_start(int store = -1) const;

    uint64_t vram_bytes() const { return vram_bytes_; }
    uint64_t host_pinned_bytes() const { return host_bytes_; }

private:
    struct LayerWeights {
        uint8_t* attn_q = nullptr;
        uint8_t* attn_k = nullptr;
        uint8_t* attn_v = nullptr;
        uint8_t* attn_output = nullptr;
        uint8_t* ffn_gate = nullptr;
        uint8_t* ffn_up = nullptr;
        uint8_t* ffn_down = nullptr;
        uint8_t* attn_conv = nullptr;
        uint8_t* ffn_conv = nullptr;
        float* attn_norm = nullptr;
        float* ffn_norm = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        float* attn_conv_base = nullptr;
        float* ffn_conv_base = nullptr;
    };

    struct StoreState {
        std::vector<uint16_t*> dk;
        std::vector<uint16_t*> dv;
        int32_t* d_row_ids = nullptr;
        int32_t* ctx_stage = nullptr;
        cudaEvent_t ctx_ev = nullptr;
        Dflash2CtxRows ctx_rows;
        bool kv_valid = false;
        int64_t kv_pos = 0;
        int64_t kv_start = 0;
    };

    int resolve_store(int store) const {
        const int s = store < 0 ? main_store_ : store;
        return (s >= 0 && s < n_stores_) ? s : main_store_;
    }

    void release();
    void* dev_alloc(size_t bytes, std::string& err);
    bool prewarm_commit(std::string& err);
    void upload_ctx_rows(StoreState& st, int32_t anchor, cudaStream_t stream);
    bool flush_ctx_rows_sync(StoreState& st, cudaStream_t stream);
    bool commit_kv_from_acc(int store, int n, int64_t pos0, cudaStream_t stream, std::string& err, int64_t host_pos_off = 0);
    bool flush_commit_tail(int upto, cudaStream_t cstream, bool record_ev, std::string& err);
    bool join_commit(cudaStream_t stream, std::string& err);
    void draft_pre_attn(int l, int b_rows, cudaStream_t stream);
    void draft_post_attn(int l, int b_rows, cudaStream_t stream);
    void draft_head(int store, int n_draft, cudaStream_t stream, bool& head_ok);
    void draft_part(int store, int k, const NativeEmbed* emb, int b_rows, int n_draft, cudaStream_t stream, bool& head_ok);
    void run_draft_part(int store, int k, const NativeEmbed* emb, int b_rows, int n_draft, cudaStream_t stream, bool& head_ok);
    void draft_full_greedy(int store, const NativeEmbed* emb, int n_draft, int b_rows, cudaStream_t stream, bool& head_ok);
    bool run_full_draft_greedy(int store, const NativeEmbed* emb, int n_draft, int b_rows, cudaStream_t stream, bool& head_ok);
    void draft_batch2_body(int s0, int s1, const NativeEmbed* emb, int n_draft, int b_rows,
                           const basalt::kernels::CandidateDraw& draw0, const basalt::kernels::CandidateDraw& draw1,
                           cudaStream_t stream, bool& head_ok);
    bool run_batch2_greedy(int s0, int s1, const NativeEmbed* emb, int n_draft, int b_rows, cudaStream_t stream, bool& head_ok);

    bool loaded_ = false;
    const NativeHead* head_ = nullptr;
    int n_layers_ = 0;
    int hidden_size_ = 0;
    int intermediate_size_ = 0;
    int n_head_ = 0;
    int n_kv_ = 0;
    int head_dim_ = 0;
    int sliding_window_ = 2048;
    int ring_cap_ = 2064;
    int block_size_ = 8;
    bool is_causal_ = true;
    float rope_theta_ = 10000000.0f;
    float eps_ = 1e-6f;
    int32_t mask_token_id_ = 248077;
    int conv_group_ = 16;
    int selector_rank_ = 256;
    int selector_top_k_ = 16;
    int n_vocab_ = 0;
    int max_verify_S_ = 8;
    int n_slots_ = 0;
    int n_stores_ = 1;
    int main_store_ = 0;
    int max_batch_draft_ = 1;

    std::vector<int> target_layers_;
    std::vector<int> tap_layers_;
    basalt::kernels::RopeSpec rope_;

    std::vector<uint8_t*> fc_;
    float* hidden_norm_ = nullptr;
    float* norm_ = nullptr;
    uint16_t* sel_hidden_ = nullptr;
    uint16_t* pred_host_ = nullptr;
    uint16_t* succ_host_ = nullptr;
    const uint16_t* d_pred_ = nullptr;
    const uint16_t* d_succ_ = nullptr;
    std::vector<LayerWeights> layers_;

    struct PendingQ8 {
        void* ptr = nullptr;
        int64_t rows = 0;
        int64_t cols = 0;
    };
    std::vector<PendingQ8> pending_q8_;

    std::vector<StoreState> stores_;
    std::vector<float*> verify_tap_;
    std::vector<uint16_t*> prefill_tap_;

    void* d_act_ = nullptr;
    float* d_acc_ = nullptr;
    float* d_x_ = nullptr;
    float* d_xn_ = nullptr;
    float* d_tmp_ = nullptr;
    float* d_dyn_ = nullptr;
    float* d_q_ = nullptr;
    float* d_qo_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_up_ = nullptr;
    float* d_attn_scratch_ = nullptr;
    void* d_head_xq_ = nullptr;
    void* d_vhead_scratch_ = nullptr;
    float* d_logits_ = nullptr;
    float* d_sel_h_ = nullptr;
    float* d_lp_ = nullptr;
    float* d_lp_scratch_ = nullptr;
    int32_t* d_tok_ = nullptr;
    int32_t* d_pos_ = nullptr;
    int32_t* d_kv_start_ = nullptr;
    int32_t* d_bpos_ = nullptr;
    int32_t* d_bkv_start_ = nullptr;
    int32_t* d_btok_ = nullptr;
    int32_t* d_out_ids_ = nullptr;
    float* d_out_probs_ = nullptr;
    float* d_mask_x_ = nullptr;
    bool mask_x_set_ = false;
    float* d_pairs_ = nullptr;

    // Dedicated overlapped commit & batch-draft streams + disjoint scratch (#1490).
    cudaStream_t commit_stream_ = nullptr;
    cudaStream_t draft_stream_ = nullptr;
    cudaEvent_t commit_start_ev_ = nullptr;
    cudaEvent_t commit_done_ev_ = nullptr;
    std::vector<cudaEvent_t> commit_ev_;
    void* d_c_act_ = nullptr;
    float* d_c_xn_ = nullptr;
    float* d_c_k_ = nullptr;
    float* d_c_v_ = nullptr;
    int32_t* d_c_pos_ = nullptr;
    int32_t* h_c_pos_ = nullptr;
    basalt::kernels::wgemm::Workspace c_wg_ws_;
    bool commit_pending_ = false;
    int commit_store_ = 0;
    int commit_n_ = 0;
    int64_t commit_pos0_ = 0;
    int commit_next_l_ = 0;

    // Deferred prefill commit state for overlapped background prompt read (`ov_active`).
    bool defer_prefill_commit_ = false;
    bool deferred_prefill_pending_ = false;
    int64_t deferred_p0_ = 0;
    int64_t deferred_T_ = 0;
    int64_t deferred_prompt_end_ = 0;

    // Pending batch draft metadata for draft_batch_launch / draft_batch_wait.
    int batch_count_ = 0;
    int batch_n_draft_[kMaxBatchSlots] = {};
    int batch_out_off_[kMaxBatchSlots] = {};

    // Monolithic end-to-end + multi-width fallback CUDA graphs per store (#1488) + dual-slot batch2 graphs.
    std::vector<cudaGraphExec_t> full_draft_graphs_;
    std::vector<cudaGraphExec_t> draft_graphs_;
    std::vector<cudaGraphExec_t> batch2_draft_graphs_;
    bool graphs_on_ = true;
    int64_t draft_rounds_ = 0;
    std::vector<uint32_t> head_warm_mask_;
    uint32_t batch2_warm_mask_ = 0;

    // Unified resident pinned host I/O slices for commit_kv_from_acc, single-slot draft, and dual-slot draft_batch.
    void* host_io_ = nullptr;
    int32_t* h_commit_pos_ = nullptr;
    int32_t* h_draft_pos_ = nullptr;
    int32_t* h_tok_ = nullptr;
    int32_t* h_bpos_ = nullptr;
    int32_t* h_bkv_start_ = nullptr;
    int32_t* h_btok_ = nullptr;
    int32_t* h_out_ids_ = nullptr;
    float* h_out_probs_ = nullptr;

    // Listed draft-vocabulary head (#1423): shared base list + per-store 1,024-entry dynamic context ring.
    Dflash2Head head_mode_ = Dflash2Head::Whole;
    int n_base_ = 0;
    int n_scored_ = 0;
    std::vector<int32_t> base_ids_;

    basalt::kernels::wgemm::Workspace wg_ws_;
    std::vector<void*> owned_dev_;
    uint64_t vram_bytes_ = 0;
    uint64_t host_bytes_ = 0;
};

}  // namespace basalt::core
