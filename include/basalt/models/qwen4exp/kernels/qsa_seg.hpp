// include/basalt/models/qwen4exp/kernels/qsa_seg.hpp - the QSA decode chain over SEGMENTS.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"

#include <cstdint>

#ifdef __CUDACC__
#define QSA_SEG_HD __host__ __device__
#else
#define QSA_SEG_HD
#endif

namespace basalt::kernels {

struct QsaSegSlot {
    uint16_t *k_pool = nullptr, *v_pool = nullptr;   ///< FP16 pools, or null
    int8_t *k_q = nullptr, *v_q = nullptr;            ///< INT8 codes
    uint16_t *k_scale = nullptr, *v_scale = nullptr;
    int32_t* page_table = nullptr;
    KvHostPools host;                                 ///< the host copy; all null when resident
    KvStreamMap map;                                  ///< a streamed slot's residency map; null `ctl` when resident
    float *tail = nullptr, *dead = nullptr, *pooled = nullptr;
    float* tail_snap = nullptr;                       ///< ((idx_block - 1) * idx_dim) floats: the tail before the window
    int32_t* block_pos = nullptr;
    int32_t max_cells = 0, idx_fp8 = 0;
    uint8_t *k_q4 = nullptr, *v_q4 = nullptr;         ///< NVFP4/Q4_0 pools (144 B/head); host copies travel in `host`
    bool nvfp4 = false;                               ///< true: `k_q4` / `v_q4` hold unrotated `row_nvfp4_256`
    KvFormat format = kKvAuto;                        ///< explicit KV storage format

    QSA_SEG_HD QsaAttnPools pools() const {
        QsaAttnPools p;
        p.k_pool = k_pool; p.v_pool = v_pool; p.k_q = k_q; p.v_q = v_q; p.k_scale = k_scale; p.v_scale = v_scale;
        p.k_q4 = k_q4; p.v_q4 = v_q4; p.nvfp4 = nvfp4;
        p.page_table = page_table;
        p.format = format;
        return p;
    }

    QSA_SEG_HD int kv_fmt() const {
        if (format != kKvAuto) return format;
        if (k_q4 != nullptr) return nvfp4 ? kKvNvfp4 : kKvQ4;
        if (k_q != nullptr && v_q4 != nullptr) return kKvHybrid;
        if (k_q != nullptr) return kKvInt8;
        return kKvF16;
    }
};

struct QsaSeg {
    int32_t slot = 0;    ///< index into the layer's QsaSegSlot array
    int32_t first = 0;   ///< the segment's first row
    int32_t len = 0;     ///< the segment's row count
    int32_t pad = 0;
};

struct QsaSegTable {
    const QsaSegSlot* slots = nullptr;
    const QsaSeg* rows = nullptr;
    const QsaSeg* segs = nullptr;
    int n_rows = 0, n_seg = 0;
};

constexpr int kQsaSegMaxRows = 16;

void qsa_dec_kv_post_seg(const QsaDecKvPost& a, const QsaSegTable& t, int n, const QsaShapes& s,
                         const RopeScaling& scaling, bool int8, void* stream);

void qsa_block_scores_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                          const QsaShapes& s, float* scores, void* stream, bool skip_identity = false);

void kv_stream_resolve_seg(const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap,
                           const QsaShapes& s, void* stream);

/// qsa_dec_attn over rows of different sequences (`kv_mode`: 0 FP16, 1 INT8, 6 unrotated NVFP4, all supporting
/// fused gating and inline q8_1 rows in the merge).
void qsa_dec_attn_seg(const float* q, const QsaSegTable& t, int kv_mode, const int32_t* ids, const int32_t* steps,
                      int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                      const float* q_full = nullptr, float* attn_gated = nullptr, void* xq = nullptr,
                      bool allow_tc = false);

struct QsaSegCommitLayer {
    const QsaSegSlot* slots = nullptr;   ///< this layer's slots
    const float* raw = nullptr;          ///< [row][idx_dim]: the window's raw indexer keys of this layer
    const float* gamma = nullptr;
};
struct QsaSegCommit {
    QsaSegCommitLayer layer[kQsaCommitMaxLayers];
    const QsaSeg* segs = nullptr;
    const int32_t* pos = nullptr;   ///< segment j's rows t: pos[slot * pos_stride + t] (< 0 skipped)
    int pos_stride = 0;
    float epsilon = 0.0f;
    int n_layers = 0, n_seg = 0;
};
void native_qsa_indexer_commit_seg(const QsaSegCommit& a, const QsaShapes& s, const RopeScaling& scaling, void* stream);

}  // namespace basalt::kernels
