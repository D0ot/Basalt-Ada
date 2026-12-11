// include/basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp - split-K decode attention over the selected cells.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>

#ifdef __CUDACC__
#define QSA_ATTN_HD __host__ __device__
#else
#define QSA_ATTN_HD
#endif

namespace basalt::kernels {

/// Explicit QSA KV storage format shared across prefill, decode, streaming, and conversation snapshots.
enum KvFormat : int {
    kKvAuto = -1,    ///< legacy callers: infer from populated pool pointers + `nvfp4`
    kKvF16 = 0,      ///< FP16 K/V (`k_pool`, `v_pool`)
    kKvInt8 = 1,     ///< INT8 K/V + FP16 scales (`k_q`, `v_q`, `k_scale`, `v_scale`)
    kKvQ4 = 2,       ///< Hadamard-rotated Q4_0 K/V (`k_q4`, `v_q4`)
    kKvHybrid = 3,   ///< K8V4 hybrid: unrotated INT8 K (`k_q`, `k_scale`) + rotated Q4_0 V (`v_q4`)
    kKvNvfp4 = 4,    ///< Native unrotated NVFP4 K/V (`k_q4`, `v_q4`)
};

struct QsaAttnPools {
    const uint16_t* k_pool = nullptr;   ///< fp16 [page][kv_head][page_size][head_dim], or null when int8/4-bit
    const uint16_t* v_pool = nullptr;
    const int8_t* k_q = nullptr;        ///< int8 codes, same layout
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;  ///< fp16 [page][kv_head][page_size][head_dim / 64]
    const uint16_t* v_scale = nullptr;
    const uint8_t* k_q4 = nullptr;      ///< 4-bit rows (144 B/head): block_q4_0 by default, or row_nvfp4_256 when `nvfp4`
    const uint8_t* v_q4 = nullptr;
    const int32_t* page_table = nullptr;
    bool nvfp4 = false;                 ///< true: k_q4/v_q4 store native NVFP4 rows (row_nvfp4_256, kv_q4.hpp)
    KvFormat format = kKvAuto;          ///< explicit KV storage format (single source of truth when != kKvAuto)

    QSA_ATTN_HD KvFormat resolved_format() const noexcept {
        if (format != kKvAuto) return format;
        if (k_q4 != nullptr) return nvfp4 ? kKvNvfp4 : kKvQ4;
        if (k_q != nullptr && v_q4 != nullptr) return kKvHybrid;
        if (v_q4 != nullptr) return kKvAuto;
        if (k_q != nullptr) return kKvInt8;
        return kKvF16;
    }
};

/// Scratch floats for `cap` selected cells: partial accumulators, maxima and sums.
uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s);

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream);

/// `n_q` queries at once, each with its own selection: q [n_q, n_head, 256], ids [n_q, cap], steps
/// [n_q, kStepCount], attn [n_q, n_head, 256]; scratch is `n_q` times the single-query size.
void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);

}  // namespace basalt::kernels
