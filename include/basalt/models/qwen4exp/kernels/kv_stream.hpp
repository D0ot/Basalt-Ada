// include/basalt/models/qwen4exp/kernels/kv_stream.hpp - KV streaming for the QSA layers.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace basalt::kernels {

/// The host copy of one layer's K/V: device-mapped pointers (UVA) into pinned memory, identity layout
/// `[block][kv_head][page_size][head_dim]`. All null when the layer is fully resident.
struct KvHostPools {
    uint16_t* k_pool = nullptr;   ///< fp16 mode
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;        ///< int8 mode: codes
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;  ///< int8 mode: fp16 scale per 64 values
    uint16_t* v_scale = nullptr;
    uint8_t* k_q4 = nullptr;      ///< q4_0 / nvfp4 mode (kv_q4.hpp): 144 B per cell and head
    uint8_t* v_q4 = nullptr;
    bool nvfp4 = false;           ///< true: k_q4 / v_q4 hold row_nvfp4_256
    bool present() const { return k_pool != nullptr || k_q != nullptr || k_q4 != nullptr; }
};

/// The KV storage format, for the functions below that move whole blocks (`fmt`): fp16, int8 (+ scales), q4_0, nvfp4.
/// (Format value 3 is reserved by conversation_snapshot.cpp for hybrid K8V4.)
enum KvFormat : int { kKvF16 = 0, kKvInt8 = 1, kKvQ4 = 2, kKvNvfp4 = 4 };

/// The residency map of a streamed layer, all device memory at fixed addresses (the graphs bake them in).
struct KvStreamMap {
    int32_t* page_table = nullptr;  ///< (n_blocks,) block -> slot, or -1
    int32_t* slot_block = nullptr;  ///< (n_slots,) slot -> block, or -1
    int32_t* slot_stamp = nullptr;  ///< (n_slots,) the resolve epoch that last used the slot
    int32_t* slot_ref = nullptr;    ///< (n_slots,) clock reference bit
    int32_t* ctl = nullptr;         ///< kKvCtlInts: epoch, hand, misses of the last call, overflow, u64 counters
    int32_t* miss_block = nullptr;  ///< (n_slots,)
    int32_t* miss_slot = nullptr;   ///< (n_slots,)
    int64_t n_blocks = 0;
    int64_t n_slots = 0;
};

inline constexpr int kKvCtlInts = 16;   ///< [0] epoch [1] hand [2] misses [3] overflow; u64 at [4] misses, [6] lookups, [8] calls
inline constexpr int64_t kKvStreamMinSlots = 1024;
/// Conservative upper bound on distinct pages one QSA query can select (512 full 4-cell blocks + partial + tail).
inline constexpr int64_t kKvStreamMaxBlocksPerQuery = 516;
inline uint64_t kv_stream_map_bytes(int64_t n_slots) { return (uint64_t) n_slots * 4 * 5 + kKvCtlInts * 4; }

/// Sub-batch width for streamed prefill attention: up to 512 queries at once while all blocks fit in `n_slots`,
/// otherwise bounded so `batch * kKvStreamMaxBlocksPerQuery <= n_slots - 64` (zero Clock-Sweep overflow).
inline int64_t kv_stream_prefill_batch(int64_t n_slots, int64_t total_blocks, int64_t n_q) {
    if (n_q <= 0) return 0;
    if (total_blocks <= n_slots) return n_q < 512 ? n_q : 512;
    const int64_t safe = (n_slots > 64 ? (n_slots - 64) : n_slots) / kKvStreamMaxBlocksPerQuery;
    const int64_t step = safe > 1 ? safe : 1;
    return n_q < step ? n_q : step;
}

void kv_stream_reset(const KvStreamMap& m, void* stream);

/// Pre-claims VRAM slots in `m` for newly appended whole/tail blocks of `[p0, p0 + T)` (up to `m.n_slots / 2`
/// blocks, stamping a resident partial start block `p0 / page_size` so it is not evicted) without PCIe H2D copies,
/// allowing `kv_append*` to populate both VRAM slots and mapped pinned `host` in one pass.
void kv_stream_claim_append(const KvStreamMap& m, int64_t p0, int64_t T, const QsaShapes& s, void* stream);

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream);

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream);

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream);

void kv_ring_save(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1, int64_t n_slots,
                  const QsaShapes& s, void* stream);

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream);

struct KvStreamCounters {
    uint64_t misses = 0, lookups = 0, calls = 0;
    bool overflow = false;
};
KvStreamCounters kv_stream_counters(const KvStreamMap& m);

uint64_t kv_block_bytes(const QsaShapes& s, int fmt);

}  // namespace basalt::kernels
