// include/basalt/models/qwen4exp/kernels/qsa.hpp - the QSA (full-attention) layer's cache, indexer and attention.
//
// Transcribed from `build_layer_attn` / `build_attn_qsa` in the source.  The
// projections are NOT here: `attn_q`, `attn_k`, `attn_v`, `attn_output`, `indexer.q_proj` and
// `indexer.k_proj` are the existing `s_gemv` kernels, exactly as `gdn_step` leaves them.  What lives
// here is everything BETWEEN the projections:
//
//     kv_append            the new token's K and V into the paged cache
//     indexer_key_append   the raw indexer tail, and the pooling that fires on block completion
//     qsa_index            per-CELL indexer scores: Relu per head, sum over heads, + bias, mapped by cell_block
//     topk_512             the selection: the `width` largest cells, ties by ascending index, returned ascending
//     kv_gather            selected cells through the PAGE TABLE into a contiguous scratch
//     qsa_attend           softmax GQA over the scratch
//     qsa_gate_apply       `attn * sigmoid(gate)` and the round to the fp16 activation `attn_output` consumes
//
// DECODE ONLY, and that is a deliberate scope statement rather than an omission.  The causal part of the
// mask is already satisfied: every cached cell precedes the query at decode.  At decode the block-causal mask's
// entire content is the TAIL -> SPARE SLOT mapping (`cell_block`), which is implemented here and tested.
// The per-query form - a query at position i may only see blocks with `block_start + r - 1 <= i`, plus the tail
// tokens - is a PREFILL property: the prefill path builds it as a
// [chunk x blocks] GEMM with per-row top-k.  Adding a mask flag here that decode cannot exercise would be a
// parameter with no observable behaviour, and this project has already been bitten by checks that cannot see
// the thing they claim to check.
//
// ============================================================================================
// **THIS WHOLE API IS NOT YET CAPTURABLE, AND IT IS NOT OBVIOUS WHICH PARTS ARE NOT.**
//
// A CUDA graph bakes kernel ARGUMENTS in at capture time.  Any argument that CHANGES PER TOKEN is therefore
// frozen at its first-token value on replay - silently, because the graph still runs, still produces finite
// output, and still looks correct.  Auditing this header for that property finds FIVE entry
// points, not one:
//
//     kv_append           int64_t pos        every token      the new cell's position
//     qsa_index           int64_t n_bid      every token      completed blocks
//     qsa_index           int64_t n_kv       every token      cached cells
//     topk_512            int64_t n_kv       every token      cached cells
//     kv_gather           int64_t n_ids      every token      = qsa_selection_width(n_kv, s)
//     qsa_attend          int64_t n_ids      every token      as above
//     indexer_key_append  int64_t pos        FIXED            now takes `const int32_t* pos_dev`
//
// WHAT A CAPTURED LAYER WOULD ACTUALLY DO, and it is worse than a crash: `kv_append` would write EVERY token to
// position 0, `qsa_index` and `topk_512` would score exactly one cell, `kv_gather` would gather one cell, and
// attention would be over a single cell for the whole sequence.  Finite, plausible, and indistinguishable from
// "the model has no context" - a symptom that would be blamed on the KV cache, the selection, or the weights.
//
// THE FIX IS ONE DEVICE BUFFER, NOT SIX SIGNATURES.  Every one of these values is a pure function of the
// current position and the geometry, so they belong together in a small device-resident step state that is
// written once per token:
//
//     step[0] = pos       step[1] = n_kv = pos+1
//     step[2] = n_bid     step[3] = width = qsa_selection_width(n_kv, s)
//
// Each kernel reads the entries it needs, every argument list becomes constant across tokens, and the whole
// QSA path captures.  Writing it as six separate pointer parameters would leave six places to forget and no
// single thing to check.
// ============================================================================================
//
// ---- LAYOUTS.  Every one of these is a runtime buffer and not a weight, so the layout is a free choice - but
// it must be WRITTEN DOWN, because the alternatives index the same numbers and a mix-up is silent.
//
// K/V CACHE: FP16, paged, `[page][kv_head][page_size][head_dim]` with head_dim fastest.  The plan says "FP16
// first" and fp16 is also what makes 32K of context fit: 12 layers x 2 heads x 256 dims x 2 (K and V) x 2 B x
// 32768 = 805 MiB, against 1.6 GiB in f32.  The page granule is coarse (the shape's `page_size`) because this engine serves a
// handful of sequences and not hundreds, so fine granularity buys nothing and costs per-token indirection.  The
// physical row for logical cell `t` and head `h` is
//
//     page = table[t / page_size];  (page * n_head_kv + h) * page_size + (t % page_size)
//
// i.e. ONE HEAD's worth of consecutive cells is contiguous within a page.  That is the property attention
// wants; the alternative (cell-major inside the page) makes a cell's two heads contiguous instead, which is
// the property `kv_append` wants and nowhere near as valuable.  **Nothing outside this header may assume the
// mapping**: `qsa_attend` reads a gathered scratch and never a pool, and the test runs the same fixture at
// page_size 1, 4 and 512 with a permuted page table and requires the attention output to be IDENTICAL, so the
// granule cannot leak into the result.
//
// INDEXER KEYS: FP32 by default, or 144 B/block FP8 E4M3 (`QsaIdxFp8Row`, `qsa_idx_fp8.hpp`) when `idx_fp8` is set.
// The RAW tail and `dead` key remain FP32 (`idx_block - 1` and `1` rows respectively).
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// Geometry of one QSA layer.  The real artifact: n_head 24, n_head_kv 2, head_dim 256, n_rot 64,
/// idx_n_head 4, idx_dim 128, idx_block 4, idx_top_k 2048, freq_base 1e7, rms_eps 1e-6.
struct QsaShapes {
    int64_t n_head = 0;     ///< query heads (24).  n_head must be a multiple of n_head_kv
    int64_t n_head_kv = 0;  ///< key/value heads (2).  The q -> kv map is `q / (n_head/n_head_kv)`, NOT `q % kv`
    int64_t head_dim = 0;   ///< 256, and must be a multiple of 4
    int64_t n_rot = 0;      ///< 64 rotated dims of head_dim (and of idx_dim), NEOX pairs
    int64_t idx_n_head = 0; ///< indexer query heads (4)
    int64_t idx_dim = 0;    ///< indexer key width (128)
    int64_t idx_block = 0;  ///< r = 4: the indexer pools one key per 4 cells
    int64_t idx_top_k = 0;  ///< 2048 cells of selection budget
    int64_t page_size = 0;  ///< KV page granule in CELLS; 1 is a legal unpaged configuration
};

/// The real artifact's geometry, so no caller transcribes it by hand.
inline QsaShapes qsa_real_shapes() {
    QsaShapes s;
    s.n_head = 24; s.n_head_kv = 2; s.head_dim = 256; s.n_rot = 64;
    s.idx_n_head = 4; s.idx_dim = 128; s.idx_block = 4; s.idx_top_k = 2048;
    // one page = one indexer block (4 cells): the granule KV streaming keeps resident (kv_stream.hpp). The readers
    // resolve a row per cell anyway, so the page size costs them nothing (identical output and speed).
    s.page_size = 4;
    return s;
}

/// Qwen4-35B-A3B QSA geometry: n_head 16, n_head_kv 2 (G = 8), head_dim 256, n_rot 64,
/// idx_n_head 4, idx_dim 128, idx_block 4, idx_top_k 2048, page_size 4.
inline QsaShapes qsa_qwen4_35b_shapes() {
    QsaShapes s = qsa_real_shapes();
    s.n_head = 16;
    return s;
}

/// The one legal RMSNorm epsilon for this artifact (`attention.layer_norm_rms_epsilon`).
inline float qsa_rms_eps() { return 1e-6f; }
/// `rope.freq_base`, the DEFAULT frequency base.  The artifact ships no `rope.scaling` keys, so the
/// process's rope scaling starts at none - the runtime configuration lives in `rope_scaling.hpp`
/// (`rope_scaling_set`, once at startup, before the table is built and any graph captured), and this
/// constant is what that config's `freq_base` defaults to and what CLI `--rope-freq-base` overrides.
inline double qsa_freq_base() { return 1e7; }

/// The selection width: `min(n_kv, idx_top_k + idx_block - 1)`.
inline int64_t qsa_selection_width(int64_t n_kv, const QsaShapes& s) {
    const int64_t w = s.idx_top_k + s.idx_block - 1;
    return n_kv < w ? n_kv : w;
}

enum QsaStep : int {
    kStepPos = 0,     ///< the new cell's sequence position
    kStepNKv = 1,     ///< pos + 1: how many cells are in the cache
    kStepNBid = 2,    ///< n_kv / idx_block: how many blocks have COMPLETED
    kStepWidth = 3,   ///< qsa_selection_width(n_kv, s): how many cells the selection returns
    kStepCount = 4,
};

inline uint64_t qsa_step_bytes() { return sizeof(int32_t) * (uint64_t) kStepCount; }

void qsa_step_fill(int32_t* host_step, int64_t pos, const QsaShapes& s);

void kv_append(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, int64_t pos,
               const float* kcur, const float* vcur, const QsaShapes& s, void* stream);

void kv_gather(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* ids,
               int64_t n_ids, const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

struct QsaIndexerBuffers {
    float* tail = nullptr;
    float* dead = nullptr;
    float* pooled = nullptr;     ///< FP32 [rows, 128] or FP8 `QsaIdxFp8Row` [rows] when `idx_fp8` is true
    int32_t* block_pos = nullptr;
    bool idx_fp8 = false;
};

void indexer_key_append(const float* raw, const int32_t* pos_dev, int32_t pos_base, const float* w_k_norm,
                        float eps, const QsaIndexerBuffers& b, const QsaShapes& s, const float* cos_tab,
                        const float* sin_tab, void* stream);

void qsa_index(const float* pooled, int64_t n_bid, const float* q_idx, const float* bias, const QsaShapes& s,
               int64_t n_kv, float* cell_scores, void* stream);

inline constexpr int64_t kTopkMaxCells = 32768;

void topk_512(const float* cell_scores, int64_t n_kv, const QsaShapes& s, int64_t cap, int32_t* ids,
              void* stream);

void qsa_attend(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch, int64_t n_ids,
                const QsaShapes& s, float* attn, float* weights, void* stream);

void qsa_gate_apply(const float* attn, const float* q_full, const QsaShapes& s, uint16_t* out, void* stream);

// ================= THE CAPTURABLE ENTRY POINTS =================

/// `max_blocks` must be at least `(max_cells / idx_block) + 2`.
void qsa_index_step(const float* pooled, const float* q_idx, const float* bias, const QsaShapes& s,
                    const int32_t* step, int64_t max_blocks, float* cell_scores, void* stream);

/// `cap` must be `qsa_selection_width(kTopkMaxCells, s)` - the largest width the kernel can ever write.
void topk_512_step(const float* cell_scores, const QsaShapes& s, int64_t cap, const int32_t* step,
                   int32_t* ids, void* stream);

/// `max_ids` must be the CAPACITY of `k_scratch`/`v_scratch` in ids.
void kv_gather_step(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                    const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                    uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

/// `max_ids` must be at least the largest selection the geometry can produce, because it sizes the SHARED
/// memory the softmax works in.
void qsa_attend_step(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch,
                     const int32_t* step, int64_t max_ids, const QsaShapes& s, float* attn, float* weights,
                     void* stream);

struct KvHostPools;   // kv_stream.hpp

/// The cell's position comes from `step`, so this is the form a graph may contain. With a host copy (KV streaming)
/// the cell is written there too, and to VRAM only if its block is resident.
void kv_append_step(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step,
                    const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                    const KvHostPools* host = nullptr);

}  // namespace basalt::kernels
