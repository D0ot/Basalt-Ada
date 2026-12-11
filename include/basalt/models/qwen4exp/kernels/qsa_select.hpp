// include/basalt/models/qwen4exp/kernels/qsa_select.hpp - the QSA indexer's block scores and top-k selection,
// for many queries at once and at long context (supporting both FP32 and 144 B/block FP8 E4M3 `pooled` keys).
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>

namespace basalt::kernels {

/// scores [nq, max_blocks]; q_idx [nq, idx_n_head, idx_dim] (normed and rotated); steps [nq, kStepCount].
void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                      int64_t active_blocks = -1,
                      bool skip_identity = false,
                      bool idx_fp8 = false);

/// The same scores on tensor cores (3xTF32, FP32-level accuracy; tail block n_bid uses the warp kernel).
bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                         bool idx_fp8 = false);

/// The same scores in BF16 MMA (adapted from NInfer's indexer scorer; the prompt path's): BF16 operands, FP32
/// accumulation, so a near-tie can select differently from the FP32 scorers; the tail block n_bid is the warp kernel's
/// arithmetic. False (nothing launched) on another geometry, FP8 pooled keys, or a card without tensor cores.
/// Whether qsa_block_scores_bf16 runs on the current device for these shapes (it opts in its shared memory once per device).
bool qsa_block_scores_bf16_ready(const QsaShapes& s);
bool qsa_block_scores_bf16(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                           bool idx_fp8 = false, bool skip_identity = false);

/// Native Ada/Hopper/Blackwell (`sm_89+`) FP8 E4M3 Tensor Core prompt scorer (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`)
/// for `--qsa-idx fp8` (`QsaIdxFp8Row`, four 32-channel sub-blocks with IEEE FP32 scales; queries quantized once per CTA in
/// matching 32-channel E4M3 sub-blocks, accumulated in FP32, with exact FP32 tail block `n_bid`).
bool qsa_block_scores_fp8_ready(const QsaShapes& s);
bool qsa_block_scores_fp8(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                          int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                          bool idx_fp8 = true, bool skip_identity = false);

/// The prompt path's top-k as a partitioned radix select (adapted from NInfer's indexer select; qsa_topk_part.cu):
/// the same ids as qsa_block_topk (block keys are unique: score order over the block index). Each 4096-block partition
/// keeps its best blocks, a query of several partitions then selects among them, 16 lists of candidates a CTA and as
/// many levels of that as the context needs: one path at every depth. `scratch` holds the candidates
/// (qsa_block_topk_part_scratch_bytes for the whole call; a smaller scratch runs the call a slice of queries at a time,
/// none is needed within one partition). False (nothing launched) for another geometry or a scratch too small for one
/// query.
uint64_t qsa_block_topk_part_scratch_bytes(int64_t nq, int64_t max_blocks);
bool qsa_block_topk_part(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* scratch, uint64_t scratch_bytes, void* stream,
                         int64_t active_blocks);

/// ids [nq, cap] (cells, ascending); `cap` >= the largest selection width.
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream,
                    int64_t active_blocks = -1);

bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream);

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream);

uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks);

bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream, bool idx_fp8 = false);

bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks,
                               bool idx_fp8 = false);

bool qsa_two_pass_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
                        const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t cap,
                        void* scratch, void* stream);

bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream);

}  // namespace basalt::kernels
