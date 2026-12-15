// src/models/qwen4exp/kernels/qsa_dec_attn.cu - see include/basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp.
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "smem_opt_in.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cstdio>
#include "basalt/log.hpp"
#include "basalt/platform/env.hpp"

using ushort = unsigned short;

namespace basalt::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int NSC = HD / KV_Q8_GROUP;   // int8 scales per row
constexpr int DT = 64;
__device__ __forceinline__ int draft_tpc(int n_ids) {
    const int tiles = (n_ids + DT - 1) / DT;
    return tiles >= 256 ? 4 : tiles >= 96 ? 2 : 1;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::); }

// Shared chunk rows hold the pool's fp16 (0), int8 (1), Q4_0 (5), or NVFP4 (6) data. Only int8 stages separate scales.
template <int KV_MODE, int G = 12> struct ChunkSmem {
    static constexpr int Q4_ROW = (HD / QK4_0) * sizeof(block_q4_0);   // 144 (both Q4_0 and NVFP4)
    static constexpr int ROW = KV_MODE == 0 ? HD * 2 : (KV_MODE == 5 || KV_MODE == 6) ? Q4_ROW : HD;
    static constexpr int NS = (KV_MODE == 5 || KV_MODE == 6) ? 1 : NSC;
    alignas(16) unsigned char k[CHUNK][ROW];
    alignas(16) unsigned char v[CHUNK][ROW];
    alignas(16) uint16_t ks[CHUNK][NS];
    alignas(16) uint16_t vs[CHUNK][NS];
    float sp[G][CHUNK];        // scores
    alignas(16) float spt[CHUNK][G];   // probabilities, cell-major
    long long row[CHUNK];      // pool row of each cell, -1 masked or past the width
};

struct AttnArgs {
    const float* q;
    QsaAttnPools p;
    QsaSegTable tab;
    const int32_t* ids;
    const int32_t* steps;
    int n_kv_heads, page_size, n_chunks, cap;
    int chunk = CHUNK;
    long long stride;
    float scale;
    float* scratch;
    float* attn;
    const float* q_full;
    float* attn_gated;
    void* xq;
    uint16_t v_h16_mul = kNvfp4DecodeMulK;
};

template <int KV_MODE, int G>
__device__ __forceinline__ void k8_from(const ChunkSmem<KV_MODE, G>& sm, int c, int d0, float* out) {
    if constexpr (KV_MODE == 0) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&sm.k[c][d0 * 2]);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out[2 * j] = f.x;
            out[2 * j + 1] = f.y;
        }
    } else if constexpr (KV_MODE == 6) {
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(&sm.k[c][d0 >> 1]);
        const uint8_t sc_b = sm.k[c][128 + (d0 >> 4)];
        nvfp4_decode8_f32(codes, sc_b, out);
    } else if constexpr (KV_MODE == 5) {
        const auto* block = sm.k[c] + (d0 / QK4_0) * sizeof(block_q4_0);
        const float sc = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(block)));
        const auto* code = reinterpret_cast<const uint16_t*>(block + sizeof(uint16_t) + (d0 & 15));
        const int shift = d0 & (QK4_0 / 2) ? 4 : 0;
        const uint32_t lo = ((uint32_t) code[0] | ((uint32_t) code[1] << 16)) >> shift;
        const uint32_t hi = ((uint32_t) code[2] | ((uint32_t) code[3] << 16)) >> shift;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nibble = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 15;
            out[j] = (float) (nibble - 8) * sc;
        }
    } else {
        const float scr = __half2float(__ushort_as_half(sm.ks[c][d0 / KV_Q8_GROUP]));
        const float sc = isfinite(scr) ? scr : 0.0f;
        const uint2 raw = *reinterpret_cast<const uint2*>(&sm.k[c][d0]);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = (float) packed_s8(j < 4 ? raw.x : raw.y, j & 3) * sc;
    }
}

template <int KV_MODE, bool SEG, int G = 12>
__device__ __forceinline__ void attn_chunk_dev(const AttnArgs& a, int chunk, int kvh, int qi, ChunkSmem<KV_MODE, G>& sm) {
    const QsaAttnPools pools = SEG ? a.tab.slots[a.tab.rows[qi].slot].pools() : a.p;
    constexpr int ROW = ChunkSmem<KV_MODE, G>::ROW;
    constexpr int PER = ROW / 16;
    const float* q = a.q + (size_t) qi * (size_t) (a.n_kv_heads * G) * HD;
    const int32_t* ids = a.ids + (size_t) qi * (size_t) a.cap;
    const int32_t* step = a.steps + (size_t) qi * kStepCount;
    float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int cell = (t < CHUNK && c0 + t < a.cap) ? ids[c0 + t] : 0;
    const int n_ids = __ldg(step + kStepWidth);
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float4 qa = __ldg(reinterpret_cast<const float4*>(q + (size_t) (kvh * G + h) * HD + lane * 8));
        const float4 qb = __ldg(reinterpret_cast<const float4*>(q + (size_t) (kvh * G + h) * HD + lane * 8 + 4));
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    const int n_here = min(CHUNK, n_ids - c0);
    if (n_here <= 0) return;
    const int slot = kvh * a.n_chunks + chunk;
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const long long page = (long long) pools.page_table[cell / a.page_size];
            if (page >= 0) r = (page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size);
        }
        sm.row[t] = r;
    }
    __syncthreads();
    {
        const unsigned char* kb = KV_MODE == 0 ? (const unsigned char*) pools.k_pool
                               : (KV_MODE == 5 || KV_MODE == 6) ? (const unsigned char*) pools.k_q4
                                                                : (const unsigned char*) pools.k_q;
        const unsigned char* vb = KV_MODE == 0 ? (const unsigned char*) pools.v_pool
                               : (KV_MODE == 5 || KV_MODE == 6) ? (const unsigned char*) pools.v_q4
                                                                : (const unsigned char*) pools.v_q;
        for (int i = t; i < CHUNK * PER; i += THREADS) {
            const int c = i / PER, j = i % PER;
            const long long r = sm.row[c];
            if (r < 0) {
                *reinterpret_cast<uint4*>(&sm.v[c][j * 16]) = make_uint4(0, 0, 0, 0);
                continue;
            }
            cp_async16(&sm.k[c][j * 16], kb + r * ROW + j * 16);
            cp_async16(&sm.v[c][j * 16], vb + r * ROW + j * 16);
        }
        if constexpr (KV_MODE == 1) {
            if (t < 2 * CHUNK) {
                const int c = t & (CHUNK - 1);
                const long long r = sm.row[c];
                if (r >= 0) {
                    if (t < CHUNK) cp_async8(&sm.ks[c][0], pools.k_scale + r * NSC);
                    else cp_async8(&sm.vs[c][0], pools.v_scale + r * NSC);
                } else if (t >= CHUNK) {
                    *reinterpret_cast<uint2*>(&sm.vs[c][0]) = make_uint2(0, 0);
                }
            }
        }
    }
    cp_async_wait_all();
    __syncthreads();
    const int hd = head_of_lane(lane);
    constexpr int NC = 2;
#pragma unroll 1
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool ok[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            ok[j] = cc[j] < n_here && sm.row[cc[j]] >= 0;
        }
        float kk[NC][8];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (ok[j]) k8_from<KV_MODE>(sm, cc[j], lane * 8, kk[j]);
            else {
#pragma unroll
                for (int e = 0; e < 8; ++e) kk[j][e] = 0.0f;
            }
        }
        float pp[NC][16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
#pragma unroll
            for (int j = 0; j < NC; ++j)
                pp[j][h] = kk[j][0] * qr[h][0] + kk[j][1] * qr[h][1] + kk[j][2] * qr[h][2] + kk[j][3] * qr[h][3] +
                           kk[j][4] * qr[h][4] + kk[j][5] * qr[h][5] + kk[j][6] * qr[h][6] + kk[j][7] * qr[h][7];
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
            const float sj = reduce12(pp[j], lane);
            if (ok[j]) {
                if ((lane & 1) == 0 && hd < G) sm.sp[hd][cc[j]] = sj * a.scale;
            } else if (lane < G) {
                sm.sp[lane][cc[j]] = -FLT_MAX;
            }
        }
    }
    __syncthreads();
    {
        const bool ok0 = lane < n_here && sm.row[lane] >= 0, ok1 = lane + 32 < n_here && sm.row[lane + 32] >= 0;
        const int h0 = warp, h1 = warp + WARPS;
        const bool two = h1 < G;
        const float x0 = sm.sp[h0][lane], x1 = sm.sp[h0][lane + 32];
        const float y0 = two ? sm.sp[h1][lane] : 0.0f, y1 = two ? sm.sp[h1][lane + 32] : 0.0f;
        const float m = warp_max(fmaxf(x0, x1));
        const float n = warp_max(fmaxf(y0, y1));
        const float e0 = ok0 ? __expf(x0 - m) : 0.0f, e1 = ok1 ? __expf(x1 - m) : 0.0f;
        const float f0 = ok0 ? __expf(y0 - n) : 0.0f, f1 = ok1 ? __expf(y1 - n) : 0.0f;
        sm.spt[lane][h0] = e0;
        sm.spt[lane + 32][h0] = e1;
        if (two) {
            sm.spt[lane][h1] = f0;
            sm.spt[lane + 32][h1] = f1;
        }
        const float l = warp_sum(e0 + e1);
        const float l2 = warp_sum(f0 + f1);
        if (lane == 0) {
            part_m[slot * G + h0] = m; part_l[slot * G + h0] = l;
            if (two) { part_m[slot * G + h1] = n; part_l[slot * G + h1] = l2; }
        }
    }
    __syncthreads();
    if (t >= HD / 2) return;
    constexpr int Q4_BYTES = QK4_0 / 2;
    const int d = KV_MODE == 5 ? (t / Q4_BYTES) * QK4_0 + t % Q4_BYTES : 2 * t;
    float acc[G][2];
#pragma unroll
    for (int i = 0; i < G; ++i) acc[i][0] = acc[i][1] = 0.0f;
#pragma unroll 8
    for (int c = 0; c < CHUNK; ++c) {
        float v0, v1;
        if constexpr (KV_MODE == 0) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&sm.v[c][t * 4]));
            v0 = f.x; v1 = f.y;
        } else if constexpr (KV_MODE == 6) {
            nvfp4_decode2_f32(sm.v[c][t], sm.v[c][128 + (t >> 3)], v0, v1, a.v_h16_mul);
        } else if constexpr (KV_MODE == 5) {
            const auto* block = sm.v[c] + (t / Q4_BYTES) * sizeof(block_q4_0);
            const float sc = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(block)));
            const uint8_t bits = block[sizeof(uint16_t) + t % Q4_BYTES];
            v0 = (float) ((int) (bits & 15) - 8) * sc;
            v1 = (float) ((int) (bits >> 4) - 8) * sc;
        } else {
            const float scr = __half2float(__ushort_as_half(sm.vs[c][t / (KV_Q8_GROUP / 2)]));
            const float sc = isfinite(scr) ? scr : 0.0f;
            const ushort raw = *reinterpret_cast<const ushort*>(&sm.v[c][t * 2]);
            v0 = (float) (int8_t) (raw & 0xff) * sc;
            v1 = (float) (int8_t) (raw >> 8) * sc;
        }
        float w[G];
#pragma unroll
        for (int i = 0; i < G; i += 4) {
            const float4 wf = *reinterpret_cast<const float4*>(&sm.spt[c][i]);
            w[i + 0] = wf.x; w[i + 1] = wf.y; w[i + 2] = wf.z; w[i + 3] = wf.w;
        }
#pragma unroll
        for (int i = 0; i < G; ++i) {
            acc[i][0] = fmaf(w[i], v0, acc[i][0]);
            acc[i][1] = fmaf(w[i], v1, acc[i][1]);
        }
    }
#pragma unroll
    for (int i = 0; i < G; ++i) {
        float* out = &part_acc[((size_t) slot * G + i) * HD + d];
        if constexpr (KV_MODE == 5) {
            out[0] = acc[i][0];
            out[Q4_BYTES] = acc[i][1];
        } else {
            *reinterpret_cast<float2*>(out) = make_float2(acc[i][0], acc[i][1]);
        }
    }
}

__device__ __forceinline__ float gate_fast(float x, float raw) {
    float y;
    asm("{\n\t.reg .f32 t, e, d, r;\n\t"
        "mul.ftz.f32 t, %2, 0fBFB8AA3B;\n\t"
        "ex2.approx.ftz.f32 e, t;\n\t"
        "add.ftz.f32 d, e, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 r, d;\n\t"
        "mul.ftz.f32 %0, %1, r;\n\t}"
        : "=f"(y) : "f"(x), "f"(raw));
    return y;
}

template <int G = 12>
__device__ __forceinline__ void attn_merge_dev(const AttnArgs& a, int h, int qi, float* s_w, float* s_l, float* s_red) {
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int n_ids = __ldg(a.steps + (size_t) qi * kStepCount + kStepWidth);
    const int chunk_cells = a.chunk > 0 ? a.chunk : DT * draft_tpc(n_ids);
    const int nc = min(a.n_chunks, (n_ids + chunk_cells - 1) / chunk_cells);
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    float mx = -FLT_MAX;
    for (int c = d; c < nc; c += THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl];
        s_w[c] = m;
        s_l[c] = part_l[slot * G + hl];
        mx = fmaxf(mx, m);
    }
    constexpr int PRE = 32;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = j < nc ? pa[(size_t) j * cs] : 0.0f;
    mx = warp_max(mx);
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) M = fmaxf(M, s_red[w]);
    for (int c = d; c < nc; c += THREADS) {
        const float m = s_w[c];
        s_w[c] = m == -FLT_MAX ? -1.0f : __expf(m - M);
    }
    __syncthreads();
    float L = 0.0f, acc = 0.0f;
    int c = 0;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w < 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    c = min(nc, PRE);
    for (; c + 8 <= nc; c += 8) {
        float x[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = pa[(size_t) (c + j) * cs];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w = s_w[c + j];
            if (w < 0.0f) continue;
            L = fmaf(s_l[c + j], w, L);
            acc = fmaf(x[j], w, acc);
        }
    }
    for (; c < nc; ++c) {
        const float w = s_w[c];
        if (w < 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[(size_t) c * cs], w, acc);
    }
    const int n_head = a.n_kv_heads * G;
    const float o = L > 0.0f ? acc / L : 0.0f;
    a.attn[((size_t) qi * n_head + h) * HD + d] = o;
    if (a.attn_gated != nullptr) {
        const float raw = a.q_full[((size_t) qi * n_head + h) * 2 * HD + HD + d];
        const float gv = gate_fast(o, raw);
        a.attn_gated[((size_t) qi * n_head + h) * HD + d] = gv;
        if (a.xq != nullptr) q8_1_store_fm(gv, static_cast<Q81Fm*>(a.xq), (((size_t) qi * n_head + h) * HD + d) / 32, d & 31);
    }
}

// ---- Tensor Core QSA decode/verify/draft attention (INT8 or native NVFP4, m16n8k16 .f32.f16.f16.f32) ----
constexpr int DCH = 256;
constexpr int DTHREADS = 256;
template <bool NVFP4>
struct DSmem {
    static constexpr int ROW = NVFP4 ? (int) sizeof(row_nvfp4_256) : (HD + 16);
    alignas(16) unsigned char k[2][DT][ROW];
    alignas(16) unsigned char v[2][DT][ROW];
    alignas(16) uint16_t ks[2][NVFP4 ? 1 : DT][NSC];
    alignas(16) uint16_t vs[2][NVFP4 ? 1 : DT][NSC];
    alignas(16) float s[16][DT + 4];
    alignas(16) __half p[16][DT + 8];
    float alpha[16];
    int row[DCH];
};
static_assert(sizeof(DSmem<true>) <= 49152, "NVFP4 DSmem fits 2 CTAs/SM within 100 KiB sm_89 shared memory");

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void mma_16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

template <int G = 12, bool NVFP4 = false, bool SEG = false>
__global__ void __launch_bounds__(DTHREADS) draft_attn_chunk(AttnArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    DSmem<NVFP4>& sm = *reinterpret_cast<DSmem<NVFP4>*>(smem_raw);
    pdl_launch_dependents();
    pdl_wait();
    const int chunk = blockIdx.x, kvh = blockIdx.y, qi = blockIdx.z;
    const QsaAttnPools pools = SEG ? a.tab.slots[a.tab.rows[qi].slot].pools() : a.p;
    const float* q = a.q + (size_t) qi * (size_t) (a.n_kv_heads * G) * HD + (size_t) kvh * G * HD;
    const int32_t* ids = a.ids + (size_t) qi * (size_t) a.cap;
    const int32_t* step = a.steps + (size_t) qi * kStepCount;
    float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, c4 = lane & 3, g8 = lane >> 2;
    const int n_ids = __ldg(step + kStepWidth);
    const int c0 = chunk * (DT * draft_tpc(n_ids));
    const int n_here = min(DT * draft_tpc(n_ids), n_ids - c0);
    if (n_here <= 0) return;
    const int slot = kvh * a.n_chunks + chunk;
    for (int i = t; i < DCH; i += DTHREADS) {
        int r = -1;
        if (i < n_here) {
            const int cell = ids[c0 + i];
            const long long page = (long long) pools.page_table[cell / a.page_size];
            if (page >= 0) r = (int) ((page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size));
        }
        sm.row[i] = r;
    }
    for (int i = t; i < 16 * (DT + 8); i += DTHREADS) (&sm.p[0][0])[i] = __float2half(0.0f);
    __syncthreads();
    constexpr int SRC_ROW = NVFP4 ? (int) sizeof(row_nvfp4_256) : HD;
    constexpr int PER = SRC_ROW / 16;
    const unsigned char* kb = NVFP4 ? (const unsigned char*) pools.k_q4 : (const unsigned char*) pools.k_q;
    const unsigned char* vb = NVFP4 ? (const unsigned char*) pools.v_q4 : (const unsigned char*) pools.v_q;
    auto load_tile = [&](int ti, int buf) {
        for (int i = t; i < DT * PER; i += DTHREADS) {
            const int c = i / PER, j = i % PER;
            const int r = sm.row[ti * DT + c];
            if (r < 0) {
                *reinterpret_cast<uint4*>(&sm.v[buf][c][j * 16]) = make_uint4(0, 0, 0, 0);
                continue;
            }
            cp_async16(&sm.k[buf][c][j * 16], kb + (size_t) r * SRC_ROW + j * 16);
            cp_async16(&sm.v[buf][c][j * 16], vb + (size_t) r * SRC_ROW + j * 16);
        }
        if constexpr (!NVFP4) {
            if (t < 2 * DT) {
                const int c = t & (DT - 1);
                const int r = sm.row[ti * DT + c];
                if (r >= 0) {
                    if (t < DT) cp_async8(&sm.ks[buf][c][0], pools.k_scale + (size_t) r * NSC);
                    else cp_async8(&sm.vs[buf][c][0], pools.v_scale + (size_t) r * NSC);
                } else if (t >= DT) {
                    *reinterpret_cast<uint2*>(&sm.vs[buf][c][0]) = make_uint2(0, 0);
                }
            }
        }
    };
    uint32_t qa[HD / 16][4];
#pragma unroll
    for (int s = 0; s < HD / 16; ++s) {
        const int d0 = 16 * s + 2 * c4;
        const float2 x0 = *reinterpret_cast<const float2*>(q + (size_t) g8 * HD + d0);
        const float2 x2 = *reinterpret_cast<const float2*>(q + (size_t) g8 * HD + d0 + 8);
        float2 x1 = make_float2(0.0f, 0.0f), x3 = x1;
        if (g8 + 8 < G) {
            x1 = *reinterpret_cast<const float2*>(q + (size_t) (g8 + 8) * HD + d0);
            x3 = *reinterpret_cast<const float2*>(q + (size_t) (g8 + 8) * HD + d0 + 8);
        }
        qa[s][0] = pack_h2(x0.x, x0.y); qa[s][1] = pack_h2(x1.x, x1.y);
        qa[s][2] = pack_h2(x2.x, x2.y); qa[s][3] = pack_h2(x3.x, x3.y);
    }
    float o[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m_run[2], l_run[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) { m_run[j] = -FLT_MAX; l_run[j] = 0.0f; }
    const int ntiles = (n_here + DT - 1) / DT;
    load_tile(0, 0);
    cp_async_commit();
    for (int ti = 0; ti < ntiles; ++ti) {
        const int buf = ti & 1;
        if (ti + 1 < ntiles) {
            load_tile(ti + 1, buf ^ 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const int base = ti * DT;
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const int cell = 8 * warp + g8;
            const unsigned char* kr = sm.k[buf][cell];
#pragma unroll
            for (int s = 0; s < HD / 16; ++s) {
                uint32_t b0, b1;
                if constexpr (NVFP4) {
                    const uint8_t sc_b = kr[128 + s];
                    const __half2 h0 = nvfp4_decode2_h2(kr[8 * s + c4], sc_b);
                    const __half2 h1 = nvfp4_decode2_h2(kr[8 * s + c4 + 4], sc_b);
                    b0 = *reinterpret_cast<const uint32_t*>(&h0);
                    b1 = *reinterpret_cast<const uint32_t*>(&h1);
                } else {
                    const float sclr = __half2float(__ushort_as_half(sm.ks[buf][cell][s / 4]));
                    const float scl = isfinite(sclr) ? sclr : 0.0f;
                    const ushort w0 = *reinterpret_cast<const ushort*>(kr + 16 * s + 2 * c4);
                    const ushort w1 = *reinterpret_cast<const ushort*>(kr + 16 * s + 2 * c4 + 8);
                    b0 = pack_h2((float) (int8_t) (w0 & 0xff) * scl, (float) (int8_t) (w0 >> 8) * scl);
                    b1 = pack_h2((float) (int8_t) (w1 & 0xff) * scl, (float) (int8_t) (w1 >> 8) * scl);
                }
                mma_16816(sc, qa[s], b0, b1);
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = g8 + ((e >> 1) << 3), col = 8 * warp + 2 * c4 + (e & 1);
            if (row < G) {
                const bool valid = base + col < n_here && sm.row[base + col] >= 0;
                sm.s[row][col] = valid ? sc[e] * a.scale : -FLT_MAX;
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int h = warp + 8 * j;
            if (h >= G) continue;
            const float x0 = sm.s[h][lane], x1 = sm.s[h][lane + 32];
            const bool v0 = base + lane < n_here && sm.row[base + lane] >= 0;
            const bool v1 = base + lane + 32 < n_here && sm.row[base + lane + 32] >= 0;
            const float m_new = fmaxf(m_run[j], warp_max(fmaxf(x0, x1)));
            const float p0 = v0 ? __expf(x0 - m_new) : 0.0f, p1 = v1 ? __expf(x1 - m_new) : 0.0f;
            const float alpha = m_new == m_run[j] ? 1.0f : __expf(m_run[j] - m_new);
            l_run[j] = l_run[j] * alpha + warp_sum(p0 + p1);
            m_run[j] = m_new;
            sm.p[h][lane] = __float2half(p0);
            sm.p[h][lane + 32] = __float2half(p1);
            if (lane == 0) sm.alpha[h] = alpha;
        }
        __syncthreads();
        const float alA = sm.alpha[g8], alB = g8 + 8 < G ? sm.alpha[g8 + 8] : 1.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o[nt][0] *= alA; o[nt][1] *= alA; o[nt][2] *= alB; o[nt][3] *= alB;
        }
#pragma unroll
        for (int ks = 0; ks < DT / 16; ++ks) {
            uint32_t pa[4];
            pa[0] = *reinterpret_cast<const uint32_t*>(&sm.p[g8][16 * ks + 2 * c4]);
            pa[1] = *reinterpret_cast<const uint32_t*>(&sm.p[g8 + 8][16 * ks + 2 * c4]);
            pa[2] = *reinterpret_cast<const uint32_t*>(&sm.p[g8][16 * ks + 2 * c4 + 8]);
            pa[3] = *reinterpret_cast<const uint32_t*>(&sm.p[g8 + 8][16 * ks + 2 * c4 + 8]);
            const int ca = 16 * ks + 2 * c4;
            if constexpr (NVFP4) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dim = 32 * warp + 8 * nt + g8;
                    const int sub = dim >> 4, bi = dim >> 1, hi_nib = dim & 1;
                    float a0, b0f, a1, b1f, a8, b8f, a9, b9f;
                    nvfp4_decode2_f32(sm.v[buf][ca][bi], sm.v[buf][ca][128 + sub], a0, b0f, a.v_h16_mul);
                    nvfp4_decode2_f32(sm.v[buf][ca + 1][bi], sm.v[buf][ca + 1][128 + sub], a1, b1f, a.v_h16_mul);
                    nvfp4_decode2_f32(sm.v[buf][ca + 8][bi], sm.v[buf][ca + 8][128 + sub], a8, b8f, a.v_h16_mul);
                    nvfp4_decode2_f32(sm.v[buf][ca + 9][bi], sm.v[buf][ca + 9][128 + sub], a9, b9f, a.v_h16_mul);
                    const float v0 = hi_nib ? b0f : a0, v1 = hi_nib ? b1f : a1;
                    const float v2 = hi_nib ? b8f : a8, v3 = hi_nib ? b9f : a9;
                    mma_16816(o[nt], pa, pack_h2(v0, v1), pack_h2(v2, v3));
                }
            } else {
                auto fin_sc = [](uint16_t b) {
                    const float v = __half2float(__ushort_as_half(b));
                    return isfinite(v) ? v : 0.0f;
                };
                const float vs0 = fin_sc(sm.vs[buf][ca][warp >> 1]),
                            vs1 = fin_sc(sm.vs[buf][ca + 1][warp >> 1]),
                            vs2 = fin_sc(sm.vs[buf][ca + 8][warp >> 1]),
                            vs3 = fin_sc(sm.vs[buf][ca + 9][warp >> 1]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dim = 32 * warp + 8 * nt + g8;
                    const float v0 = (float) (int8_t) sm.v[buf][ca][dim] * vs0, v1 = (float) (int8_t) sm.v[buf][ca + 1][dim] * vs1,
                                v2 = (float) (int8_t) sm.v[buf][ca + 8][dim] * vs2, v3 = (float) (int8_t) sm.v[buf][ca + 9][dim] * vs3;
                    mma_16816(o[nt], pa, pack_h2(v0, v1), pack_h2(v2, v3));
                }
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (warp + 8 * j < G) {
                part_m[slot * G + warp + 8 * j] = m_run[j];
                part_l[slot * G + warp + 8 * j] = l_run[j];
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dim = 32 * warp + 8 * nt + 2 * c4;
        *reinterpret_cast<float2*>(&part_acc[((size_t) slot * G + g8) * HD + dim]) = make_float2(o[nt][0], o[nt][1]);
        if (g8 + 8 < G)
            *reinterpret_cast<float2*>(&part_acc[((size_t) slot * G + g8 + 8) * HD + dim]) = make_float2(o[nt][2], o[nt][3]);
    }
}

template <int G = 12>
__global__ void __launch_bounds__(THREADS) draft_merge(AttnArgs a) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[WARPS], s_L[4];
    __shared__ __align__(16) float sacc[4][HD];
    pdl_launch_dependents();
    pdl_wait();
    const int h = blockIdx.x, qi = blockIdx.y;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int n_ids = __ldg(a.steps + (size_t) qi * kStepCount + kStepWidth);
    const int chunk_cells = DT * draft_tpc(n_ids);
    const int nc = min(a.n_chunks, (n_ids + chunk_cells - 1) / chunk_cells);
    const int kvh = h / G, hl = h % G;
    const int t = threadIdx.x;
    float mx = -FLT_MAX;
    for (int c = t; c < nc; c += THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl];
        s_w[c] = m;
        s_l[c] = part_l[slot * G + hl];
        mx = fmaxf(mx, m);
    }
    mx = warp_max(mx);
    if ((t & 31) == 0) s_red[t >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) M = fmaxf(M, s_red[w]);
    for (int c = t; c < nc; c += THREADS) {
        const float m = s_w[c];
        s_w[c] = m == -FLT_MAX ? -1.0f : __expf(m - M);
    }
    __syncthreads();
    const int dg = t & 63, cg = t >> 6;
    const size_t cs = (size_t) G * HD;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + 4 * dg;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float L = 0.0f;
#pragma unroll 8
    for (int c = cg; c < nc; c += 4) {
        const float w = s_w[c];
        if (w < 0.0f) continue;
        const float4 v = *reinterpret_cast<const float4*>(pa + (size_t) c * cs);
        acc.x = fmaf(v.x, w, acc.x); acc.y = fmaf(v.y, w, acc.y); acc.z = fmaf(v.z, w, acc.z); acc.w = fmaf(v.w, w, acc.w);
        L = fmaf(s_l[c], w, L);
    }
    *reinterpret_cast<float4*>(&sacc[cg][4 * dg]) = acc;
    if (dg == 0) s_L[cg] = L;
    __syncthreads();
    const float Lt = s_L[0] + s_L[1] + s_L[2] + s_L[3];
    const float tot = (sacc[0][t] + sacc[1][t]) + (sacc[2][t] + sacc[3][t]);
    const int n_head = a.n_kv_heads * G;
    const float o = Lt > 0.0f ? tot / Lt : 0.0f;
    a.attn[((size_t) qi * n_head + h) * HD + t] = o;
    if (a.attn_gated != nullptr) {
        const float raw = a.q_full[((size_t) qi * n_head + h) * 2 * HD + HD + t];
        const float gv = gate_fast(o, raw);
        a.attn_gated[((size_t) qi * n_head + h) * HD + t] = gv;
        if (a.xq != nullptr) q8_1_store_fm(gv, static_cast<Q81Fm*>(a.xq), (((size_t) qi * n_head + h) * HD + t) / 32, t & 31);
    }
}

// Both INT8 (39.5 KiB) and NVFP4 (24.75 KiB) fit 2 CTAs per SM comfortably within 99 KiB opt-in shared memory.
template <int KV_MODE, bool SEG, int G = 12>
__global__ void __launch_bounds__(THREADS, (KV_MODE == 1 || KV_MODE == 6) ? 2 : 1) attn_chunk_v2(AttnArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    pdl_launch_dependents();
    pdl_wait();
    attn_chunk_dev<KV_MODE, SEG, G>(a, blockIdx.x, blockIdx.y, blockIdx.z, *reinterpret_cast<ChunkSmem<KV_MODE, G>*>(smem_raw));
}

template <int G = 12>
__global__ void __launch_bounds__(THREADS) attn_merge_v2(AttnArgs a) {
    extern __shared__ __align__(16) float msm[];
    pdl_launch_dependents();
    pdl_wait();
    attn_merge_dev<G>(a, blockIdx.x, blockIdx.y, msm, msm + a.n_chunks, msm + 2 * a.n_chunks);
}

bool a16(const void* p) { return ((uintptr_t) p & 15) == 0; }
int kv_mode_of(const QsaAttnPools& p) {
    if (p.k_q4 != nullptr || p.v_q4 != nullptr) {
        if (!(p.k_q4 != nullptr && p.v_q4 != nullptr && a16(p.k_q4) && a16(p.v_q4))) return -1;
        return p.nvfp4 ? 6 : 5;
    }
    if (p.k_q != nullptr)
        return (p.v_q != nullptr && p.k_scale != nullptr && p.v_scale != nullptr && a16(p.k_q) && a16(p.v_q) &&
                ((uintptr_t) p.k_scale & 7) == 0 && ((uintptr_t) p.v_scale & 7) == 0) ? 1 : -1;
    return (p.k_pool != nullptr && p.v_pool != nullptr && a16(p.k_pool) && a16(p.v_pool)) ? 0 : -1;
}

template <int MODE, int G = 12> void opt_in(void (*kernel)(AttnArgs), size_t bytes) {
    static std::atomic<bool> done[64];
    const int dev = opt_in_device("qsa_dec_attn");
    if (!done[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes), "qsa_dec_attn");
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        done[dev].store(true, std::memory_order_release);
    }
}

bool qsa_g_supported(const QsaShapes& s) {
    return s.n_head_kv > 0 && (s.n_head == 8 * s.n_head_kv || s.n_head == 12 * s.n_head_kv);
}

template <int G>
void launch_qsa_dec_attn_g(int mode, AttnArgs& a, const QsaShapes& s, int64_t n_q, int64_t cap, cudaStream_t st,
                           void* merge_after, bool allow_tc) {
    const dim3 grid((unsigned) a.n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    const bool use_tc = (n_q == 1 && cap >= 8192) || (allow_tc && cap >= 512);
    if (mode == 6 && use_tc) {
        a.chunk = 0;
        constexpr size_t bytes = sizeof(DSmem<true>);
        opt_in<10, G>(draft_attn_chunk<G, true>, bytes);
        launch_pdl(draft_attn_chunk<G, true>, grid, dim3(DTHREADS), bytes, st, a);
    } else if (mode == 6) {
        constexpr size_t bytes = sizeof(ChunkSmem<6, G>);
        opt_in<6, G>(attn_chunk_v2<6, false, G>, bytes);
        launch_pdl(attn_chunk_v2<6, false, G>, grid, dim3(THREADS), bytes, st, a);
    } else if (mode == 5) {
        constexpr size_t bytes = sizeof(ChunkSmem<5, G>);
        opt_in<5, G>(attn_chunk_v2<5, false, G>, bytes);
        launch_pdl(attn_chunk_v2<5, false, G>, grid, dim3(THREADS), bytes, st, a);
    } else if (mode == 1 && use_tc) {
        a.chunk = 0;
        constexpr size_t bytes = sizeof(DSmem<false>);
        opt_in<9, G>(draft_attn_chunk<G, false>, bytes);
        launch_pdl(draft_attn_chunk<G, false>, grid, dim3(DTHREADS), bytes, st, a);
    } else if (mode == 1) {
        constexpr size_t bytes = sizeof(ChunkSmem<1, G>);
        opt_in<1, G>(attn_chunk_v2<1, false, G>, bytes);
        launch_pdl(attn_chunk_v2<1, false, G>, grid, dim3(THREADS), bytes, st, a);
    } else {
        constexpr size_t bytes = sizeof(ChunkSmem<0, G>);
        opt_in<0, G>(attn_chunk_v2<0, false, G>, bytes);
        launch_pdl(attn_chunk_v2<0, false, G>, grid, dim3(THREADS), bytes, st, a);
    }
    const size_t mbytes = (size_t) (2 * a.n_chunks + WARPS) * sizeof(float);
    if (merge_after != nullptr) cudaStreamWaitEvent(st, (cudaEvent_t) merge_after, 0);
    if (a.chunk == 0) launch_pdl(draft_merge<G>, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(THREADS), mbytes, st, a);
    else launch_pdl(attn_merge_v2<G>, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(THREADS), mbytes, st, a);
}

template <int G>
void launch_qsa_dec_attn_seg_g(int kv_mode, AttnArgs& a, const QsaShapes& s, int64_t n_q, int64_t cap,
                               cudaStream_t st, bool allow_tc) {
    const dim3 grid((unsigned) a.n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    const bool use_tc = allow_tc && cap >= 512;
    if (kv_mode == 6 && use_tc) {
        a.chunk = 0;
        constexpr size_t bytes = sizeof(DSmem<true>);
        opt_in<12, G>(draft_attn_chunk<G, true, true>, bytes);
        launch_pdl(draft_attn_chunk<G, true, true>, grid, dim3(DTHREADS), bytes, st, a);
    } else if (kv_mode == 1 && use_tc) {
        a.chunk = 0;
        constexpr size_t bytes = sizeof(DSmem<false>);
        opt_in<11, G>(draft_attn_chunk<G, false, true>, bytes);
        launch_pdl(draft_attn_chunk<G, false, true>, grid, dim3(DTHREADS), bytes, st, a);
    } else if (kv_mode == 1) {
        constexpr size_t bytes = sizeof(ChunkSmem<1, G>);
        opt_in<2, G>(attn_chunk_v2<1, true, G>, bytes);
        launch_pdl(attn_chunk_v2<1, true, G>, grid, dim3(THREADS), bytes, st, a);
    } else if (kv_mode == 6) {
        constexpr size_t bytes = sizeof(ChunkSmem<6, G>);
        opt_in<8, G>(attn_chunk_v2<6, true, G>, bytes);
        launch_pdl(attn_chunk_v2<6, true, G>, grid, dim3(THREADS), bytes, st, a);
    } else {
        constexpr size_t bytes = sizeof(ChunkSmem<0, G>);
        opt_in<3, G>(attn_chunk_v2<0, true, G>, bytes);
        launch_pdl(attn_chunk_v2<0, true, G>, grid, dim3(THREADS), bytes, st, a);
    }
    const size_t mbytes = (size_t) (2 * a.n_chunks + WARPS) * sizeof(float);
    if (a.chunk == 0) launch_pdl(draft_merge<G>, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(THREADS), mbytes, st, a);
    else launch_pdl(attn_merge_v2<G>, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(THREADS), mbytes, st, a);
}

}  // namespace

bool qsa_dec_tc_enabled() {
    static basalt::platform::EnvLatch latch([] {
        return basalt::platform::env_bool("BASALT_QSA_DEC_TC", false);
    });
    return latch.get();   // opt-in via BASALT_QSA_DEC_TC=1 to preserve bitwise FP32 decode/verify contract by default
}

bool qsa_dec_attn_supported(const QsaAttnPools& pools, const QsaShapes& s) {
    return s.head_dim == HD && qsa_g_supported(s) && kv_mode_of(pools) >= 0 &&
           pools.page_table != nullptr;
}

void qsa_dec_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                  const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, const float* q_full,
                  float* attn_gated, void* xq, void* merge_after, bool allow_tc) {
    if (n_q <= 0) return;
    if (!qsa_dec_attn_supported(pools, s) || cap <= 0 || !scratch || !ids || !steps || n_q > 65535) {
        basalt::log::error("basalt", "qsa_dec_attn: unsupported geometry, pools or buffers");
        std::exit(1);
    }
    const int mode = kv_mode_of(pools);
    AttnArgs a;
    a.q = q; a.p = pools; a.ids = ids; a.steps = steps;
    a.n_kv_heads = (int) s.n_head_kv; a.page_size = (int) s.page_size;
    a.n_chunks = (int) ((cap + CHUNK - 1) / CHUNK); a.cap = (int) cap;
    a.stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    a.scale = 1.0f / sqrtf((float) HD);
    a.scratch = scratch; a.attn = attn;
    a.q_full = attn_gated != nullptr ? q_full : nullptr;
    a.attn_gated = q_full != nullptr ? attn_gated : nullptr;
    cudaStream_t st = (cudaStream_t) stream;
    a.xq = a.attn_gated != nullptr ? xq : nullptr;
    a.v_h16_mul = kv_nvfp4_v_h16_mul();
    if (s.n_head == 8 * s.n_head_kv) launch_qsa_dec_attn_g<8>(mode, a, s, n_q, cap, st, merge_after, allow_tc);
    else launch_qsa_dec_attn_g<12>(mode, a, s, n_q, cap, st, merge_after, allow_tc);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_dec_attn: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_dec_attn_seg(const float* q, const QsaSegTable& t, int kv_mode, const int32_t* ids, const int32_t* steps,
                      int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream,
                      const float* q_full, float* attn_gated, void* xq, bool allow_tc) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || !qsa_g_supported(s) || cap <= 0 || !scratch || !ids || !steps ||
        n_q > 65535 || t.n_rows < n_q) {
        basalt::log::error("basalt", "qsa_dec_attn_seg: unsupported geometry, table or buffers");
        std::exit(1);
    }
    if (kv_mode != 0 && kv_mode != 1 && kv_mode != 6) {
        basalt::log::error("basalt", "qsa_dec_attn_seg: unsupported kv_mode %d (0 fp16, 1 int8, 6 nvfp4)", kv_mode);
        std::exit(1);
    }
    AttnArgs a;
    a.q = q; a.tab = t; a.ids = ids; a.steps = steps;
    a.n_kv_heads = (int) s.n_head_kv; a.page_size = (int) s.page_size;
    a.n_chunks = (int) ((cap + CHUNK - 1) / CHUNK); a.cap = (int) cap;
    a.stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    a.scale = 1.0f / sqrtf((float) HD);
    a.scratch = scratch; a.attn = attn;
    a.q_full = attn_gated != nullptr ? q_full : nullptr;
    a.attn_gated = q_full != nullptr ? attn_gated : nullptr;
    cudaStream_t st = (cudaStream_t) stream;
    a.xq = a.attn_gated != nullptr ? xq : nullptr;
    a.v_h16_mul = kv_nvfp4_v_h16_mul();
    if (s.n_head == 8 * s.n_head_kv) launch_qsa_dec_attn_seg_g<8>(kv_mode, a, s, n_q, cap, st, allow_tc);
    else launch_qsa_dec_attn_seg_g<12>(kv_mode, a, s, n_q, cap, st, allow_tc);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_dec_attn_seg: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
