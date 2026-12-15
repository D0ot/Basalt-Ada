// include/basalt/kernels/i8p.cuh - the bit-plane layout of the int8 head (the pack's head_i8 rows: 2048 int8 codes a
// row, then one FP32 scale a row after all the codes), as every kernel that reads the head takes it.
//
// A row keeps its 2048 bytes, in tiles of 128 values that keep their 128 bytes (so a [rows][128] tile of the int8 rows and
// of the planes are the same bytes of a row): for every code u = q + 128 of the tile its bits 2..5 (a nibble plane, 16
// bytes a block of 32 values), then its bits 6..7 and then its bits 0..1 (two 2-bit planes, 8 bytes a block).
// A screen reads the first 96 bytes of every tile; the scales are untouched.
#pragma once

#include <cstdint>

namespace basalt::kernels::i8p {

constexpr int kIn = 2048;                 // values a row
constexpr int kBlocks = kIn / 32;
constexpr int kRowBytes = kIn;
constexpr int kTile = 128;                // values (and bytes) a tile
// byte offsets of block b's planes in a row
__host__ __device__ constexpr int nib_at(int b) { return kTile * (b / 4) + 16 * (b % 4); }
__host__ __device__ constexpr int top_at(int b) { return kTile * (b / 4) + 64 + 8 * (b % 4); }
__host__ __device__ constexpr int low_at(int b) { return kTile * (b / 4) + 96 + 8 * (b % 4); }

// The raw words of block b of a row: its four nibble words, its two words of bits 6..7 and of bits 0..1.
struct Block {
    uint4 nib;
    uint2 top, low;
};

namespace detail {
__device__ __forceinline__ void quarter_hi6(uint32_t nib, uint32_t top, int p, uint32_t& h0, uint32_t& h1) {
    const int s = 4 * (p & 1);
    h0 = (nib & 0x0F0F0F0Fu) | (((top >> s) & 0x03030303u) << 4);
    h1 = ((nib >> 4) & 0x0F0F0F0Fu) | (((top >> (s + 2)) & 0x03030303u) << 4);
}
__device__ __forceinline__ void quarter_codes(uint32_t nib, uint32_t top, uint32_t low, int p, int& v0, int& v1) {
    uint32_t h0, h1;
    quarter_hi6(nib, top, p, h0, h1);
    const int s = 4 * (p & 1);
    v0 = (int) (((h0 << 2) | ((low >> s) & 0x03030303u)) ^ 0x80808080u);
    v1 = (int) (((h1 << 2) | ((low >> (s + 2)) & 0x03030303u)) ^ 0x80808080u);
}
}  // namespace detail

// The block's codes u >> 2, one per byte: h[2p] values 8p..8p+3, h[2p + 1] values 8p+4..8p+7.
__device__ __forceinline__ void hi6(const Block& b, uint32_t (&h)[8]) {
    const uint32_t n[4] = {b.nib.x, b.nib.y, b.nib.z, b.nib.w}, t[2] = {b.top.x, b.top.y};
#pragma unroll
    for (int p = 0; p < 4; ++p) detail::quarter_hi6(n[p], t[p >> 1], p, h[2 * p], h[2 * p + 1]);
}

// The block's int8 codes as the int8 row holds them, four a word in the same order as hi6.
__device__ __forceinline__ void codes(const Block& b, uint32_t (&q)[8]) {
    const uint32_t n[4] = {b.nib.x, b.nib.y, b.nib.z, b.nib.w}, t[2] = {b.top.x, b.top.y}, l[2] = {b.low.x, b.low.y};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int v0, v1;
        detail::quarter_codes(n[p], t[p >> 1], l[p >> 1], p, v0, v1);
        q[2 * p] = (uint32_t) v0;
        q[2 * p + 1] = (uint32_t) v1;
    }
}

}  // namespace basalt::kernels::i8p
