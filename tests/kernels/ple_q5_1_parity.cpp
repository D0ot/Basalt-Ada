// Synthetic Q5_1 and Q8_0 PLE tables through PleTable: every element against an independent bit-level decode.
//   1. Q5_1 (type 7, 160-dim): asymmetric value = d * code + m with code 0..31 (no -16 offset) and m an fp16 min.
//   2. Q8_0 (type 8, both 128-dim Qwen4-35B-A3B and 160-dim Flash-Next): symmetric value = d * int8_code, with
//      136-byte (128-dim) and 170-byte (160-dim) row strides that deliberately straddle 4 KiB Direct-I/O page
//      boundaries (e.g. row 30 * 136 = 4080 crosses byte 4096), plus subnormal/zero/negative fp16 scales and
//      16-token dual-slot gather_batch / prefetch_batch / warm_rows + gather_rows paths.
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = basalt::kernels;

constexpr uint32_t kTypeQ5_1 = 7;
constexpr uint32_t kTypeQ8_0 = 8;
constexpr uint32_t kRows = 4096;
constexpr int kBlocks160 = k::PLE_HEAD_DIM / 32;

template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const auto* p = (const uint8_t*) &v;
    b.insert(b.end(), p, p + sizeof(T));
}

// An independent read of an fp16 scale (including subnormals and signed zero): fields decoded by hand.
float half_value(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float sign = (h & 0x8000) ? -1.0f : 1.0f;
    return e == 0 ? sign * std::ldexp((float) m, -24) : sign * std::ldexp((float) (m + 1024), e - 25);
}

bool same(float got, float want) {
    if (std::isnan(want) || std::isnan(got)) return std::isnan(want) && std::isnan(got);
    return std::fabs((double) got - (double) want) <= 1e-6 * (std::fabs((double) want) + 1e-30);
}

// =================================================================================================
// Part 1: Q5_1 (160-dim)
// =================================================================================================
struct RowSpecQ51 {
    uint16_t d[kBlocks160];
    uint16_t m[kBlocks160];
    int code[k::PLE_HEAD_DIM];
};

RowSpecQ51 row_spec_q51(uint32_t row) {
    RowSpecQ51 s{};
    const uint16_t one = 0x3C00, neg1 = 0xBC00, half = 0x3800;
    auto fill_dm = [&](uint16_t d, uint16_t m) {
        for (int b = 0; b < kBlocks160; ++b) {
            s.d[b] = d;
            s.m[b] = m;
        }
    };
    switch (row) {
    case 0: fill_dm(one, 0x0000); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = 0; break;
    case 1: fill_dm(one, 0x0000); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = 31; break;
    case 2: fill_dm(one, 0x0000); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = i & 31; break;
    case 3: fill_dm(one, one); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = 0; break;
    case 4: fill_dm(one, neg1); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = 31; break;
    case 5: fill_dm(neg1, 0x0000); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = 0; break;
    case 6: fill_dm(neg1, neg1); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = (i & 1) ? 31 : 0; break;
    case 7: fill_dm(0x0400, 0x0000); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = 31; break;
    case 8: fill_dm(0x2400, 0x2400); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = (i * 7) & 31; break;
    case 9: fill_dm(one, 0x8000); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = i % 32; break;
    case 10: fill_dm(0x0000, one); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = 31; break;
    case 11: fill_dm(0x0000, 0x0000); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = i & 31; break;
    case 12: fill_dm(one, 0x0000); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = 16 + (i & 15); break;
    case 13: fill_dm(one, 0x0000); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = (i % 32) < 16 ? 31 : 0; break;
    case 14: fill_dm(0x7BFF, 0xC800); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = 31; break;
    case 15: fill_dm(0x0400, half); for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = (i & 1) ? 0 : 31; break;
    default: {
        std::mt19937 rng(row * 2654435761u + 11u);
        for (int b = 0; b < kBlocks160; ++b) {
            s.d[b] = (uint16_t) (0x2000 + rng() % 0x2000);
            s.m[b] = (uint16_t) (0x2000 + rng() % 0x2000);
            if (rng() & 1) s.d[b] |= 0x8000;
            if (rng() & 3) s.m[b] |= 0x8000;
        }
        for (int i = 0; i < k::PLE_HEAD_DIM; ++i) s.code[i] = (int) (rng() & 31);
        break;
    }
    }
    return s;
}

void put_row_q51(std::vector<uint8_t>& b, const RowSpecQ51& s) {
    for (int blk = 0; blk < kBlocks160; ++blk) {
        put<uint16_t>(b, s.d[blk]);
        put<uint16_t>(b, s.m[blk]);
        uint32_t h = 0;
        for (int i = 0; i < 32; ++i)
            if (s.code[blk * 32 + i] & 16) h |= 1u << i;
        for (int k2 = 0; k2 < 4; ++k2) put<uint8_t>(b, (uint8_t) (h >> (8 * k2)));
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = (uint8_t) (s.code[blk * 32 + j] & 15);
            const uint8_t hi = (uint8_t) (s.code[blk * 32 + j + 16] & 15);
            put<uint8_t>(b, (uint8_t) (lo | (hi << 4)));
        }
    }
}

float want_q51(const RowSpecQ51& s, int i) {
    return (float) s.code[i] * half_value(s.d[i / 32]) + half_value(s.m[i / 32]);
}

bool write_gguf_q51(const std::string& path, const std::vector<RowSpecQ51>& specs) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);
    put<uint64_t>(b, 0);
    const std::string name = "per_layer_token_embd.weight";
    put<uint64_t>(b, name.size());
    b.insert(b.end(), name.begin(), name.end());
    put<uint32_t>(b, 2);
    put<uint64_t>(b, k::PLE_HEAD_DIM);
    put<uint64_t>(b, kRows);
    put<uint32_t>(b, kTypeQ5_1);
    put<uint64_t>(b, 0);
    b.resize((b.size() + 31) / 32 * 32);
    for (uint32_t r = 0; r < kRows; ++r) put_row_q51(b, specs[r]);
    std::ofstream out(path, std::ios::binary);
    out.write((const char*) b.data(), (std::streamsize) b.size());
    return out.good();
}

void check_rows_q51(const k::PleTable& table, const char* what, const std::vector<uint32_t>& rows,
                    const std::vector<RowSpecQ51>& specs, long long& checked, int& bad) {
    for (uint32_t r : rows) {
        float got[k::PLE_HEAD_DIM];
        table.read_row(r, got);
        for (int i = 0; i < k::PLE_HEAD_DIM; ++i) {
            ++checked;
            const float want = want_q51(specs[r], i);
            if (!same(got[i], want)) {
                if (bad < 8)
                    std::fprintf(stderr, "%s Q5_1 row %u element %d: got %g, want %g\n", what, r, i,
                                 (double) got[i], (double) want);
                ++bad;
            }
        }
    }
}

int run_q5_1_suite() {
    const std::string path = (std::filesystem::temp_directory_path() / "ple_q5_1_parity.gguf").string();
    std::vector<RowSpecQ51> specs(kRows);
    for (uint32_t r = 0; r < kRows; ++r) specs[r] = row_spec_q51(r);
    if (!write_gguf_q51(path, specs)) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return 2;
    }
    long long checked = 0;
    int bad = 0;

    std::vector<uint32_t> probes;
    for (uint32_t r = 0; r < 16; ++r) probes.push_back(r);
    probes.push_back(kRows - 1);
    std::mt19937 rng(7);
    for (int i = 0; i < 64; ++i) probes.push_back(rng() % kRows);

    std::string err;
    k::PleTable table;
    k::PleIoOptions mo;
    mo.mode = k::PleIo::Mmap;
    if (!table.open(path, err, mo)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    if (std::strcmp(table.format(), "Q5_1") != 0 || table.rows() != kRows) {
        std::fprintf(stderr, "open gave %s x %llu, expected Q5_1 x %u\n", table.format(),
                     (unsigned long long) table.rows(), kRows);
        return 1;
    }
    check_rows_q51(table, "mapped", probes, specs, checked, bad);

    uint32_t batch[k::PLE_N_HEADS];
    for (int h = 0; h < k::PLE_N_HEADS; ++h) batch[h] = probes[(h * 5) % probes.size()];
    std::vector<float> out(k::PLE_N_HEADS * k::PLE_HEAD_DIM);
    if (!table.issue(batch) || !table.collect(out.data(), err)) {
        std::fprintf(stderr, "issue/collect: %s\n", err.c_str());
        return 1;
    }
    for (int h = 0; h < k::PLE_N_HEADS; ++h)
        for (int i = 0; i < k::PLE_HEAD_DIM; ++i) {
            ++checked;
            if (!same(out[h * k::PLE_HEAD_DIM + i], want_q51(specs[batch[h]], i))) {
                if (bad < 8) std::fprintf(stderr, "batch row %u element %d differs\n", batch[h], i);
                ++bad;
            }
        }
    table.close();

    k::PleTable direct;
    k::PleIoOptions dopt;
    dopt.mode = k::PleIo::Direct;
    dopt.cache_rows = 1u << 16;
    if (!direct.open(path, err, dopt)) {
        std::fprintf(stderr, "direct open: %s\n", err.c_str());
        return 1;
    }
    check_rows_q51(direct, "direct", probes, specs, checked, bad);
    direct.close();

    std::filesystem::remove(path);
    std::printf("Q5_1 PLE parity (160-dim): %u-row synthetic table, %lld elements checked, %s\n", kRows, checked,
                bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}

// =================================================================================================
// Part 2: Q8_0 (both 128-dim Qwen4-35B-A3B and 160-dim Flash-Next, Mmap + Direct + 16-token batch)
// =================================================================================================
struct RowSpecQ80 {
    int head_dim = 128;
    uint16_t d[kBlocks160] = {};
    int8_t qs[k::PLE_HEAD_DIM] = {};
};

RowSpecQ80 row_spec_q80(uint32_t row, int head_dim) {
    RowSpecQ80 s{};
    s.head_dim = head_dim;
    const int nblk = head_dim / 32;
    const uint16_t one = 0x3C00, neg1 = 0xBC00;
    auto fill_d = [&](uint16_t d) {
        for (int b = 0; b < nblk; ++b) s.d[b] = d;
    };
    switch (row) {
    case 0: fill_d(one); for (int i = 0; i < head_dim; ++i) s.qs[i] = 0; break;
    case 1: fill_d(one); for (int i = 0; i < head_dim; ++i) s.qs[i] = 127; break;
    case 2: fill_d(one); for (int i = 0; i < head_dim; ++i) s.qs[i] = -128; break;
    case 3: fill_d(neg1); for (int i = 0; i < head_dim; ++i) s.qs[i] = (int8_t) ((i & 1) ? 127 : -128); break;
    case 4: fill_d(0x0000); for (int i = 0; i < head_dim; ++i) s.qs[i] = 99; break;          // +0.0 scale
    case 5: fill_d(0x8000); for (int i = 0; i < head_dim; ++i) s.qs[i] = -99; break;         // -0.0 scale
    case 6: fill_d(0x0001); for (int i = 0; i < head_dim; ++i) s.qs[i] = 127; break;         // smallest fp16 subnormal
    case 7: fill_d(0x03FF); for (int i = 0; i < head_dim; ++i) s.qs[i] = -127; break;        // largest fp16 subnormal
    case 8: fill_d(0x8155); for (int i = 0; i < head_dim; ++i) s.qs[i] = (int8_t) (i - 64); break; // negative subnormal
    case 9: fill_d(0x0400); for (int i = 0; i < head_dim; ++i) s.qs[i] = (int8_t) (i % 127); break; // smallest normal
    case 10: fill_d(0x7BFF); for (int i = 0; i < head_dim; ++i) s.qs[i] = (int8_t) ((i % 3) - 1); break; // max finite d
    default: {
        std::mt19937 rng(row * 2246822519u + (uint32_t) head_dim * 31u);
        for (int b = 0; b < nblk; ++b) {
            // Mix subnormal (12.5%) and normal scales with both signs.
            s.d[b] = (rng() % 8 == 0) ? (uint16_t) (1 + rng() % 0x03FE) : (uint16_t) (0x1800 + rng() % 0x2800);
            if (rng() & 1) s.d[b] |= 0x8000;
        }
        for (int i = 0; i < head_dim; ++i) s.qs[i] = (int8_t) ((int) (rng() % 256) - 128);
        break;
    }
    }
    return s;
}

void put_row_q80(std::vector<uint8_t>& b, const RowSpecQ80& s) {
    const int nblk = s.head_dim / 32;
    for (int blk = 0; blk < nblk; ++blk) {
        put<uint16_t>(b, s.d[blk]);
        for (int j = 0; j < 32; ++j) put<uint8_t>(b, (uint8_t) s.qs[blk * 32 + j]);
    }
}

float want_q80(const RowSpecQ80& s, int i) {
    return (float) s.qs[i] * half_value(s.d[i / 32]);
}

bool write_gguf_q80(const std::string& path, int head_dim, const std::vector<RowSpecQ80>& specs) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);
    put<uint64_t>(b, 0);
    const std::string name = "per_layer_token_embd.weight";
    put<uint64_t>(b, name.size());
    b.insert(b.end(), name.begin(), name.end());
    put<uint32_t>(b, 2);
    put<uint64_t>(b, (uint64_t) head_dim);
    put<uint64_t>(b, kRows);
    put<uint32_t>(b, kTypeQ8_0);
    put<uint64_t>(b, 0);
    b.resize((b.size() + 31) / 32 * 32);
    for (uint32_t r = 0; r < kRows; ++r) put_row_q80(b, specs[r]);
    std::ofstream out(path, std::ios::binary);
    out.write((const char*) b.data(), (std::streamsize) b.size());
    return out.good();
}

int run_q8_0_suite(int head_dim) {
    const std::string fname = "ple_q8_0_" + std::to_string(head_dim) + "_parity.gguf";
    const std::string path = (std::filesystem::temp_directory_path() / fname).string();
    std::vector<RowSpecQ80> specs(kRows);
    for (uint32_t r = 0; r < kRows; ++r) specs[r] = row_spec_q80(r, head_dim);
    if (!write_gguf_q80(path, head_dim, specs)) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return 2;
    }

    long long checked = 0;
    int bad = 0;
    const uint32_t rb = (uint32_t) (head_dim / 32) * 34u;
    std::vector<uint32_t> probes;
    for (uint32_t r = 0; r < 16; ++r) probes.push_back(r);
    // Explicitly include every row that straddles a 4 KiB Direct-I/O page boundary (assuming 96..256 B GGUF header).
    for (uint32_t r = 16; r < kRows; ++r) {
        const uint32_t off_mod = (96u + r * rb) % 4096u;
        if (off_mod + rb > 4096u) probes.push_back(r);
    }
    probes.push_back(kRows - 1);
    std::mt19937 rng(19u + (uint32_t) head_dim);
    for (int i = 0; i < 64; ++i) probes.push_back(rng() % kRows);

    auto check_row_vec = [&](const char* what, uint32_t r, const float* got) {
        for (int i = 0; i < head_dim; ++i) {
            ++checked;
            const float want = want_q80(specs[r], i);
            if (!same(got[i], want)) {
                if (bad < 8)
                    std::fprintf(stderr, "%s Q8_0(%d) row %u elem %d: got %.9g, want %.9g\n",
                                 what, head_dim, r, i, (double) got[i], (double) want);
                ++bad;
            }
        }
    };

    const int n_embd = k::PLE_N_HEADS * head_dim;
    std::string err;

    // 1. Mmap mode: read_row + issue/collect (16 heads -> n_embd) + 16-token gather_batch
    {
        k::PleTable mapped;
        k::PleIoOptions mo;
        mo.mode = k::PleIo::Mmap;
        if (!mapped.open(path, err, mo)) {
            std::fprintf(stderr, "Q8_0(%d) mmap open: %s\n", head_dim, err.c_str());
            return 1;
        }
        if (std::strcmp(mapped.format(), "Q8_0") != 0 || mapped.rows() != kRows || mapped.head_dim() != head_dim) {
            std::fprintf(stderr, "Q8_0(%d) mmap metadata mismatch: %s x %llu dim=%d\n",
                         head_dim, mapped.format(), (unsigned long long) mapped.rows(), mapped.head_dim());
            return 1;
        }
        std::vector<float> row_buf((size_t) head_dim);
        for (uint32_t r : probes) {
            mapped.read_row(r, row_buf.data());
            check_row_vec("mmap.read_row", r, row_buf.data());
        }
        uint32_t tok_rows[k::PLE_N_HEADS];
        for (int h = 0; h < k::PLE_N_HEADS; ++h) tok_rows[h] = probes[(size_t) (h * 7) % probes.size()];
        std::vector<float> emb((size_t) n_embd);
        if (!mapped.issue(tok_rows) || !mapped.collect(emb.data(), err)) {
            std::fprintf(stderr, "Q8_0(%d) mmap issue/collect: %s\n", head_dim, err.c_str());
            return 1;
        }
        for (int h = 0; h < k::PLE_N_HEADS; ++h)
            check_row_vec("mmap.collect", tok_rows[h], emb.data() + (size_t) h * head_dim);
        mapped.close();
    }

    // 2. Direct mode (with bounded row cache + 16-token dual-slot batch verify gather_batch & gather_rows)
    {
        k::PleTable direct;
        k::PleIoOptions dopt;
        dopt.mode = k::PleIo::Direct;
        dopt.cache_rows = 256;   // small cache so 4096 rows exercise both evictions and cache hits
        if (!direct.open(path, err, dopt)) {
            std::fprintf(stderr, "Q8_0(%d) direct open: %s\n", head_dim, err.c_str());
            return 1;
        }
        std::vector<float> row_buf((size_t) head_dim);
        for (uint32_t r : probes) {
            direct.read_row(r, row_buf.data());
            check_row_vec("direct.read_row", r, row_buf.data());
        }

        // 16-token dual-slot batch (16 tokens x 16 heads = 256 row lookups, with duplicates & page straddles)
        constexpr size_t kBatchT = 16;
        std::vector<uint32_t> batch_keys(kBatchT * k::PLE_N_HEADS);
        for (size_t i = 0; i < batch_keys.size(); ++i)
            batch_keys[i] = probes[(i * 13 + i / k::PLE_N_HEADS) % probes.size()];

        std::vector<float> batch_out(kBatchT * (size_t) n_embd, -999.0f);
        direct.prefetch_batch(batch_keys.data(), kBatchT);
        if (!direct.gather_batch(batch_keys.data(), kBatchT, batch_out.data(), err)) {
            std::fprintf(stderr, "Q8_0(%d) direct gather_batch(T=16): %s\n", head_dim, err.c_str());
            return 1;
        }
        for (size_t t = 0; t < kBatchT; ++t)
            for (int h = 0; h < k::PLE_N_HEADS; ++h)
                check_row_vec("direct.gather_batch16", batch_keys[t * k::PLE_N_HEADS + (size_t) h],
                              batch_out.data() + t * (size_t) n_embd + (size_t) h * head_dim);

        // Prompt-thread path: warm_rows into row cache followed by gather_rows
        std::fill(batch_out.begin(), batch_out.end(), -777.0f);
        if (!direct.warm_rows(batch_keys.data(), kBatchT, err) ||
            !direct.gather_rows(batch_keys.data(), kBatchT, batch_out.data(), err)) {
            std::fprintf(stderr, "Q8_0(%d) direct warm_rows/gather_rows(T=16): %s\n", head_dim, err.c_str());
            return 1;
        }
        for (size_t t = 0; t < kBatchT; ++t)
            for (int h = 0; h < k::PLE_N_HEADS; ++h)
                check_row_vec("direct.gather_rows16", batch_keys[t * k::PLE_N_HEADS + (size_t) h],
                              batch_out.data() + t * (size_t) n_embd + (size_t) h * head_dim);
        direct.close();
    }

    std::filesystem::remove(path);
    std::printf("Q8_0 PLE parity (%d-dim, %u B/row): %u-row synthetic table, %lld elements checked, %s\n",
                head_dim, rb, kRows, checked, bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    int rc = 0;
    rc |= run_q5_1_suite();
    rc |= run_q8_0_suite(128);   // Qwen4-35B-A3B production external Q8_0 Engram (128-dim, 136 B/row)
    rc |= run_q8_0_suite(160);   // Flash-Next 160-dim Q8_0 (170 B/row)
    return rc ? 1 : 0;
}
