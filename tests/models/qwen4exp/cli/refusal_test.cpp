// Host-only unit tests for the --ablate refusal-direction bank GGUF parser and float64 normalization.
#include "models/qwen4exp/cli/refusal_parse.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %-68s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T>
void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}

void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct TensorSpec {
    std::string name;
    uint32_t type = 0;  // F32
    std::vector<float> values;
    uint64_t custom_offset = UINT64_MAX;
};

struct TempGguf {
    std::filesystem::path path;
    ~TempGguf() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

TempGguf write_bank(const char* tag, const std::vector<std::pair<std::string, std::string>>& kvs,
                    const std::vector<TensorSpec>& tensors, bool truncate = false) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);  // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, tensors.size());
    put<uint64_t>(b, kvs.size());
    for (const auto& [k, v] : kvs) {
        put_str(b, k);
        put<uint32_t>(b, 8);  // GGUF_TYPE_STRING
        put_str(b, v);
    }
    std::vector<uint64_t> offsets;
    uint64_t cursor = 0;
    for (const auto& t : tensors) {
        const uint64_t off = t.custom_offset == UINT64_MAX ? cursor : t.custom_offset;
        offsets.push_back(off);
        put_str(b, t.name);
        put<uint32_t>(b, 1);  // n_dims
        put<uint64_t>(b, t.values.size());
        put<uint32_t>(b, t.type);
        put<uint64_t>(b, off);
        const uint64_t end = off + t.values.size() * sizeof(float);
        cursor = std::max(cursor, (end + 31) / 32 * 32);
    }
    const size_t data_start = (b.size() + 31) / 32 * 32;
    const size_t data_len = truncate ? (cursor > 4 ? (size_t) cursor - 4 : 0) : (size_t) cursor;
    b.resize(data_start + data_len, 0);
    for (size_t i = 0; i < tensors.size(); ++i) {
        const size_t pos = data_start + (size_t) offsets[i];
        const size_t nbytes = tensors[i].values.size() * sizeof(float);
        if (pos + nbytes <= b.size()) std::memcpy(b.data() + pos, tensors[i].values.data(), nbytes);
    }
    const auto p = std::filesystem::temp_directory_path() / (std::string("qwen4exp_refusal_test_") + tag + ".gguf");
    std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return TempGguf{p};
}

}  // namespace

int main() {
    using basalt::models::qwen4exp::cli::parse_refusal_bank;
    constexpr int64_t L = 4, N = 4;
    std::vector<float> dir, scales;
    int steered = 0;
    std::string err;

    std::printf("qwen4exp_refusal_test\n");

    // 1. Valid bank: layer 0 & layer >= L ignored, zero layer unsteered, nonzero layers unit-normalized in fp64.
    {
        auto f = write_bank("valid",
                            {{"general.architecture", "controlvector"}, {"controlvector.model_hint", "qwen4exp"}},
                            {
                                {"direction.0", 0, {1.f, 2.f, 3.f, 4.f}},
                                {"direction.1", 0, {3.f, 4.f, 0.f, 0.f}},
                                {"direction.2", 0, {0.f, 0.f, 0.f, 0.f}},
                                {"direction.3", 0, {1e-20f, 1e-20f, 1e-20f, 1e-20f}},  // tests fp64 norm (fp32 sq underflows)
                                {"direction.9", 0, {5.f, 6.f, 7.f, 8.f}},
                            });
        const bool ok = parse_refusal_bank(f.path.string(), L, N, dir, scales, steered, err);
        check(ok && steered == 2, "valid bank parses two nonzero layers (layer 0, 2, 9 skipped)");
        check(ok && scales[0] == 0.f && scales[1] == 1.f && scales[2] == 0.f && scales[3] == 1.f,
              "steered scales set only on nonzero layers 1 and 3");
        check(ok && std::fabs(dir[1 * N + 0] - 0.6f) < 1e-6f && std::fabs(dir[1 * N + 1] - 0.8f) < 1e-6f,
              "layer 1 normalized to exact (0.6, 0.8, 0, 0)");
        check(ok && std::fabs(dir[3 * N + 0] - 0.5f) < 1e-6f && std::fabs(dir[3 * N + 3] - 0.5f) < 1e-6f,
              "layer 3 tiny components normalized accurately via float64");
    }

    // 2. Wrong architecture rejected.
    {
        auto f = write_bank("bad_arch", {{"general.architecture", "qwen4exp"}}, {{"direction.1", 0, {1.f, 0.f, 0.f, 0.f}}});
        check(!parse_refusal_bank(f.path.string(), L, N, dir, scales, steered, err) &&
                  err.find("controlvector") != std::string::npos,
              "non-controlvector architecture is rejected");
    }

    // 3. Wrong model_hint rejected.
    {
        auto f = write_bank("bad_hint",
                            {{"general.architecture", "controlvector"}, {"controlvector.model_hint", "inkling2"}},
                            {{"direction.1", 0, {1.f, 0.f, 0.f, 0.f}}});
        check(!parse_refusal_bank(f.path.string(), L, N, dir, scales, steered, err) &&
                  err.find("inkling2") != std::string::npos,
              "mismatched controlvector.model_hint is rejected");
    }

    // 4. Inkling 2 maya.ablate.* metadata rejected.
    {
        auto f = write_bank("maya_ablate",
                            {{"general.architecture", "controlvector"}, {"maya.ablate.site", "stream_moe"}},
                            {{"direction.1", 0, {1.f, 0.f, 0.f, 0.f}}});
        check(!parse_refusal_bank(f.path.string(), L, N, dir, scales, steered, err) &&
                  err.find("maya.ablate") != std::string::npos,
              "maya.ablate bank is rejected with clear message");
    }

    // 5. Embedded NUL in tensor name ('direction.1\0junk') rejected.
    {
        std::string nul_name("direction.1\0junk", 16);
        auto f = write_bank("nul_name", {{"general.architecture", "controlvector"}},
                            {{nul_name, 0, {1.f, 0.f, 0.f, 0.f}}});
        check(!parse_refusal_bank(f.path.string(), L, N, dir, scales, steered, err) &&
                  err.find("whole layer number") != std::string::npos,
              "embedded NUL in direction.<layer> suffix is rejected");
    }

    // 6. Duplicate layer via leading zero ('direction.1' + 'direction.01') rejected.
    {
        auto f = write_bank("dup_layer", {{"general.architecture", "controlvector"}},
                            {{"direction.1", 0, {1.f, 0.f, 0.f, 0.f}}, {"direction.01", 0, {0.f, 1.f, 0.f, 0.f}}});
        check(!parse_refusal_bank(f.path.string(), L, N, dir, scales, steered, err) &&
                  err.find("two direction tensors") != std::string::npos,
              "duplicate layer index (direction.1 + direction.01) is rejected");
    }

    // 7. Non-finite element (NaN) rejected.
    {
        auto f = write_bank("nan_val", {{"general.architecture", "controlvector"}},
                            {{"direction.1", 0, {1.f, std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f}}});
        check(!parse_refusal_bank(f.path.string(), L, N, dir, scales, steered, err) &&
                  err.find("non-finite") != std::string::npos,
              "non-finite direction element is rejected");
    }

    // 8. Misaligned float offset rejected.
    {
        auto f = write_bank("misaligned", {{"general.architecture", "controlvector"}},
                            {{"direction.1", 0, {1.f, 0.f, 0.f, 0.f}, 2}});
        check(!parse_refusal_bank(f.path.string(), L, N, dir, scales, steered, err) &&
                  err.find("not aligned") != std::string::npos,
              "misaligned float tensor offset is rejected");
    }

    // 9. Truncated payload rejected.
    {
        auto f = write_bank("truncated", {{"general.architecture", "controlvector"}},
                            {{"direction.1", 0, {1.f, 0.f, 0.f, 0.f}, 16}}, true);
        check(!parse_refusal_bank(f.path.string(), L, N, dir, scales, steered, err) &&
                  err.find("past the end") != std::string::npos,
              "truncated direction payload is rejected");
    }

    // 10. All-zero bank rejected.
    {
        auto f = write_bank("all_zero", {{"general.architecture", "controlvector"}},
                            {{"direction.1", 0, {0.f, 0.f, 0.f, 0.f}}});
        check(!parse_refusal_bank(f.path.string(), L, N, dir, scales, steered, err) &&
                  err.find("no nonzero directions") != std::string::npos,
              "all-zero direction bank is rejected");
    }

    std::printf(g_fail ? "qwen4exp_refusal_test: %d FAILED\n" : "qwen4exp_refusal_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
