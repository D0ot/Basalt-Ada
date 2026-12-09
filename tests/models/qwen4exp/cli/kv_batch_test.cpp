// tests/models/qwen4exp/cli/kv_batch_test.cpp - which --kv formats run with batch slots, and the refusal for the rest
// (it names the format and the one that works). Host only.
#include "models/qwen4exp/cli/kv_batch.hpp"

#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }
}  // namespace

int main() {
    using basalt::models::qwen4exp::cli::kv_batch_refusal;
    check(kv_batch_refusal("int8", 8).empty(), "int8 runs with slots");
    for (const char* kv : {"fp16", "q4_0", "nvfp4", "k8v4"}) {
        check(kv_batch_refusal(kv, 1).empty(), "one slot takes any format");
        check(kv_batch_refusal(kv, 0).empty(), "no batch takes any format");
    }
    const std::string r = kv_batch_refusal("k8v4", 8);
    check(has(r, "--kv k8v4") && has(r, "8 slots") && has(r, "parallel") && has(r, "--kv int8") &&
          has(r, "resident --kv fp16") && has(r, "resident --kv nvfp4"),
          "k8v4 with slots is refused by name, with the formats that work");
    check(kv_batch_refusal("int8", 4, 32768).empty(), "streamed int8 runs with slots");
    check(kv_batch_refusal("fp16", 2, 0).empty(), "a resident fp16 runs with slots");
    check(!kv_batch_refusal("fp16", 2, 32768).empty(), "a streamed fp16 with slots is refused");
    check(kv_batch_refusal("nvfp4", 2, 0, false).empty(), "a resident unrotated nvfp4 runs with slots");
    check(kv_batch_refusal("nvfp4", 8, 0, false).empty(), "a resident unrotated nvfp4 runs with 8 slots");
    const std::string r_nv_str = kv_batch_refusal("nvfp4", 4, 32768, false);
    check(has(r_nv_str, "--kv nvfp4") && has(r_nv_str, "4 slots") && has(r_nv_str, "--kv int8"),
          "streamed nvfp4 with slots is refused by name");
    const std::string r_nv_rot = kv_batch_refusal("nvfp4", 2, 0, true);
    check(has(r_nv_rot, "rotated --kv nvfp4") && has(r_nv_rot, "2 slots"),
          "rotated nvfp4 with slots is refused by name");
    check(!kv_batch_refusal("q4_0", 2).empty() && !kv_batch_refusal("k8v4", 2).empty(),
          "q4_0 and k8v4 are refused with slots");
    return failures == 0 ? 0 : 1;
}
