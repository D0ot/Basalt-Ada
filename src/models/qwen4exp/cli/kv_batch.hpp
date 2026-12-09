#pragma once

#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp::cli {

// Batch slots (--batch, the server's parallel) run their windows on unrotated INT8 K/V (resident or streamed),
// resident FP16, or resident unrotated NVFP4 (segment attention mode 6 with fused gating + q8_1). Every other KV
// configuration is refused before the weights load. Returns the refusal, empty when `kv` runs with `batch` slots.
inline std::string kv_batch_refusal(const std::string& kv, int batch, int64_t kv_resident = 0, bool nvfp4_rot = false) {
    if (batch < 2 || kv == "int8") return "";
    if (kv == "fp16" && kv_resident == 0) return "";
    if (kv == "nvfp4" && kv_resident == 0 && !nvfp4_rot) return "";
    if ((kv == "fp16" || kv == "nvfp4") && kv_resident > 0)
        return "--kv " + kv + " with --kv-resident does not run with " + std::to_string(batch) +
               " slots (--batch, the server's parallel): streamed batch windows need --kv int8, or drop --kv-resident";
    if (kv == "nvfp4" && nvfp4_rot)
        return "rotated --kv nvfp4 (BASALT_NVFP4_ROT=1) does not run with " + std::to_string(batch) +
               " slots (--batch, the server's parallel): drop BASALT_NVFP4_ROT or use --kv int8";
    return "--kv " + kv + " does not run with " + std::to_string(batch) +
           " slots (--batch, the server's parallel): batch windows need --kv int8, resident --kv fp16, or resident --kv nvfp4, or use one slot";
}

}  // namespace basalt::models::qwen4exp::cli
