// src/platform/env.cpp - cross-platform typed BASALT_* environment reader and startup override audit.
#include "basalt/platform/env.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#include <cwchar>
#else
extern "C" char** environ;
#endif

namespace basalt::platform::env {

namespace {

constexpr std::string_view kRedactedValue = "***REDACTED***";

std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
            return false;
    }
    return true;
}

/// Variables owned by outer Python HTTP server, container/launch scripts, CMake, or test harnesses.
/// The C++ engine ignores these during startup override auditing so cross-layer variables never emit
/// false-positive unrecognized-knob warnings or dump server credentials into engine logs.
bool is_non_engine_var(std::string_view name) noexcept {
    if (name.size() > 5 && name.substr(name.size() - 5) == "_PACK") return true;
    for (std::string_view prefix : {
             std::string_view("BASALT_GRAMMAR_"),
             std::string_view("BASALT_BENCH_"),
             std::string_view("BASALT_BATCH_IDENTITY_"),
             std::string_view("BASALT_STDIN_STOP_"),
             std::string_view("BASALT_TOKENIZER_"),
             std::string_view("BASALT_TEST_"),
             std::string_view("BASALT_REVIEW_APP_"),
             std::string_view("BASALT_MODEL_"),
         }) {
        if (name.rfind(prefix, 0) == 0) return true;
    }
    for (std::string_view exact : {
             std::string_view("BASALT_VERSION"),
             std::string_view("BASALT_API_KEY"),
             std::string_view("BASALT_API_KEY_FILE"),
             std::string_view("BASALT_ALLOW_UNAUTHENTICATED"),
             std::string_view("BASALT_ALLOW_LOCAL_FILES"),
             std::string_view("BASALT_ALLOW_EMPTY_AUTHORIZED_KEYS"),
             std::string_view("BASALT_MAX_HTTP_THREADS"),
             std::string_view("BASALT_PRECISION_MODE"),
             std::string_view("BASALT_MODEL"),
             std::string_view("BASALT_MODELS"),
             std::string_view("BASALT_PLE_MODEL"),
             std::string_view("BASALT_DIR"),
             std::string_view("BASALT_BUILD"),
             std::string_view("BASALT_BIN"),
             std::string_view("BASALT_PYTHON"),
             std::string_view("BASALT_VENV"),
             std::string_view("BASALT_TESTING"),
             std::string_view("BASALT_RUNTIME_OUTPUT_DIR"),
             std::string_view("BASALT_SOURCE_DIR"),
             std::string_view("BASALT_CMAKE_ROOT"),
         }) {
        if (name == exact) return true;
    }
    return false;
}

bool knob_value_valid(const KnobSpec& spec, std::string_view raw) noexcept {
    const std::string_view v = trim_ascii(raw);
    if (v.empty()) return true;
    switch (spec.kind) {
        case KnobKind::Bool:
            return parse_bool_opt(v).has_value();
        case KnobKind::TriBool:
            return iequals(v, "auto") || parse_bool_opt(v).has_value();
        case KnobKind::Int:
            return parse_int_opt(v).has_value();
        case KnobKind::Float:
            return parse_float_opt(v).has_value();
        case KnobKind::Path:
            return true;
        case KnobKind::Mode:
            if (std::strcmp(spec.name, "BASALT_SUB8_GY") == 0) {
                return iequals(v, "auto") || parse_int_opt(v).has_value();
            }
            if (std::strcmp(spec.name, "BASALT_DFLASH2_HEAD") == 0) {
                return iequals(v, "whole") || iequals(v, "listed") || iequals(v, "auto") ||
                       parse_bool_opt(v).has_value();
            }
            if (std::strcmp(spec.name, "BASALT_DTC_TILE") == 0) {
                return iequals(v, "auto") || iequals(v, "a") || parse_bool_opt(v).has_value();
            }
            if (std::strcmp(spec.name, "BASALT_QSA_PREFILL_FP32") == 0) {
                if (iequals(v, "auto") || iequals(v, "fp32") || iequals(v, "tf32x3") || iequals(v, "bf16") ||
                    parse_bool_opt(v).has_value()) {
                    return true;
                }
                const auto n = parse_int_opt(v);
                return n.has_value() && *n > 0;
            }
            if (std::strcmp(spec.name, "BASALT_DUAL_MTP_TH") == 0) {
                if (iequals(v, "auto") || iequals(v, "off") || iequals(v, "false") || v == "0") return true;
                const auto f = parse_float_opt(v);
                return f.has_value() && *f >= 0.0;
            }
            return true;
    }
    return true;
}

struct RawEnvEntry {
    std::string name;
    std::string raw_val;
};

std::vector<RawEnvEntry> scan_basalt_environ() {
    std::vector<RawEnvEntry> out;
#if defined(_WIN32)
    if (wchar_t* block = GetEnvironmentStringsW()) {
        for (const wchar_t* p = block; *p != L'\0'; p += std::wcslen(p) + 1) {
            if (*p == L'=') continue;
            std::string entry;
            entry.reserve(64);
            bool ascii_ok = true;
            for (const wchar_t* c = p; *c != L'\0'; ++c) {
                if (*c > 0x7f) {
                    ascii_ok = false;
                    break;
                }
                entry.push_back(static_cast<char>(*c));
            }
            if (!ascii_ok || entry.rfind("BASALT_", 0) != 0) continue;
            const size_t eq = entry.find('=');
            if (eq == std::string::npos) continue;
            const std::string key = entry.substr(0, eq);
            const std::string_view val = trim_ascii(std::string_view(entry).substr(eq + 1));
            if (!val.empty() && !is_non_engine_var(key)) out.push_back(RawEnvEntry{key, std::string(val)});
        }
        FreeEnvironmentStringsW(block);
    }
#else
    if (environ != nullptr) {
        for (char** ep = environ; *ep != nullptr; ++ep) {
            const std::string_view entry(*ep);
            if (entry.rfind("BASALT_", 0) != 0) continue;
            const size_t eq = entry.find('=');
            if (eq == std::string_view::npos) continue;
            const std::string_view key = entry.substr(0, eq);
            const std::string_view val = trim_ascii(entry.substr(eq + 1));
            if (!val.empty() && !is_non_engine_var(key)) {
                out.push_back(RawEnvEntry{std::string(key), std::string(val)});
            }
        }
    }
#endif
    std::sort(out.begin(), out.end(), [](const RawEnvEntry& a, const RawEnvEntry& b) { return a.name < b.name; });
    return out;
}

}  // namespace

bool is_sensitive_name(std::string_view name) noexcept {
    name = trim_ascii(name);
    if (name.empty()) return false;
    if (name.size() >= 13 && iequals(name.substr(0, 13), "BASALT_ALLOW_")) return false;

    std::string_view last_seg;
    bool has_secret_token = false;
    size_t pos = 0;
    while (pos <= name.size()) {
        const size_t next = name.find('_', pos);
        const std::string_view seg = (next == std::string_view::npos) ? name.substr(pos) : name.substr(pos, next - pos);
        if (!seg.empty()) {
            last_seg = seg;
            if (iequals(seg, "KEY") || iequals(seg, "KEYS") || iequals(seg, "TOKEN") || iequals(seg, "TOKENS") ||
                iequals(seg, "SECRET") || iequals(seg, "SECRETS") || iequals(seg, "PASSWORD") ||
                iequals(seg, "PASSWD") || iequals(seg, "CREDENTIAL") || iequals(seg, "CREDENTIALS") ||
                iequals(seg, "PRIVATE") || iequals(seg, "BEARER")) {
                has_secret_token = true;
            }
        }
        if (next == std::string_view::npos) break;
        pos = next + 1;
    }
    if (!has_secret_token) return false;
    if (iequals(last_seg, "FILE") || iequals(last_seg, "PATH") || iequals(last_seg, "DIR")) return false;
    return true;
}

std::string redact_for_log(std::string_view name, std::string_view val) {
    if (is_sensitive_name(name)) return std::string(kRedactedValue);
    return std::string(val);
}

std::optional<std::string> get_raw(const char* name) {
    if (name == nullptr || *name == '\0') return std::nullopt;
#if defined(_WIN32)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return std::nullopt;
    std::string raw(buf);
    std::free(buf);
    const std::string_view trimmed = trim_ascii(raw);
    if (trimmed.empty()) return std::nullopt;
    return std::string(trimmed);
#else
    const char* raw = std::getenv(name);
    if (raw == nullptr) return std::nullopt;
    const std::string_view trimmed = trim_ascii(raw);
    if (trimmed.empty()) return std::nullopt;
    return std::string(trimmed);
#endif
}

std::optional<bool> parse_bool_opt(std::string_view v) noexcept {
    v = trim_ascii(v);
    if (v.empty()) return std::nullopt;
    if (v == "1" || iequals(v, "true") || iequals(v, "on") || iequals(v, "yes")) return true;
    if (v == "0" || iequals(v, "false") || iequals(v, "off") || iequals(v, "no")) return false;
    if (const auto n = parse_int_opt(v)) return *n != 0;
    return std::nullopt;
}

bool get_bool(const char* name, bool default_val) noexcept {
    const auto raw = get_raw(name);
    if (!raw) return default_val;
    if (const auto b = parse_bool_opt(*raw)) return *b;
    return default_val;
}

std::optional<bool> get_tri_bool(const char* name) noexcept {
    const auto raw = get_raw(name);
    if (!raw || iequals(*raw, "auto")) return std::nullopt;
    return parse_bool_opt(*raw);
}

std::optional<int64_t> parse_int_opt(std::string_view v) noexcept {
    v = trim_ascii(v);
    if (v.empty()) return std::nullopt;
    if (v.front() == '+') v.remove_prefix(1);
    if (v.empty()) return std::nullopt;
    int64_t val = 0;
    const auto [ptr, ec] = std::from_chars(v.data(), v.data() + v.size(), val, 10);
    if (ec != std::errc{} || ptr != v.data() + v.size()) return std::nullopt;
    return val;
}

int64_t get_int(const char* name, int64_t default_val, int64_t min_val, int64_t max_val) noexcept {
    const auto raw = get_raw(name);
    if (!raw) return default_val;
    const auto parsed = parse_int_opt(*raw);
    if (!parsed) return default_val;
    return std::clamp(*parsed, min_val, max_val);
}

std::optional<double> parse_float_opt(std::string_view v) noexcept {
    v = trim_ascii(v);
    if (v.empty() || v.size() >= 128) return std::nullopt;
    char buf[128];
    std::memcpy(buf, v.data(), v.size());
    buf[v.size()] = '\0';
    char* end = nullptr;
    const double val = std::strtod(buf, &end);
    if (end != buf + v.size() || !std::isfinite(val)) return std::nullopt;
    return val;
}

double get_float(const char* name, double default_val, double min_val, double max_val) noexcept {
    const auto raw = get_raw(name);
    if (!raw) return default_val;
    const auto parsed = parse_float_opt(*raw);
    if (!parsed) return default_val;
    return std::clamp(*parsed, min_val, max_val);
}

std::string get_choice(const char* name, std::initializer_list<std::string_view> allowed,
                       std::string_view default_val) {
    const auto raw = get_raw(name);
    if (!raw) return std::string(default_val);
    for (std::string_view opt : allowed) {
        if (iequals(*raw, opt)) return std::string(opt);
    }
    return std::string(default_val);
}

const std::vector<KnobSpec>& known_knobs() {
    static const std::vector<KnobSpec> kSpecs = {
        {"BASALT_ADA_FP4_PREFILL", KnobKind::Bool, "1", "enable sm_89 4-bit expert prefill kernels"},
        {"BASALT_ADA_READAHEAD", KnobKind::Bool, "0", "enable L2 streaming read-ahead below sm_90"},
        {"BASALT_ASYNC_LOAN_RETURN", KnobKind::Bool, "1", "return borrowed prompt-workspace slots asynchronously"},
        {"BASALT_BF16_MMA", KnobKind::Bool, "0", "use BF16 Tensor Core MMA on multi-column BF16 projections"},
        {"BASALT_BM3_ZHA", KnobKind::Path, "", "MLA-ZHA reference archive (.zhar) path"},
        {"BASALT_BM3_ZHA_BUDGET", KnobKind::Float, "0.16", "MLA-ZHA selection budget fraction"},
        {"BASALT_BM3_ZHA_MAX", KnobKind::Int, "256", "MLA-ZHA max selected chunks"},
        {"BASALT_BM3_ZHA_POOL", KnobKind::Int, "384", "MLA-ZHA resident chunk pool size"},
        {"BASALT_BM3_ZHA_RECENT", KnobKind::Int, "1024", "MLA-ZHA recent window tokens"},
        {"BASALT_BM3_ZHA_STICK", KnobKind::Float, "1.0", "MLA-ZHA stickiness weight"},
        {"BASALT_DF2_DYN_HEAD", KnobKind::Bool, "1", "adaptively score 4 vs 7 listed draft-head columns"},
        {"BASALT_DFLASH2_GRAPH", KnobKind::Bool, "1", "capture block-drafter step as a CUDA graph"},
        {"BASALT_DFLASH2_HEAD", KnobKind::Mode, "listed", "block-drafter LM head mode (listed|whole)"},
        {"BASALT_DFLASH2_SHIFT", KnobKind::Int, "1", "block-drafter position shift"},
        {"BASALT_DTC_MASK", KnobKind::Int, "arch", "bitmask of decode stages routed to dense_tc"},
        {"BASALT_DTC_TILE", KnobKind::Mode, "arch", "dense_tc shared-memory tile cap (0|1|auto)"},
        {"BASALT_DTC_TYPES", KnobKind::Int, "511", "bitmask of quantization formats routed to dense_tc"},
        {"BASALT_DUAL_MTP_TH", KnobKind::Mode, "auto", "multi-slot adaptive MTP cutoff (auto|off|<float>)"},
        {"BASALT_GDN_PAIR", KnobKind::TriBool, "auto", "pair GDN qkv + gate projections in dense_tc_pair"},
        {"BASALT_HC8_ATTN_Q8", KnobKind::Bool, "1", "fuse inline Q8_1 quantization into Half-0 hc8_up"},
        {"BASALT_HC8_FFN_Q8", KnobKind::Bool, "1", "fuse inline Q8_1 quantization into Half-1 hc8_up"},
        {"BASALT_HC_FFN", KnobKind::TriBool, "auto", "fuse Half-1 hyper-connection read in verify graph"},
        {"BASALT_HC_FUSED", KnobKind::TriBool, "auto", "enable fused hyper-connection read kernel"},
        {"BASALT_INK_ZHA", KnobKind::Path, "", "ZHA reference archive (.zhar) path"},
        {"BASALT_INK_ZHA_BUDGET", KnobKind::Float, "0.16", "ZHA selection budget fraction"},
        {"BASALT_INK_ZHA_MAX", KnobKind::Int, "512", "ZHA max selected chunks"},
        {"BASALT_INK_ZHA_POOL", KnobKind::Int, "600", "ZHA resident chunk pool size"},
        {"BASALT_L2_PERSIST", KnobKind::Bool, "1", "pin hot score/KV scratch windows in GPU persisting L2 cache"},
        {"BASALT_MMAP_PREFETCH", KnobKind::Bool, "1", "prefetch memory-mapped spilled expert ranges"},
        {"BASALT_NVFP4_ROT", KnobKind::TriBool, "0", "apply Walsh-Hadamard rotation to NVFP4 KV cells"},
        {"BASALT_NVFP4_VBIAS", KnobKind::Bool, "1", "apply 16x E4M3 scale bias on NVFP4 V micro-blocks"},
        {"BASALT_QSA_DEC_TC", KnobKind::Bool, "0", "use BF16 Tensor Core MMA in sparse decode attention"},
        {"BASALT_QSA_FP8_MMA", KnobKind::Bool, "1", "use sm_89+ FP8 E4M3 Tensor Core MMA on --qsa-idx fp8 prompt scoring"},
        {"BASALT_QSA_IDX_FP8", KnobKind::TriBool, "0", "default --qsa-idx auto to FP8 E4M3 pooled keys"},
        {"BASALT_QSA_PREFILL_FP32", KnobKind::Mode, "auto", "3xTF32 block threshold for FP32 sparse indexer"},
        {"BASALT_SH_DEFER_GATE", KnobKind::Bool, "1", "defer shared-expert gate multiply after down projection"},
        {"BASALT_SH_DTC", KnobKind::TriBool, "auto", "route shared expert through dense_tc vs MMVQ"},
        {"BASALT_SUB8_GY", KnobKind::Mode, "auto", "sub-8-token IQ expert grid.y split cap (auto|<int>)"},
        {"BASALT_VISION_CPU", KnobKind::Bool, "0", "run in-engine vision tower lazily on CPU"},
        {"BASALT_WARM_ALL_BATCH_GRAPHS", KnobKind::Bool, "1", "eagerly capture all 1..max_t batch verify graphs"},
        {"BASALT_ZHA_GRAPHS", KnobKind::Bool, "1", "capture ZHA decode attention CUDA graphs"},
        {"BASALT_ZHA_PREFILL_CACHE", KnobKind::Bool, "1", "cache ZHA prefill intermediate blocks"},
        {"BASALT_ZHA_PREFILL_OVERLAP", KnobKind::Bool, "1", "overlap ZHA prefill group scoring"},
    };
    return kSpecs;
}

std::vector<std::pair<std::string, std::string>> active_overrides() {
    const auto raw = scan_basalt_environ();
    std::vector<std::pair<std::string, std::string>> out;
    out.reserve(raw.size());
    for (const auto& e : raw) {
        out.emplace_back(e.name, redact_for_log(e.name, e.raw_val));
    }
    return out;
}

void log_active_overrides(const char* tag) {
    const auto active = scan_basalt_environ();
    if (active.empty()) return;

    const auto& specs = known_knobs();
    std::string summary;
    for (const auto& e : active) {
        const std::string safe_val = redact_for_log(e.name, e.raw_val);
        const auto it = std::find_if(specs.begin(), specs.end(),
                                     [&](const KnobSpec& s) { return e.name == s.name; });
        if (it == specs.end()) {
            basalt::log::warn(tag, "unrecognized runtime environment variable %s=%s", e.name.c_str(), safe_val.c_str());
        } else if (!knob_value_valid(*it, e.raw_val)) {
            basalt::log::warn(tag, "malformed value %s=%s (falling back to default %s)", e.name.c_str(),
                              safe_val.c_str(), it->default_repr);
        }
        if (!summary.empty()) summary += ' ';
        summary += e.name;
        summary += '=';
        summary += safe_val;
    }
    basalt::log::info(tag, "active overrides: %s", summary.c_str());
}

}  // namespace basalt::platform::env
