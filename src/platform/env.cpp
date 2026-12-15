// src/platform/env.cpp - see include/basalt/platform/env.hpp.
#include "basalt/platform/env.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::platform {

namespace {

std::atomic<uint64_t> g_epoch{1};
std::mutex g_warn_mu;
std::set<std::string> g_warned;

bool warn_once_guard(std::string_view name) {
    std::lock_guard<std::mutex> lk(g_warn_mu);
    std::string key = std::to_string(g_epoch.load(std::memory_order_relaxed));
    key.push_back(':');
    key.append(name.data(), name.size());
    return g_warned.insert(std::move(key)).second;
}

std::string trim_ascii(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
    size_t e = sv.size();
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return std::string(sv.substr(b, e - b));
}

std::string lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    for (size_t i = 0; i < sv.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(sv[i]);
        out[i] = static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c);
    }
    return out;
}

bool match_bool_token(std::string_view lo, bool& out) {
    if (lo == "1" || lo == "true" || lo == "yes" || lo == "on" || lo == "y" || lo == "t") {
        out = true;
        return true;
    }
    if (lo == "0" || lo == "false" || lo == "no" || lo == "off" || lo == "n" || lo == "f") {
        out = false;
        return true;
    }
    return false;
}

bool parse_i64_strict(std::string_view raw, int64_t& out) {
    if (raw.empty()) return false;
    std::string_view s = raw;
    bool neg = false;
    if (s[0] == '+' || s[0] == '-') {
        neg = (s[0] == '-');
        s.remove_prefix(1);
    }
    if (s.empty()) return false;
    int base = 10;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        base = 16;
        s.remove_prefix(2);
        if (s.empty()) return false;
    }
    // Disallow leading signs inside s: from_chars takes unsigned digits cleanly.
    if (s[0] == '+' || s[0] == '-') return false;
    uint64_t mag = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), mag, base);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size()) return false;
    if (neg) {
        constexpr uint64_t kMaxNeg = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ull;
        if (mag > kMaxNeg) return false;
        out = (mag == kMaxNeg) ? std::numeric_limits<int64_t>::min() : -static_cast<int64_t>(mag);
    } else {
        if (mag > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        out = static_cast<int64_t>(mag);
    }
    return true;
}

bool parse_f64_strict(const std::string& raw, double& out) {
    if (raw.empty()) return false;
    std::string_view s(raw);
    if (s[0] == '+') {
        s.remove_prefix(1);
        if (s.empty() || s[0] == '+' || s[0] == '-') return false;
    }
    // Strict ASCII decimal float only (matching serve/engine/env.py; reject whitespace, hex floats, nan/inf).
    const unsigned char first = static_cast<unsigned char>(s[0]);
    if (!((first >= '0' && first <= '9') || first == '.' || first == '-')) return false;
    for (char ch : s) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (!((uc >= '0' && uc <= '9') || ch == '.' || ch == 'e' || ch == 'E' || ch == '+' || ch == '-')) {
            return false;
        }
    }
    double v = 0.0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v, std::chars_format::general);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

enum class KnobKind {
    Bool,
    Tri,
    Int,
    Float,
    String,
    Dflash2Head,
    Sub8Gy,
    DtcTile,
    DualMtpTh,
    QsaPrefillFp32,
};

struct EngineKnobSpec {
    const char* primary;
    const char* legacy;
    KnobKind kind;
    int64_t lo_i;
    int64_t hi_i;
    double lo_f;
    double hi_f;
};

// Complete table of engine runtime environment knobs (excludes build-only, wrapper-only, and ctest-only variables).
constexpr EngineKnobSpec kEngineKnobs[] = {
    {"BASALT_ADA_FP4_PREFILL", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_ADA_READAHEAD", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_ASYNC_LOAN_RETURN", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_BF16_MMA", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_BM3_ZHA", nullptr, KnobKind::String, 0, 0, 0.0, 0.0},
    {"BASALT_BM3_ZHA_BUDGET", nullptr, KnobKind::Float, 0, 0, -1e9, 1e9},
    {"BASALT_BM3_ZHA_MAX", nullptr, KnobKind::Int, INT_MIN, INT_MAX, 0.0, 0.0},
    {"BASALT_BM3_ZHA_POOL", nullptr, KnobKind::Int, INT_MIN, INT_MAX, 0.0, 0.0},
    {"BASALT_BM3_ZHA_RECENT", nullptr, KnobKind::Int, INT_MIN, INT_MAX, 0.0, 0.0},
    {"BASALT_BM3_ZHA_STICK", nullptr, KnobKind::Float, 0, 0, -1e9, 1e9},
    {"BASALT_CONV_CACHE_LOCK", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_DEC_MOE_GLUE", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_DF2_DYN_HEAD", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_DFLASH2_GRAPH", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_DFLASH2_HEAD", nullptr, KnobKind::Dflash2Head, 0, 0, 0.0, 0.0},
    {"BASALT_DFLASH2_SHIFT", nullptr, KnobKind::Int, -64, 64, 0.0, 0.0},
    {"BASALT_DTC_MASK", nullptr, KnobKind::Int, 0, INT_MAX, 0.0, 0.0},
    {"BASALT_DTC_TILE", nullptr, KnobKind::DtcTile, 0, 0, 0.0, 0.0},
    {"BASALT_DTC_TYPES", nullptr, KnobKind::Int, 0, INT_MAX, 0.0, 0.0},
    {"BASALT_DUAL_MTP_TH", nullptr, KnobKind::DualMtpTh, 0, 0, 0.0, 0.0},
    {"BASALT_GDN_PAIR", nullptr, KnobKind::Tri, 0, 0, 0.0, 0.0},
    {"BASALT_HC8_ATTN_Q8", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_HC8_FFN_Q8", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_HC_FFN", nullptr, KnobKind::Tri, 0, 0, 0.0, 0.0},
    {"BASALT_HC_FUSED", nullptr, KnobKind::Tri, 0, 0, 0.0, 0.0},
    {"BASALT_HY4_MMA_GROUPS", "HY4_MMA_GROUPS", KnobKind::Int, 0, 2, 0.0, 0.0},
    {"BASALT_INK_ZHA", "STRATA_INK_ZHA", KnobKind::String, 0, 0, 0.0, 0.0},
    {"BASALT_INK_ZHA_BUDGET", "STRATA_INK_ZHA_BUDGET", KnobKind::Float, 0, 0, -1e9, 1e9},
    {"BASALT_I8_RASTER", nullptr, KnobKind::Int, 0, 1024, 0.0, 0.0},
    {"BASALT_INK_ZHA_MAX", "STRATA_INK_ZHA_MAX", KnobKind::Int, INT_MIN, INT_MAX, 0.0, 0.0},
    {"BASALT_INK_ZHA_POOL", "STRATA_INK_ZHA_POOL", KnobKind::Int, INT_MIN, INT_MAX, 0.0, 0.0},
    {"BASALT_MMAP_PREFETCH", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_NVFP4_ROT", nullptr, KnobKind::Tri, 0, 0, 0.0, 0.0},
    {"BASALT_NVFP4_VBIAS", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_QSA_DEC_TC", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_QSA_IDX_FP8", nullptr, KnobKind::Tri, 0, 0, 0.0, 0.0},
    {"BASALT_QSA_PREFILL_FP32", nullptr, KnobKind::QsaPrefillFp32, 0, 0, 0.0, 0.0},
    {"BASALT_QSA_UNION_CAP", nullptr, KnobKind::Int, 1, 2048, 0.0, 0.0},
    {"BASALT_SH_DEFER_GATE", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_SH_DTC", nullptr, KnobKind::Tri, 0, 0, 0.0, 0.0},
    {"BASALT_SUB8_GY", nullptr, KnobKind::Sub8Gy, 0, 0, 0.0, 0.0},
    {"BASALT_VISION_CPU", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_WARM_ALL_BATCH_GRAPHS", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_ZHA_GRAPHS", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_ZHA_PREFILL_CACHE", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
    {"BASALT_ZHA_PREFILL_OVERLAP", nullptr, KnobKind::Bool, 0, 0, 0.0, 0.0},
};

void validate_knob(const char* name, const EngineKnobSpec& spec) {
    const auto raw = get_env_trimmed(name);
    if (!raw) return;
    switch (spec.kind) {
        case KnobKind::Bool: {
            bool b = false;
            if (!match_bool_token(lower_ascii(*raw), b) && warn_once_guard(name)) {
                basalt::log::warn("basalt env",
                                  "invalid boolean %s='%s' (expected 0/1/true/false/on/off/yes/no); using default",
                                  name, raw->c_str());
            }
            break;
        }
        case KnobKind::Tri: (void) env_tristate(name, TriState::Auto); break;
        case KnobKind::Int: {
            int64_t v = 0;
            if ((!parse_i64_strict(*raw, v) || v < spec.lo_i || v > spec.hi_i) && warn_once_guard(name)) {
                basalt::log::warn("basalt env",
                                  "invalid integer %s='%s' (expected integer in [%lld, %lld]); using default",
                                  name, raw->c_str(),
                                  static_cast<long long>(spec.lo_i), static_cast<long long>(spec.hi_i));
            }
            break;
        }
        case KnobKind::Float: {
            double v = 0.0;
            if ((!parse_f64_strict(*raw, v) || v < spec.lo_f || v > spec.hi_f) && warn_once_guard(name)) {
                basalt::log::warn("basalt env",
                                  "invalid float %s='%s' (expected finite number in [%.6g, %.6g]); using default",
                                  name, raw->c_str(), spec.lo_f, spec.hi_f);
            }
            break;
        }
        case KnobKind::String: break;
        case KnobKind::Dflash2Head: {
            enum class Hm { Listed = 0, Whole = 1 };
            (void) env_enum<Hm>(name, Hm::Listed, {
                {"listed", Hm::Listed}, {"target", Hm::Listed}, {"0", Hm::Listed}, {"false", Hm::Listed},
                {"whole", Hm::Whole}, {"1", Hm::Whole}, {"true", Hm::Whole},
            });
            break;
        }
        case KnobKind::Sub8Gy: (void) env_sub8_gy(); break;
        case KnobKind::DtcTile: {
            const std::string lo = lower_ascii(*raw);
            bool b = false;
            int64_t v = 0;
            const bool ok = lo == "auto" || lo == "default" || lo == "a" || lo == "48k" || lo == "max" ||
                            lo == "99k" || match_bool_token(lo, b) ||
                            (parse_i64_strict(*raw, v) && v >= 1024 && v <= 262144);
            if (!ok && warn_once_guard(name)) {
                basalt::log::warn("basalt env",
                                  "invalid BASALT_DTC_TILE='%s' (expected auto/default, 0/off, 1/on/max/99k, a/48k, or bytes in [1024, 262144]); using default",
                                  raw->c_str());
            }
            break;
        }
        case KnobKind::DualMtpTh: (void) env_dual_mtp_th(); break;
        case KnobKind::QsaPrefillFp32: (void) env_qsa_prefill_fp32(); break;
    }
}

}  // namespace

std::optional<std::string> get_env_trimmed(std::string_view name) {
    const std::string key(name);
#if defined(_WIN32)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, key.c_str()) != 0 || buf == nullptr) return std::nullopt;
    std::string trimmed = trim_ascii(buf);
    std::free(buf);
    if (trimmed.empty()) return std::nullopt;
    return trimmed;
#else
    const char* raw = std::getenv(key.c_str());
    if (raw == nullptr) return std::nullopt;
    std::string trimmed = trim_ascii(raw);
    if (trimmed.empty()) return std::nullopt;
    return trimmed;
#endif
}

std::optional<std::string> get_env_trimmed_or(std::string_view primary, std::string_view legacy_fallback) {
    if (auto v = get_env_trimmed(primary)) return v;
    if (!legacy_fallback.empty()) return get_env_trimmed(legacy_fallback);
    return std::nullopt;
}

void unset_env(const std::string& name) {
#if defined(_WIN32)
    _putenv((name + "=").c_str());
#else
    unsetenv(name.c_str());
#endif
}

bool env_bool(std::string_view name, bool def) {
    const auto raw = get_env_trimmed(name);
    if (!raw) return def;
    bool out = def;
    if (match_bool_token(lower_ascii(*raw), out)) return out;
    if (warn_once_guard(name)) {
        basalt::log::warn("basalt env",
                          "invalid boolean %.*s='%s' (expected 0/1/true/false/on/off/yes/no); using default %s",
                          static_cast<int>(name.size()), name.data(), raw->c_str(), def ? "true" : "false");
    }
    return def;
}

TriState env_tristate(std::string_view name, TriState def) {
    const auto raw = get_env_trimmed(name);
    if (!raw) return def;
    const std::string lo = lower_ascii(*raw);
    if (lo == "auto" || lo == "default" || lo == "-1") return TriState::Auto;
    bool b = false;
    if (match_bool_token(lo, b)) return b ? TriState::On : TriState::Off;
    if (warn_once_guard(name)) {
        const char* dname = def == TriState::Auto ? "auto" : (def == TriState::On ? "true" : "false");
        basalt::log::warn("basalt env",
                          "invalid tristate %.*s='%s' (expected auto/0/1/true/false/on/off/yes/no); using default %s",
                          static_cast<int>(name.size()), name.data(), raw->c_str(), dname);
    }
    return def;
}

int64_t env_i64(std::string_view name, int64_t def, int64_t min_val, int64_t max_val) {
    const auto raw = get_env_trimmed(name);
    if (!raw) return def;
    int64_t v = 0;
    if (parse_i64_strict(*raw, v) && v >= min_val && v <= max_val) return v;
    if (warn_once_guard(name)) {
        basalt::log::warn("basalt env",
                          "invalid integer %.*s='%s' (expected integer in [%lld, %lld]); using default %lld",
                          static_cast<int>(name.size()), name.data(), raw->c_str(),
                          static_cast<long long>(min_val), static_cast<long long>(max_val),
                          static_cast<long long>(def));
    }
    return def;
}

int env_int(std::string_view name, int def, int min_val, int max_val) {
    return static_cast<int>(env_i64(name, def, min_val, max_val));
}

int env_int_or(std::string_view primary, std::string_view legacy_fallback, int def, int min_val, int max_val) {
    if (get_env_trimmed(primary)) return env_int(primary, def, min_val, max_val);
    if (!legacy_fallback.empty() && get_env_trimmed(legacy_fallback))
        return env_int(legacy_fallback, def, min_val, max_val);
    return def;
}

double env_f64(std::string_view name, double def, double min_val, double max_val) {
    const auto raw = get_env_trimmed(name);
    if (!raw) return def;
    double v = 0.0;
    if (parse_f64_strict(*raw, v) && v >= min_val && v <= max_val) return v;
    if (warn_once_guard(name)) {
        basalt::log::warn("basalt env",
                          "invalid float %.*s='%s' (expected finite number in [%.6g, %.6g]); using default %.6g",
                          static_cast<int>(name.size()), name.data(), raw->c_str(), min_val, max_val, def);
    }
    return def;
}

double env_f64_or(std::string_view primary, std::string_view legacy_fallback, double def, double min_val, double max_val) {
    if (get_env_trimmed(primary)) return env_f64(primary, def, min_val, max_val);
    if (!legacy_fallback.empty() && get_env_trimmed(legacy_fallback))
        return env_f64(legacy_fallback, def, min_val, max_val);
    return def;
}

int env_sub8_gy() {
    constexpr std::string_view kName = "BASALT_SUB8_GY";
    const auto raw = get_env_trimmed(kName);
    if (!raw) return -1;
    const std::string lo = lower_ascii(*raw);
    if (lo == "auto" || lo == "default" || lo == "-1") return -1;
    bool b = true;
    if (match_bool_token(lo, b) && !b) return 0;
    int64_t v = 0;
    if (parse_i64_strict(*raw, v) && v >= 1 && v <= 128) return static_cast<int>(v);
    if (warn_once_guard(kName)) {
        basalt::log::warn("basalt env",
                          "invalid BASALT_SUB8_GY='%s' (expected auto, 0/off, or integer in [1, 128]); using default auto",
                          raw->c_str());
    }
    return -1;
}

int env_dtc_tile(int default_bytes) {
    constexpr std::string_view kName = "BASALT_DTC_TILE";
    const auto raw = get_env_trimmed(kName);
    if (!raw) return default_bytes;
    const std::string lo = lower_ascii(*raw);
    if (lo == "auto" || lo == "default") return default_bytes;
    if (lo == "a" || lo == "48k") return 48 * 1024;
    if (lo == "max" || lo == "99k") return 99 * 1024;
    bool b = false;
    if (match_bool_token(lo, b)) return b ? (99 * 1024) : 0;
    int64_t v = 0;
    if (parse_i64_strict(*raw, v) && v >= 1024 && v <= 262144) return static_cast<int>(v);
    if (warn_once_guard(kName)) {
        basalt::log::warn("basalt env",
                          "invalid BASALT_DTC_TILE='%s' (expected auto/default, 0/off, 1/on/max/99k, a/48k, or bytes in [1024, 262144]); using default %d",
                          raw->c_str(), default_bytes);
    }
    return default_bytes;
}

float env_dual_mtp_th() {
    constexpr std::string_view kName = "BASALT_DUAL_MTP_TH";
    const auto raw = get_env_trimmed(kName);
    if (!raw) return -1.0f;
    const std::string lo = lower_ascii(*raw);
    if (lo == "auto" || lo == "default") return -1.0f;
    bool b = true;
    if (match_bool_token(lo, b) && !b) return 0.0f;
    double v = 0.0;
    if (parse_f64_strict(*raw, v)) {
        if (v == 0.0) return 0.0f;
        if (v > 0.0 && v <= 0.99) {
            const float fv = static_cast<float>(v);
            if (fv > 0.0f) return fv;
        } else if (v > 0.99 && v <= 1.0) {
            if (warn_once_guard(kName)) {
                basalt::log::warn("basalt env",
                                  "BASALT_DUAL_MTP_TH='%s' exceeds 0.99; clamping to 0.99", raw->c_str());
            }
            return 0.99f;
        }
    }
    if (warn_once_guard(kName)) {
        basalt::log::warn("basalt env",
                          "invalid BASALT_DUAL_MTP_TH='%s' (expected auto, 0/off, or float in (0, 0.99]); using default auto",
                          raw->c_str());
    }
    return -1.0f;
}

int64_t env_qsa_prefill_fp32(int64_t default_blocks) {
    constexpr std::string_view kName = "BASALT_QSA_PREFILL_FP32";
    const auto raw = get_env_trimmed(kName);
    if (!raw) return default_blocks;
    const std::string lo = lower_ascii(*raw);
    if (lo == "auto" || lo == "default") return default_blocks;
    if (lo == "fp32" || lo == "tf32x3") return 0;
    if (lo == "bf16") return std::numeric_limits<int64_t>::max();
    bool b = false;
    if (match_bool_token(lo, b)) return b ? 0 : std::numeric_limits<int64_t>::max();
    int64_t blocks = 0;
    if (parse_i64_strict(*raw, blocks) && blocks > 0) return blocks;
    if (warn_once_guard(kName)) {
        basalt::log::warn("basalt env",
                          "invalid BASALT_QSA_PREFILL_FP32='%s' (expected auto/0/1/on/off/fp32/bf16/tf32x3 or positive block count); using default %lld",
                          raw->c_str(), static_cast<long long>(default_blocks));
    }
    return default_blocks;
}

namespace detail {

int env_enum_index(std::string_view name, int def_idx, const std::pair<std::string_view, int>* table, size_t n) {
    const auto raw = get_env_trimmed(name);
    if (!raw) return def_idx;
    const std::string lo = lower_ascii(*raw);
    for (size_t i = 0; i < n; ++i) {
        if (lo == lower_ascii(table[i].first)) return table[i].second;
    }
    if (warn_once_guard(name)) {
        std::string allowed;
        for (size_t i = 0; i < n; ++i) {
            if (i > 0) allowed += '/';
            allowed.append(table[i].first.data(), table[i].first.size());
        }
        basalt::log::warn("basalt env",
                          "invalid enum %.*s='%s' (expected one of %s); using default",
                          static_cast<int>(name.size()), name.data(), raw->c_str(), allowed.c_str());
    }
    return def_idx;
}

}  // namespace detail

std::string active_engine_env_overrides() {
    std::string out;
    const bool cli_vis_cpu = (get_env_trimmed("_BASALT_INTERNAL_VISION_CPU") == std::optional<std::string>("1"));
    for (const auto& spec : kEngineKnobs) {
        if (cli_vis_cpu && std::string_view(spec.primary) == "BASALT_VISION_CPU") continue;
        if (const auto v = get_env_trimmed(spec.primary)) {
            validate_knob(spec.primary, spec);
            if (!out.empty()) out += ", ";
            out += spec.primary;
            out += '=';
            out += *v;
        } else if (spec.legacy != nullptr) {
            if (const auto lv = get_env_trimmed(spec.legacy)) {
                validate_knob(spec.legacy, spec);
                if (!out.empty()) out += ", ";
                out += spec.legacy;
                out += '=';
                out += *lv;
            }
        }
    }
    return out;
}

void log_active_engine_env() {
    const std::string summary = active_engine_env_overrides();
    if (!summary.empty()) {
        basalt::log::info("basalt env", "active overrides: %s", summary.c_str());
    }
}

uint64_t env_epoch() noexcept {
    return g_epoch.load(std::memory_order_acquire);
}

uint64_t env_bump_epoch_for_testing() noexcept {
    {
        std::lock_guard<std::mutex> lk(g_warn_mu);
        g_warned.clear();
    }
    return g_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
}

}  // namespace basalt::platform
