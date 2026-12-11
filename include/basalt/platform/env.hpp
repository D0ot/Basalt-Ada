// include/basalt/platform/env.hpp - typed BASALT_* runtime environment queries and startup override reporting.
//
// Centralizes cross-platform environment lookup (_dupenv_s on Windows, getenv on POSIX) and typed boolean / integer /
// float / choice parsing so every BASALT_* runtime knob agrees on empty strings, case-insensitive boolean tokens
// ("1"/"true"/"on"/"yes" vs "0"/"false"/"off"/"no"), and range clamping.
#pragma once

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::platform::env {

/// Reads `name` from the process environment. Returns `std::nullopt` when unset or empty (after ASCII whitespace trim).
std::optional<std::string> get_raw(const char* name);

/// Case-insensitive boolean parser supporting:
///   true  <- "1", "true", "on", "yes", or any non-zero base-10 integer string
///   false <- "0", "false", "off", "no"
/// Returns `std::nullopt` on empty or unrecognized strings.
std::optional<bool> parse_bool_opt(std::string_view v) noexcept;

/// Parses `v` as a boolean, returning `default_val` when `v` is empty or unrecognized.
inline bool parse_bool_str(std::string_view v, bool default_val) noexcept {
    if (const auto b = parse_bool_opt(v)) return *b;
    return default_val;
}

/// Reads `name` as a boolean, returning `default_val` when unset, empty, or malformed.
bool get_bool(const char* name, bool default_val) noexcept;

/// Reads `name` as an optional tri-state boolean override (`std::nullopt` when unset, empty, `"auto"`, or malformed).
std::optional<bool> get_tri_bool(const char* name) noexcept;

/// Parses a base-10 signed 64-bit integer from `v`, rejecting trailing junk.
std::optional<int64_t> parse_int_opt(std::string_view v) noexcept;

/// Reads `name` as an integer clamped to `[min_val, max_val]`, returning `default_val` when unset, empty, or malformed.
int64_t get_int(const char* name, int64_t default_val, int64_t min_val = INT64_MIN,
                int64_t max_val = INT64_MAX) noexcept;

/// Parses a finite floating-point number from `v`, rejecting trailing junk and NaN/Inf.
std::optional<double> parse_float_opt(std::string_view v) noexcept;

/// Reads `name` as a finite double clamped to `[min_val, max_val]`, returning `default_val` when unset or malformed.
double get_float(const char* name, double default_val, double min_val = -INFINITY,
                 double max_val = INFINITY) noexcept;

/// Reads `name` against a case-insensitive allowlist, returning canonical `allowed` spelling or `default_val`.
std::string get_choice(const char* name, std::initializer_list<std::string_view> allowed,
                       std::string_view default_val);

/// True when `name` carries a secret credential token (`KEY`, `TOKEN`, `SECRET`, `PASSWORD`, `CREDENTIAL`, etc.,
/// excluding `BASALT_ALLOW_*` booleans and `*_FILE` / `*_PATH` / `*_DIR` path knobs).
bool is_sensitive_name(std::string_view name) noexcept;

/// Masks `val` as `"***REDACTED***"` whenever `is_sensitive_name(name)` holds.
std::string redact_for_log(std::string_view name, std::string_view val);

enum class KnobKind {
    Bool,
    TriBool,
    Int,
    Float,
    Mode,
    Path,
};

struct KnobSpec {
    const char* name;
    KnobKind kind;
    const char* default_repr;
    const char* summary;
};

/// Catalog of supported engine runtime `BASALT_*` environment knobs.
const std::vector<KnobSpec>& known_knobs();

/// Returns `(name, display_value)` for every non-empty `BASALT_*` engine runtime knob currently active in the
/// environment, sorted by variable name. Non-engine Serve/script/test variables are excluded, and any unrecognized
/// sensitive variable value is redacted as `"***REDACTED***"`.
std::vector<std::pair<std::string, std::string>> active_overrides();

/// Emits a single `basalt::log::info(tag, ...)` line summarizing active `BASALT_*` overrides (no-op when none are set)
/// and warns on unrecognized `BASALT_*` environment names or malformed values (always redacting sensitive values).
void log_active_overrides(const char* tag = "basalt env");

}  // namespace basalt::platform::env
