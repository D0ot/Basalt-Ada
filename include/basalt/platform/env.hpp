// include/basalt/platform/env.hpp - unified, cross-platform environment-variable parsing and runtime latching.
//
// All OS environment reads (POSIX std::getenv, Win32 _dupenv_s) live behind this seam so model and kernel sources
// stay free of platform macros (tools/check_platform_boundary.sh).
//
// Parsing rules (every parser trims leading/trailing ASCII whitespace first):
//   - Unset or empty after trim ("") -> treated as unspecified, returns `def` without warning.
//   - env_bool:     1/true/yes/on/y/t -> true; 0/false/no/off/n/f -> false (case-insensitive).
//   - env_tristate: auto/default/-1 -> TriState::Auto; boolean tokens -> On / Off.
//   - env_i64/int:  decimal [+-]?[0-9]+ or hex [+-]?0[xX][0-9a-fA-F]+, full string consumed, within [min_val, max_val].
//   - env_f64:      finite floating-point value, full string consumed, within [min_val, max_val].
//   - env_enum:     case-insensitive exact match against the caller's token table.
//   - Malformed or out-of-range values emit one deduplicated `basalt env: warning: ...` line and return `def`.
//
// Runtime latching:
//   - EnvLatch<Fn>          latches a process-wide setting once per epoch (lock-free acquire load on the hot path).
//   - PerDeviceEnvLatch<Fn> latches a per-GPU derived setting once per (epoch, device_id) up to MaxDevs devices.
//   - Unit tests that mutate the environment via set_env / unset_env call env_bump_epoch_for_testing() to refresh.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace basalt::platform {

enum class TriState : int8_t { Auto = -1, Off = 0, On = 1 };

/// Reads `name` from the process environment and trims leading/trailing ASCII whitespace.
/// Returns std::nullopt when unset or empty after trimming.
std::optional<std::string> get_env_trimmed(std::string_view name);

/// Reads `primary`, falling back to `legacy_fallback` when `primary` is unset or empty after trimming.
std::optional<std::string> get_env_trimmed_or(std::string_view primary, std::string_view legacy_fallback);

/// Removes `name` from this process's environment (cross-platform counterpart of set_env in process.hpp).
void unset_env(const std::string& name);

bool env_bool(std::string_view name, bool def);
TriState env_tristate(std::string_view name, TriState def = TriState::Auto);
int64_t env_i64(std::string_view name, int64_t def, int64_t min_val, int64_t max_val);
int env_int(std::string_view name, int def, int min_val, int max_val);
int env_int_or(std::string_view primary, std::string_view legacy_fallback, int def, int min_val, int max_val);
double env_f64(std::string_view name, double def, double min_val, double max_val);
double env_f64_or(std::string_view primary, std::string_view legacy_fallback, double def, double min_val, double max_val);

/// Specialized polymorphic parsers shared by kernel call sites and startup validation:
///   BASALT_SUB8_GY:     unset / "auto" -> -1; "0"/false/off/no -> 0; integer in [1, 128] -> N.
int env_sub8_gy();
///   BASALT_DTC_TILE:    unset / "auto" / "default" -> default_bytes; "a" / "48k" -> 49152; "0"/false/off -> 0;
///                       "1"/true/on/max/99k -> 101376; integer in [1024, 262144] -> bytes.
int env_dtc_tile(int default_bytes);
///   BASALT_DUAL_MTP_TH: unset / "auto" -> -1.0f; "0"/false/off -> 0.0f; float in (0.0f, 0.99f] -> floor.
float env_dual_mtp_th();
///   BASALT_QSA_PREFILL_FP32: unset / "auto" -> default_blocks (65536 = 256K tokens at idx_block=4);
///                            "1"/on/true/yes/fp32/tf32x3 -> 0; "0"/off/false/no/bf16 -> INT64_MAX;
///                            positive integer <blocks> -> <blocks>.
int64_t env_qsa_prefill_fp32(int64_t default_blocks = 65536);

template <typename Enum>
struct EnvEnumEntry {
    std::string_view token;
    Enum value;
};

namespace detail {
int env_enum_index(std::string_view name, int def_idx, const std::pair<std::string_view, int>* table, size_t n);
}  // namespace detail

template <typename Enum>
Enum env_enum(std::string_view name, Enum def, std::initializer_list<EnvEnumEntry<Enum>> entries) {
    std::vector<std::pair<std::string_view, int>> buf;
    buf.reserve(entries.size());
    for (const auto& e : entries) {
        buf.emplace_back(e.token, static_cast<int>(e.value));
    }
    const int r = detail::env_enum_index(name, static_cast<int>(def), buf.data(), buf.size());
    return static_cast<Enum>(r);
}

/// Validates every registered engine runtime BASALT_* (and supported legacy alias) variable currently set in the
/// environment and returns a comma-separated "NAME=value, ..." summary (empty when none are set).
std::string active_engine_env_overrides();

/// Validates registered engine runtime variables and logs `basalt env: active overrides: ...` when at least one is set.
void log_active_engine_env();

/// Current environment latch epoch (starts at 1; monotonic).
uint64_t env_epoch() noexcept;

/// Tests only: increments the latch epoch and clears warning deduplication so subsequent EnvLatch reads re-parse.
uint64_t env_bump_epoch_for_testing() noexcept;

/// Tier-A process-wide runtime latch: evaluates `fn()` once per epoch and caches the result.
template <typename Fn>
class EnvLatch {
public:
    using ValueType = std::invoke_result_t<Fn>;

    explicit constexpr EnvLatch(Fn fn) noexcept(std::is_nothrow_move_constructible_v<Fn>) : fn_(std::move(fn)) {}
    EnvLatch(const EnvLatch&) = delete;
    EnvLatch& operator=(const EnvLatch&) = delete;

    ValueType get() {
        const uint64_t want = env_epoch();
        if (done_epoch_.load(std::memory_order_acquire) == want) return val_;
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t cur = env_epoch();
        if (done_epoch_.load(std::memory_order_relaxed) != cur) {
            val_ = fn_();
            done_epoch_.store(cur, std::memory_order_release);
        }
        return val_;
    }

private:
    Fn fn_;
    std::mutex mu_;
    std::atomic<uint64_t> done_epoch_{0};
    ValueType val_{};
};

/// Tier-B per-device runtime latch: evaluates `fn(dev)` once per (epoch, dev) and caches the result per GPU index.
template <typename Fn, size_t MaxDevs = 64>
class PerDeviceEnvLatch {
public:
    using ValueType = std::invoke_result_t<Fn, int>;

    explicit constexpr PerDeviceEnvLatch(Fn fn) noexcept(std::is_nothrow_move_constructible_v<Fn>) : fn_(std::move(fn)) {}
    PerDeviceEnvLatch(const PerDeviceEnvLatch&) = delete;
    PerDeviceEnvLatch& operator=(const PerDeviceEnvLatch&) = delete;

    ValueType get(int dev) {
        const size_t idx = (dev >= 0 && static_cast<size_t>(dev) < MaxDevs) ? static_cast<size_t>(dev) : 0;
        const uint64_t want = env_epoch();
        if (done_epoch_[idx].load(std::memory_order_acquire) == want) return val_[idx];
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t cur = env_epoch();
        if (done_epoch_[idx].load(std::memory_order_relaxed) != cur) {
            val_[idx] = fn_(static_cast<int>(idx));
            done_epoch_[idx].store(cur, std::memory_order_release);
        }
        return val_[idx];
    }

private:
    Fn fn_;
    std::mutex mu_;
    std::atomic<uint64_t> done_epoch_[MaxDevs]{};
    ValueType val_[MaxDevs]{};
};

}  // namespace basalt::platform
