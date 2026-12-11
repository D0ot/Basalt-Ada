// tests/platform/env_test.cpp - typed BASALT_* environment parsing, secret redaction, and override audit (CPU only).
#include "basalt/platform/env.hpp"
#include "basalt/platform/process.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("env %-66s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

void clear_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    ::unsetenv(name);
#endif
}

#if !defined(_WIN32)
std::string capture_stderr_of_log_overrides() {
    std::fflush(stderr);
    int pipefd[2] = {-1, -1};
    if (::pipe(pipefd) != 0) return {};
    const int saved = ::dup(STDERR_FILENO);
    ::dup2(pipefd[1], STDERR_FILENO);
    ::close(pipefd[1]);
    basalt::platform::env::log_active_overrides("basalt env");
    std::fflush(stderr);
    ::dup2(saved, STDERR_FILENO);
    ::close(saved);
    std::string out;
    char buf[512];
    ssize_t n = 0;
    while ((n = ::read(pipefd[0], buf, sizeof(buf))) > 0) {
        out.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    return out;
}
#endif

}  // namespace

int main() {
    using namespace basalt::platform;

    // 1. Boolean token parity (fixes legacy `e[0] != '0'` and `atoi("true") == 0` bugs).
    for (const char* t : {"1", "true", "TRUE", "on", "ON", "yes", "YES", " 1 ", "2", "-1"}) {
        const auto p = env::parse_bool_opt(t);
        check(p.has_value() && *p, std::string("parse_bool_opt true for '") + t + "'");
    }
    for (const char* f : {"0", "false", "FALSE", "off", "OFF", "no", "NO", " 0 "}) {
        const auto p = env::parse_bool_opt(f);
        check(p.has_value() && !*p, std::string("parse_bool_opt false for '") + f + "'");
    }
    for (const char* bad : {"", "   ", "auto", "maybe", "12abc"}) {
        check(!env::parse_bool_opt(bad).has_value(), std::string("parse_bool_opt nullopt for '") + bad + "'");
    }

    // 2. Live process environment lookups: unset, empty, tri-bool, clamped int/float, choice.
    const char* kBoolVar = "BASALT_BF16_MMA";
    clear_var(kBoolVar);
    check(!env::get_raw(kBoolVar).has_value(), "unset var -> get_raw nullopt");
    check(!env::get_bool(kBoolVar, false) && env::get_bool(kBoolVar, true), "unset var -> get_bool default");
    check(!env::get_tri_bool(kBoolVar).has_value(), "unset var -> get_tri_bool nullopt");

    set_env(kBoolVar, "   ");
    check(!env::get_raw(kBoolVar).has_value(), "whitespace-only var -> treated as unset");

    set_env(kBoolVar, "true");
    check(env::get_bool(kBoolVar, false), "get_bool('true', false) -> true");
    set_env(kBoolVar, "false");
    check(!env::get_bool(kBoolVar, true), "get_bool('false', true) -> false");
    set_env(kBoolVar, "off");
    check(!env::get_bool(kBoolVar, true), "get_bool('off', true) -> false");

    const char* kTriVar = "BASALT_HC_FUSED";
    set_env(kTriVar, "auto");
    check(!env::get_tri_bool(kTriVar).has_value(), "get_tri_bool('auto') -> nullopt");
    set_env(kTriVar, "0");
    check(env::get_tri_bool(kTriVar) == std::optional<bool>(false), "get_tri_bool('0') -> false");
    set_env(kTriVar, "on");
    check(env::get_tri_bool(kTriVar) == std::optional<bool>(true), "get_tri_bool('on') -> true");
    clear_var(kTriVar);

    const char* kIntVar = "BASALT_DTC_MASK";
    set_env(kIntVar, "63");
    check(env::get_int(kIntVar, 29, 0, 63) == 63, "get_int valid within range");
    set_env(kIntVar, "999");
    check(env::get_int(kIntVar, 29, 0, 63) == 63, "get_int clamps above max");
    set_env(kIntVar, "-5");
    check(env::get_int(kIntVar, 29, 0, 63) == 0, "get_int clamps below min");
    set_env(kIntVar, "63junk");
    check(env::get_int(kIntVar, 29, 0, 63) == 29, "get_int rejects trailing junk");
    clear_var(kIntVar);

    const char* kFloatVar = "BASALT_DUAL_MTP_TH";
    set_env(kFloatVar, "0.45");
    check(std::fabs(env::get_float(kFloatVar, -1.0, 0.0, 0.99) - 0.45) < 1e-9, "get_float parses finite double");
    set_env(kFloatVar, "1.5");
    check(std::fabs(env::get_float(kFloatVar, -1.0, 0.0, 0.99) - 0.99) < 1e-9, "get_float clamps to max");
    set_env(kFloatVar, "nan");
    check(std::fabs(env::get_float(kFloatVar, -1.0, 0.0, 0.99) - (-1.0)) < 1e-9, "get_float rejects NaN");
    clear_var(kFloatVar);

    const char* kChoiceVar = "BASALT_DFLASH2_HEAD";
    set_env(kChoiceVar, "WHOLE");
    check(env::get_choice(kChoiceVar, {"listed", "whole"}, "listed") == "whole", "get_choice case-insensitive canonical");
    set_env(kChoiceVar, "unknown");
    check(env::get_choice(kChoiceVar, {"listed", "whole"}, "listed") == "listed", "get_choice unknown -> default");
    clear_var(kChoiceVar);

    // 3. Sensitivity classifier & redaction rules.
    check(env::is_sensitive_name("BASALT_API_KEY"), "BASALT_API_KEY classified sensitive");
    check(env::is_sensitive_name("BASALT_CUSTOM_TOKEN"), "BASALT_CUSTOM_TOKEN classified sensitive");
    check(env::is_sensitive_name("BASALT_WEBHOOK_SECRET"), "BASALT_WEBHOOK_SECRET classified sensitive");
    check(env::is_sensitive_name("BASALT_DB_PASSWORD"), "BASALT_DB_PASSWORD classified sensitive");
    check(!env::is_sensitive_name("BASALT_API_KEY_FILE"), "BASALT_API_KEY_FILE path is not secret value");
    check(!env::is_sensitive_name("BASALT_TOKENIZER_DIR"), "BASALT_TOKENIZER_DIR not misclassified as TOKEN");
    check(!env::is_sensitive_name("BASALT_ALLOW_EMPTY_AUTHORIZED_KEYS"), "BASALT_ALLOW_* boolean not misclassified");
    check(env::redact_for_log("BASALT_API_KEY", "sk-live-secret") == "***REDACTED***",
          "redact_for_log masks secret value");

    // 4. Cross-layer Serve/script/fixture exclusion, ZHA catalog coverage, and secret log leak prevention.
    set_env(kBoolVar, "1");
    set_env("BASALT_SAMPLE_TEST_PACK", "/tmp/x.basalt");
    set_env("BASALT_GRAMMAR_BENCH", "1");
    set_env("BASALT_API_KEY", "sk-SUPER-SECRET-12345");
    set_env("BASALT_MAX_HTTP_THREADS", "128");
    set_env("BASALT_ALLOW_UNAUTHENTICATED", "0");
    set_env("BASALT_ALLOW_LOCAL_FILES", "0");
    set_env("BASALT_PRECISION_MODE", "fp32-exact");
    set_env("BASALT_PLE_MODEL", "/tmp/ple.gguf");
    set_env("BASALT_BM3_ZHA_RECENT", "1024");
    set_env("BASALT_INK_ZHA_POOL", "600");
    set_env("BASALT_UNKNOWN_AUTH_TOKEN", "tok-TOP-SECRET-999");

    const auto active = env::active_overrides();
    bool saw_bf16 = false, saw_pack = false, saw_grammar = false;
    bool saw_api_key = false, saw_http_threads = false, saw_ple_model = false;
    bool saw_bm3_zha = false, saw_ink_zha = false, saw_redacted_custom = false;
    for (const auto& [k, v] : active) {
        if (k == kBoolVar && v == "1") saw_bf16 = true;
        if (k == "BASALT_SAMPLE_TEST_PACK") saw_pack = true;
        if (k == "BASALT_GRAMMAR_BENCH") saw_grammar = true;
        if (k == "BASALT_API_KEY") saw_api_key = true;
        if (k == "BASALT_MAX_HTTP_THREADS") saw_http_threads = true;
        if (k == "BASALT_PLE_MODEL") saw_ple_model = true;
        if (k == "BASALT_BM3_ZHA_RECENT" && v == "1024") saw_bm3_zha = true;
        if (k == "BASALT_INK_ZHA_POOL" && v == "600") saw_ink_zha = true;
        if (k == "BASALT_UNKNOWN_AUTH_TOKEN" && v == "***REDACTED***") saw_redacted_custom = true;
    }
    check(saw_bf16, "active_overrides reports runtime BASALT_* knob");
    check(!saw_pack && !saw_grammar, "active_overrides excludes test fixture env vars");
    check(!saw_api_key && !saw_http_threads && !saw_ple_model,
          "active_overrides excludes Serve and wrapper BASALT_* vars");
    check(saw_bm3_zha && saw_ink_zha, "active_overrides recognizes migrated BM3 and INK ZHA knobs");
    check(saw_redacted_custom, "active_overrides redacts unrecognized secret BASALT_* var");

#if !defined(_WIN32)
    const std::string logged = capture_stderr_of_log_overrides();
    check(logged.find("sk-SUPER-SECRET-12345") == std::string::npos,
          "log_active_overrides never leaks BASALT_API_KEY plaintext");
    check(logged.find("tok-TOP-SECRET-999") == std::string::npos,
          "log_active_overrides never leaks unrecognized secret token plaintext");
    check(logged.find("BASALT_UNKNOWN_AUTH_TOKEN=***REDACTED***") != std::string::npos,
          "log_active_overrides prints ***REDACTED*** for unrecognized secret token");
    check(logged.find("unrecognized runtime environment variable BASALT_BM3_ZHA_RECENT") == std::string::npos &&
              logged.find("unrecognized runtime environment variable BASALT_INK_ZHA_POOL") == std::string::npos,
          "log_active_overrides emits zero false warnings on ZHA runtime knobs");
    check(logged.find("BASALT_MAX_HTTP_THREADS") == std::string::npos &&
              logged.find("BASALT_PLE_MODEL") == std::string::npos,
          "log_active_overrides emits zero false warnings on Serve/wrapper vars");
#endif

    const auto& specs = env::known_knobs();
    check(specs.size() >= 43, "known_knobs catalog covers all engine + 10 ZHA runtime knobs");
    for (const char* zha_name : {"BASALT_BM3_ZHA", "BASALT_BM3_ZHA_RECENT", "BASALT_BM3_ZHA_BUDGET",
                                 "BASALT_BM3_ZHA_MAX", "BASALT_BM3_ZHA_STICK", "BASALT_BM3_ZHA_POOL",
                                 "BASALT_INK_ZHA", "BASALT_INK_ZHA_BUDGET", "BASALT_INK_ZHA_MAX",
                                 "BASALT_INK_ZHA_POOL"}) {
        const bool found = std::any_of(specs.begin(), specs.end(),
                                       [&](const env::KnobSpec& s) { return std::string(s.name) == zha_name; });
        check(found, std::string("known_knobs contains ") + zha_name);
    }

    for (const char* k : {kBoolVar, "BASALT_SAMPLE_TEST_PACK", "BASALT_GRAMMAR_BENCH", "BASALT_API_KEY",
                          "BASALT_MAX_HTTP_THREADS", "BASALT_ALLOW_UNAUTHENTICATED", "BASALT_ALLOW_LOCAL_FILES",
                          "BASALT_PRECISION_MODE", "BASALT_PLE_MODEL", "BASALT_BM3_ZHA_RECENT", "BASALT_INK_ZHA_POOL",
                          "BASALT_UNKNOWN_AUTH_TOKEN"}) {
        clear_var(k);
    }
    return failures;
}
