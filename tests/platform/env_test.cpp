// tests/platform/env_test.cpp - typed BASALT_* environment parsing and active-override enumeration (CPU only).
#include "basalt/platform/env.hpp"
#include "basalt/platform/process.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("env %-62s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

void clear_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    ::unsetenv(name);
#endif
}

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

    // 3. Active overrides list includes runtime knobs and excludes *_PACK / BASALT_GRAMMAR_* test fixtures.
    set_env(kBoolVar, "1");
    set_env("BASALT_SAMPLE_TEST_PACK", "/tmp/x.basalt");
    set_env("BASALT_GRAMMAR_BENCH", "1");
    const auto active = env::active_overrides();
    bool saw_bf16 = false, saw_pack = false, saw_grammar = false;
    for (const auto& [k, v] : active) {
        if (k == kBoolVar && v == "1") saw_bf16 = true;
        if (k == "BASALT_SAMPLE_TEST_PACK") saw_pack = true;
        if (k == "BASALT_GRAMMAR_BENCH") saw_grammar = true;
    }
    check(saw_bf16, "active_overrides reports runtime BASALT_* knob");
    check(!saw_pack && !saw_grammar, "active_overrides excludes test fixture env vars");
    check(env::known_knobs().size() >= 30, "known_knobs catalog covers all engine runtime knobs");

    clear_var(kBoolVar);
    clear_var("BASALT_SAMPLE_TEST_PACK");
    clear_var("BASALT_GRAMMAR_BENCH");
    return failures;
}
