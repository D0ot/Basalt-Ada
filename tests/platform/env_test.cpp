// tests/platform/env_test.cpp - unit tests for basalt/platform/env.hpp: boolean/tristate/integer/hex/float/enum
// parsing, empty and whitespace handling, warning fallback, EnvLatch / PerDeviceEnvLatch latching, and startup summary.
#include "basalt/platform/env.hpp"
#include "basalt/platform/process.hpp"

#include <cmath>
#include <limits>
#include <cstdio>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("env %-66s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) ++failures;
}

enum class HeadMode { Listed = 0, Whole = 1 };

}  // namespace

int main() {
    using namespace basalt::platform;

    const char* kVar = "BASALT_UNIT_TEST_KNOB";
    unset_env(kVar);
    env_bump_epoch_for_testing();

    // 1. Unset and empty/whitespace-only strings return defaults without treating "" as true or 0.
    check(!get_env_trimmed(kVar).has_value(), "unset env returns nullopt");
    check(env_bool(kVar, true) == true && env_bool(kVar, false) == false, "unset env_bool preserves default");
    set_env(kVar, "   \t\r\n  ");
    check(!get_env_trimmed(kVar).has_value(), "whitespace-only env trims to nullopt");
    check(env_bool(kVar, true) == true && env_bool(kVar, false) == false, "empty/whitespace env_bool preserves default");
    check(env_int(kVar, 63, 0, 1024) == 63, "empty/whitespace env_int preserves default");

    // 2. Boolean truth & falsehood tokens (fixing the old e[0] != '0' and atoi("true") == 0 bugs).
    for (const char* t : {"1", "true", "TRUE", " True ", "yes", "YES", "on", "ON", "y", "t"}) {
        set_env(kVar, t);
        check(env_bool(kVar, false) == true, std::string("env_bool accepts true token: ") + t);
    }
    for (const char* f : {"0", "false", "FALSE", " False ", "no", "NO", "off", "OFF", "n", "f"}) {
        set_env(kVar, f);
        check(env_bool(kVar, true) == false, std::string("env_bool accepts false token: ") + f);
    }
    set_env(kVar, "banana");
    env_bump_epoch_for_testing();
    check(env_bool(kVar, true) == true && env_bool(kVar, false) == false, "invalid env_bool falls back to default");

    // 3. TriState tokens.
    for (const char* a : {"auto", "AUTO", "default", "-1"}) {
        set_env(kVar, a);
        check(env_tristate(kVar, TriState::Off) == TriState::Auto, std::string("env_tristate auto token: ") + a);
    }
    set_env(kVar, "on");
    check(env_tristate(kVar, TriState::Auto) == TriState::On, "env_tristate 'on' -> On");
    set_env(kVar, "false");
    check(env_tristate(kVar, TriState::Auto) == TriState::Off, "env_tristate 'false' -> Off");

    // 4. Integer & hex bitmask parsing, full consumption, and bounds checking.
    set_env(kVar, "63");
    check(env_int(kVar, 0, 0, 1024) == 63, "env_int decimal");
    set_env(kVar, "0x3f");
    check(env_int(kVar, 0, 0, 1024) == 63, "env_int hex bitmask 0x3f");
    set_env(kVar, "0X1FF");
    check(env_int(kVar, 0, 0, 1024) == 511, "env_int hex bitmask 0X1FF");
    set_env(kVar, "-12");
    check(env_int(kVar, 0, -64, 64) == -12, "env_int negative integer");
    set_env(kVar, "12abc");
    env_bump_epoch_for_testing();
    check(env_int(kVar, 99, 0, 1024) == 99, "env_int rejects trailing garbage");
    set_env(kVar, "2048");
    env_bump_epoch_for_testing();
    check(env_int(kVar, 99, 0, 1024) == 99, "env_int rejects out-of-range value");

    // 5. Floating-point parsing.
    set_env(kVar, "0.45");
    check(std::fabs(env_f64(kVar, 0.1, 0.0, 1.0) - 0.45) < 1e-9, "env_f64 parses finite float");
    set_env(kVar, "+0.5");
    check(std::fabs(env_f64(kVar, 0.1, 0.0, 1.0) - 0.5) < 1e-9, "env_f64 accepts leading plus");
    set_env(kVar, "nan");
    env_bump_epoch_for_testing();
    check(std::fabs(env_f64(kVar, 0.25, 0.0, 1.0) - 0.25) < 1e-9, "env_f64 rejects NaN");
    set_env(kVar, "\x0b" "0.5");
    env_bump_epoch_for_testing();
    check(std::fabs(env_f64(kVar, 0.25, 0.0, 1.0) - 0.25) < 1e-9, "env_f64 rejects leading vertical tab");
    set_env(kVar, "0x1p-1");
    env_bump_epoch_for_testing();
    check(std::fabs(env_f64(kVar, 0.25, 0.0, 1.0) - 0.25) < 1e-9, "env_f64 rejects hex float");
    set_env(kVar, "1e-400");
    env_bump_epoch_for_testing();
    check(std::fabs(env_f64(kVar, 0.25, 0.0, 1.0) - 0.25) < 1e-9, "env_f64 rejects nonzero underflow 1e-400");
    set_env(kVar, "0e-400");
    env_bump_epoch_for_testing();
    check(std::fabs(env_f64(kVar, 0.25, 0.0, 1.0) - 0.0) < 1e-9, "env_f64 accepts exact zero 0e-400");

    // 6. Enum parsing.
    set_env(kVar, "WHOLE");
    const auto hm = env_enum<HeadMode>(kVar, HeadMode::Listed,
                                       {{"listed", HeadMode::Listed}, {"whole", HeadMode::Whole}});
    check(hm == HeadMode::Whole, "env_enum matches case-insensitively");
    set_env(kVar, "item20");
    const auto big_e = env_enum<int>(
        kVar, 0,
        {{"item01", 1}, {"item02", 2}, {"item03", 3}, {"item04", 4}, {"item05", 5}, {"item06", 6},
         {"item07", 7}, {"item08", 8}, {"item09", 9}, {"item10", 10}, {"item11", 11}, {"item12", 12},
         {"item13", 13}, {"item14", 14}, {"item15", 15}, {"item16", 16}, {"item17", 17}, {"item18", 18},
         {"item19", 19}, {"item20", 20}});
    check(big_e == 20, "env_enum does not truncate tables beyond 16 entries");

    // 7. Specialized polymorphic parsers (BASALT_SUB8_GY, BASALT_DTC_TILE, BASALT_DUAL_MTP_TH).
    set_env("BASALT_SUB8_GY", "auto");
    check(env_sub8_gy() == -1, "BASALT_SUB8_GY=auto -> -1");
    set_env("BASALT_SUB8_GY", "off");
    check(env_sub8_gy() == 0, "BASALT_SUB8_GY=off -> 0");
    set_env("BASALT_SUB8_GY", "16");
    check(env_sub8_gy() == 16, "BASALT_SUB8_GY=16 -> 16");
    unset_env("BASALT_SUB8_GY");

    set_env("BASALT_DTC_TILE", "auto");
    check(env_dtc_tile(0) == 0 && env_dtc_tile(99 * 1024) == 99 * 1024,
          "BASALT_DTC_TILE=auto preserves hardware default_bytes (0 on 4070, 99 KiB on sm_90+)");
    set_env("BASALT_DTC_TILE", "default");
    check(env_dtc_tile(0) == 0 && env_dtc_tile(48 * 1024) == 48 * 1024,
          "BASALT_DTC_TILE=default preserves hardware default_bytes");
    set_env("BASALT_DTC_TILE", "a");
    check(env_dtc_tile(0) == 48 * 1024, "BASALT_DTC_TILE=a -> 48 KiB");
    set_env("BASALT_DTC_TILE", "1");
    check(env_dtc_tile(0) == 99 * 1024, "BASALT_DTC_TILE=1 -> 99 KiB");
    set_env("BASALT_DTC_TILE", "off");
    check(env_dtc_tile(99 * 1024) == 0, "BASALT_DTC_TILE=off -> 0");
    unset_env("BASALT_DTC_TILE");

    set_env("BASALT_DUAL_MTP_TH", "auto");
    check(env_dual_mtp_th() == -1.0f, "BASALT_DUAL_MTP_TH=auto -> -1.0f");
    set_env("BASALT_DUAL_MTP_TH", "off");
    check(env_dual_mtp_th() == 0.0f, "BASALT_DUAL_MTP_TH=off -> 0.0f");
    set_env("BASALT_DUAL_MTP_TH", "0.0");
    check(env_dual_mtp_th() == 0.0f, "BASALT_DUAL_MTP_TH=0.0 -> 0.0f");
    set_env("BASALT_DUAL_MTP_TH", "1e-50");
    check(env_dual_mtp_th() == -1.0f, "BASALT_DUAL_MTP_TH=1e-50 (underflows float) -> auto (-1.0f)");
    set_env("BASALT_DUAL_MTP_TH", "0.55");
    check(std::fabs(env_dual_mtp_th() - 0.55f) < 1e-6f, "BASALT_DUAL_MTP_TH=0.55 -> 0.55f");
    set_env("BASALT_DUAL_MTP_TH", "1.0");
    check(std::fabs(env_dual_mtp_th() - 0.99f) < 1e-6f, "BASALT_DUAL_MTP_TH=1.0 clamps to 0.99f");
    unset_env("BASALT_DUAL_MTP_TH");

    unset_env("BASALT_QSA_PREFILL_FP32");
    check(env_qsa_prefill_fp32() == 65536, "BASALT_QSA_PREFILL_FP32 unset defaults to 65536 blocks (256K)");
    set_env("BASALT_QSA_PREFILL_FP32", "auto");
    check(env_qsa_prefill_fp32() == 65536, "BASALT_QSA_PREFILL_FP32=auto -> 65536");
    set_env("BASALT_QSA_PREFILL_FP32", "default");
    check(env_qsa_prefill_fp32() == 65536, "BASALT_QSA_PREFILL_FP32=default -> 65536");
    set_env("BASALT_QSA_PREFILL_FP32", "0");
    check(env_qsa_prefill_fp32() == std::numeric_limits<int64_t>::max(), "BASALT_QSA_PREFILL_FP32=0 -> INT64_MAX");
    set_env("BASALT_QSA_PREFILL_FP32", "OFF");
    check(env_qsa_prefill_fp32() == std::numeric_limits<int64_t>::max(),
          "BASALT_QSA_PREFILL_FP32=OFF (uppercase) -> INT64_MAX");
    set_env("BASALT_QSA_PREFILL_FP32", "  BF16 ");
    check(env_qsa_prefill_fp32() == std::numeric_limits<int64_t>::max(),
          "BASALT_QSA_PREFILL_FP32='  BF16 ' -> INT64_MAX");
    set_env("BASALT_QSA_PREFILL_FP32", "1");
    check(env_qsa_prefill_fp32() == 0, "BASALT_QSA_PREFILL_FP32=1 -> 0");
    set_env("BASALT_QSA_PREFILL_FP32", " ON ");
    check(env_qsa_prefill_fp32() == 0, "BASALT_QSA_PREFILL_FP32=' ON ' -> 0");
    set_env("BASALT_QSA_PREFILL_FP32", "FP32");
    check(env_qsa_prefill_fp32() == 0, "BASALT_QSA_PREFILL_FP32=FP32 (uppercase) -> 0");
    set_env("BASALT_QSA_PREFILL_FP32", "tf32x3");
    check(env_qsa_prefill_fp32() == 0, "BASALT_QSA_PREFILL_FP32=tf32x3 -> 0");
    set_env("BASALT_QSA_PREFILL_FP32", "YES");
    check(env_qsa_prefill_fp32() == 0, "BASALT_QSA_PREFILL_FP32=YES -> 0");
    set_env("BASALT_QSA_PREFILL_FP32", "2048");
    check(env_qsa_prefill_fp32() == 2048, "BASALT_QSA_PREFILL_FP32=2048 -> 2048");
    set_env("BASALT_QSA_PREFILL_FP32", "99999999999999999999");
    check(env_qsa_prefill_fp32() == 65536, "BASALT_QSA_PREFILL_FP32 overflow falls back to 65536");
    set_env("BASALT_QSA_PREFILL_FP32", "-5");
    check(env_qsa_prefill_fp32() == 65536, "BASALT_QSA_PREFILL_FP32 negative falls back to 65536");
    unset_env("BASALT_QSA_PREFILL_FP32");

    // 8. Runtime latching invariance (EnvLatch & PerDeviceEnvLatch) + explicit test epoch refresh.
    set_env(kVar, "1");
    env_bump_epoch_for_testing();
    EnvLatch latched_bool([&] { return env_bool(kVar, false); });
    check(latched_bool.get() == true, "EnvLatch captures initial value");
    set_env(kVar, "0");
    check(latched_bool.get() == true, "EnvLatch stays fixed at runtime despite environment mutation");
    env_bump_epoch_for_testing();
    check(latched_bool.get() == false, "EnvLatch refreshes only when env_bump_epoch_for_testing() is called");

    int dev_calls = 0;
    PerDeviceEnvLatch dev_latch([&](int dev) {
        ++dev_calls;
        return dev * 10 + env_int(kVar, 0, 0, 100);
    });
    set_env(kVar, "7");
    env_bump_epoch_for_testing();
    check(dev_latch.get(0) == 7 && dev_latch.get(2) == 27, "PerDeviceEnvLatch computes per device");
    set_env(kVar, "9");
    check(dev_latch.get(0) == 7 && dev_latch.get(2) == 27 && dev_calls == 2,
          "PerDeviceEnvLatch caches per device without re-invoking");

    // 9. Startup active overrides summary (silent when clean, deterministic when set).
    unset_env(kVar);
    unset_env("BASALT_DEC_MOE_GLUE");
    unset_env("BASALT_HC8_FFN_Q8");
    unset_env("BASALT_BF16_MMA");
    unset_env("BASALT_QSA_DEC_TC");
    unset_env("BASALT_NVFP4_VBIAS");
    unset_env("BASALT_CONV_CACHE_LOCK");
    unset_env("BASALT_VISION_CPU");
    unset_env("_BASALT_INTERNAL_VISION_CPU");
    unset_env("BASALT_API_KEY");
    env_bump_epoch_for_testing();
    const std::string clean = active_engine_env_overrides();
    set_env("BASALT_DEC_MOE_GLUE", "0");
    set_env("BASALT_HC8_FFN_Q8", "false");
    set_env("BASALT_BF16_MMA", "1");
    set_env("BASALT_QSA_DEC_TC", "1");
    set_env("BASALT_NVFP4_VBIAS", "0");
    set_env("BASALT_CONV_CACHE_LOCK", "1");
    const std::string active = active_engine_env_overrides();
    check(active.find("BASALT_DEC_MOE_GLUE=0") != std::string::npos &&
          active.find("BASALT_HC8_FFN_Q8=false") != std::string::npos &&
          active.find("BASALT_BF16_MMA=1") != std::string::npos &&
          active.find("BASALT_QSA_DEC_TC=1") != std::string::npos &&
          active.find("BASALT_NVFP4_VBIAS=0") != std::string::npos &&
          active.find("BASALT_CONV_CACHE_LOCK=1") != std::string::npos,
          "active_engine_env_overrides lists user-set engine variables");
    unset_env("BASALT_CONV_CACHE_LOCK");
    unset_env("BASALT_QSA_UNION_CAP");
    check(env_int("BASALT_QSA_UNION_CAP", 2048, 1, 2048) == 2048, "BASALT_QSA_UNION_CAP defaults to 2048");
    set_env("BASALT_QSA_UNION_CAP", "1024");
    check(env_int("BASALT_QSA_UNION_CAP", 2048, 1, 2048) == 1024, "BASALT_QSA_UNION_CAP=1024 parses");
    set_env("BASALT_QSA_UNION_CAP", "0");
    check(env_int("BASALT_QSA_UNION_CAP", 2048, 1, 2048) == 2048, "BASALT_QSA_UNION_CAP=0 out-of-range -> 2048");
    unset_env("BASALT_QSA_UNION_CAP");
    unset_env("BASALT_I8_RASTER");
    set_env("BASALT_I8_RASTER", "4");
    check(env_int("BASALT_I8_RASTER", 0, 0, 1024) == 4, "BASALT_I8_RASTER=4 parses");
    unset_env("BASALT_I8_RASTER");
    unset_env("BASALT_DEC_MOE_GLUE");
    unset_env("BASALT_HC8_FFN_Q8");
    unset_env("BASALT_BF16_MMA");
    unset_env("BASALT_QSA_DEC_TC");
    unset_env("BASALT_NVFP4_VBIAS");
    // Internal `--vision cpu` synthesis stays silent, whereas explicit user BASALT_VISION_CPU=1 logs normally,
    // and non-engine credentials such as BASALT_API_KEY are never echoed into active_engine_env_overrides().
    set_env("BASALT_VISION_CPU", "1");
    set_env("_BASALT_INTERNAL_VISION_CPU", "1");
    set_env("BASALT_API_KEY", "super-secret-token");
    check(active_engine_env_overrides() == clean,
          "CLI-synthesized --vision cpu and non-engine BASALT_API_KEY stay silent in active_engine_env_overrides");
    unset_env("_BASALT_INTERNAL_VISION_CPU");
    check(active_engine_env_overrides().find("BASALT_VISION_CPU=1") != std::string::npos &&
          active_engine_env_overrides().find("BASALT_API_KEY") == std::string::npos,
          "explicit user BASALT_VISION_CPU=1 is logged while BASALT_API_KEY stays excluded");
    unset_env("BASALT_VISION_CPU");
    unset_env("BASALT_API_KEY");
    check(active_engine_env_overrides() == clean, "active_engine_env_overrides returns to baseline when cleared");

    return failures == 0 ? 0 : 1;
}
