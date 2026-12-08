// tests/models/qwen4exp/load/ple_io_test.cpp - --ple-io auto & --ple-model source/compatibility helpers (host only)
#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/load/ple_io.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using namespace basalt::models::qwen4exp::generate;
    constexpr uint64_t GiB = 1ull << 30;
    const uint64_t table = 21760487424ull;   // 160003584 rows x 136 B (Qwen4-35B-A3B Q8_0)
    const uint64_t reserve = 4 * GiB;

    basalt::models::qwen4exp::Options opt;
    check(opt.ple_io == "auto", "Qwen4's default is auto");
    check(opt.ple_row_cache == (4LL << 20), "Qwen4's default ple_row_cache is 4M rows");
    check(opt.ple_model.empty(), "ple_model defaults to empty (use --model)");
    opt.model = "/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-UD-IQ4_XS.basalt";
    check(ple_model_source(opt) == opt.model, "ple_model_source falls back to --model");
    opt.ple_model = "/mnt/storage/doot/models/basalt/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.basalt";
    check(ple_model_source(opt) == opt.ple_model, "ple_model_source prefers --ple-model when set");
    check(!same_ple_model_path(opt.ple_model, opt.model), "distinct model and ple_model paths are not treated as same");
    check(same_ple_model_path(opt.model, opt.model), "identical path matches itself");

    // Verify filesystem equivalence across relative / symlinked paths
    {
        const auto tmp = std::filesystem::temp_directory_path() / "basalt_ple_io_test_dir";
        std::error_code ec;
        std::filesystem::remove_all(tmp, ec);
        std::filesystem::create_directories(tmp / "sub", ec);
        const auto f1 = tmp / "a.basalt";
        const auto f2 = tmp / "b.basalt";
        {
            std::ofstream(f1) << "pack-a";
            std::ofstream(f2) << "pack-b";
        }
        const auto rel_f1 = tmp / "sub" / ".." / "a.basalt";
        check(same_ple_model_path(f1.string(), rel_f1.string()), "dot-dot relative path matches canonical file");
        check(!same_ple_model_path(f1.string(), f2.string()), "two distinct files on disk do not match");
        {
            basalt::models::qwen4exp::Options opt_alias;
            opt_alias.model = f1.string();
            opt_alias.ple_model = rel_f1.string();
            check(ple_model_source(opt_alias) == opt_alias.model,
                  "ple_model_source canonicalizes dot-dot alias back to --model");
            opt_alias.ple_model = f2.string();
            check(ple_model_source(opt_alias) == f2.string(),
                  "ple_model_source keeps distinct external file path");
        }
        const auto sym = tmp / "a_link.basalt";
        std::filesystem::create_symlink(f1, sym, ec);
        if (!ec) {
            check(same_ple_model_path(f1.string(), sym.string()), "symlink to same pack matches canonical file");
            basalt::models::qwen4exp::Options opt_sym;
            opt_sym.model = f1.string();
            opt_sym.ple_model = sym.string();
            check(ple_model_source(opt_sym) == opt_sym.model,
                  "ple_model_source canonicalizes symlink alias back to --model");
        }
        std::filesystem::remove_all(tmp, ec);
    }

    // Row bounds & hash constant equality checks
    {
        basalt::kernels::PleConsts c{};
        c.mult[0] = 23703573157769ull;
        c.mult[1] = 20109073645365ull;
        c.mult[2] = 8052911324071ull;
        uint64_t off = 0;
        for (int h = 0; h < basalt::kernels::PLE_N_HEADS; ++h) {
            c.offset[h] = off;
            c.vocab[h] = 10000220ull + (uint64_t) h;
            off += c.vocab[h];
        }
        check(ple_min_rows(c) == off, "ple_min_rows sums 16 head vocab spans");
        check(ple_rows_compatible(off, c), "exact row count is compatible");
        check(ple_rows_compatible(off + 90, c), "128-row alignment padding (+90 rows) is compatible");
        check(!ple_rows_compatible(off - 1, c), "truncated table (1 row short) is rejected");
        check(!ple_rows_compatible(off + 1000000ull, c), "wrong-family table (+1M rows) is rejected");

        basalt::kernels::PleConsts c2 = c;
        check(ple_consts_equal(c, c2), "identical PleConsts compare equal");
        c2.vocab[15] += 2;
        check(!ple_consts_equal(c, c2), "modified head_vocab_sizes is detected");
        c2 = c;
        c2.mult[1] ^= 1ull;
        check(!ple_consts_equal(c, c2), "modified layer_multipliers is detected");
    }

    check(ple_auto_ram(true, true, 30 * GiB, reserve, table), "the RAM left holds the table and the reserve: RAM");
    check(!ple_auto_ram(true, true, 20 * GiB, reserve, table), "it does not: direct");
    check(ple_auto_ram(true, true, reserve + table, reserve, table), "exactly the table above the reserve: RAM");
    check(!ple_auto_ram(true, true, reserve + table - 1, reserve, table), "a byte short: direct");
    check(!ple_auto_ram(true, true, 2 * GiB, reserve, table), "less RAM than the reserve: direct");
    check(!ple_auto_ram(false, true, 60 * GiB, reserve, table), "experts left to the file keep the RAM for the OS cache: direct");
    // the reading that decides is taken after the start placed the experts and held the serving buffers: 42 GiB before
    // them, less a 16.91 GiB expert copy and a 3.95 GiB checkpoint pool, leaves 21.14 GiB, short of 20.27 + 4
    const uint64_t after = 42 * GiB - (uint64_t) (16.91 * GiB) - (uint64_t) (3.95 * GiB);
    check(!ple_auto_ram(true, true, after, reserve, table), "near the line after the experts and the pool: direct");
    check(ple_auto_ram(true, true, after + 4 * GiB, reserve, table), "4 GiB more: RAM");
    // the effective room unknown (a container limit whose usage cannot be read): direct, whatever the host shows
    check(!ple_auto_ram(true, false, 60 * GiB, reserve, table), "the RAM this process may use is unknown: direct");
    check(!ple_auto_ram(true, false, 0, reserve, table), "no reading at all: direct");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
