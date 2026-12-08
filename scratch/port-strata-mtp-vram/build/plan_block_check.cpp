// plan_block_check.cpp - off-card exercise of the SAGUARO_MTP_VRAM_RESERVE block wired into
// engines/qfn/src/program/generate.cpp: the block's code verbatim, against a stub of the engine's opts and
// device_free_bytes.  No GPU.  Mirrors engines/qfn/src/program/generate.cpp's plan block (search for
// "port-strata-mtp-vram" there).
#include "strata/core/mtp_reserve.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

// ---- the stubs the block reads ----------------------------------------------------------------------------
static uint64_t g_free_b = 0;
namespace strata::core { uint64_t device_free_bytes() { return g_free_b; } }

struct Opts {
    std::string mtp;
    int spec = 4;
    int64_t prefill_chunk = 0;
    bool prefill_chunk_given = false;
    int batch = 0;
    int64_t max_context = 4096;
    int vram_reserve_mib = 700;
    std::string pack;
};

static bool mtp_reserve_plan_env() { return true; }   // the block's gate, forced on here

// ---- the block, verbatim from generate.cpp (only `o.` -> `o` and the note prefix are unchanged by design) ----
static void run_plan(Opts& o) {
    if (!o.mtp.empty() && o.spec >= 2 && mtp_reserve_plan_env()) {
        const uint64_t free_b = strata::core::device_free_bytes();
        std::error_code fec;
        uint64_t file_b = 0;
        {   // the pack's size the way upstream reads the model file's: a file's own, a directory's the sum of its files
            const std::filesystem::path p(o.pack);
            std::error_code e;
            if (std::filesystem::is_regular_file(p, e)) {
                file_b = std::filesystem::file_size(p, fec);
            } else if (std::filesystem::is_directory(p, e)) {
                for (std::filesystem::recursive_directory_iterator it(p, std::filesystem::directory_options::skip_permission_denied, fec), end;
                     !fec && it != end; it.increment(fec))
                    if (it->is_regular_file(fec)) file_b += it->file_size(fec);
            }
            if (fec) file_b = 0;
        }
        const int chunk0 = o.prefill_chunk > 0 ? (int) std::min<int64_t>(o.prefill_chunk, 1073741824) : 256;
        const int slots0 = std::max(1, o.batch);
        const strata::core::MtpPlan plan_m = strata::core::mtp_plan(
            free_b >> 20, file_b >> 20, chunk0, o.prefill_chunk_given && o.prefill_chunk > 0, o.max_context, slots0,
            (uint64_t) std::max(0, o.vram_reserve_mib), false);
        for (const std::string& n : plan_m.notes) std::fprintf(stderr, "saguaro generate: note: %s\n", n.c_str());
        if (o.prefill_chunk > 0 && (uint64_t) plan_m.chunk < (uint64_t) o.prefill_chunk) o.prefill_chunk = plan_m.chunk;
        if (o.batch > plan_m.slots) o.batch = plan_m.slots;
        if (plan_m.drop_mtp) o.mtp.clear();
        else o.vram_reserve_mib = (int) std::min<uint64_t>(plan_m.reserve_mib, 2147483647u);
    }
}

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_bad; } } while (0)

int main(int, char** argv) {
    // the pack: a directory of two files, 4096 + 2048 bytes = 6 MiB... (MiB rounding: 6144 bytes >> 20 = 0 MiB; use big ones)
    const std::filesystem::path dir = std::filesystem::path(argv[0]).parent_path() / "plan_block_check_pack";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir / "sub", ec);
    { FILE* f = std::fopen((dir / "a.bin").c_str(), "wb"); std::vector<char> v(5u << 20, 0); std::fwrite(v.data(), 1, v.size(), f); std::fclose(f); }
    { FILE* f = std::fopen((dir / "sub" / "b.bin").c_str(), "wb"); std::vector<char> v(3u << 20, 0); std::fwrite(v.data(), 1, v.size(), f); std::fclose(f); }

    {   // a roomy card, default chunk (token path, 0), no batch: the reserve rises to the computed one, nothing else moves
        Opts o; o.mtp = "mtp"; o.pack = dir.string(); o.prefill_chunk = 0; o.batch = 0; o.max_context = 131072;
        g_free_b = (uint64_t) 20000 << 20;
        run_plan(o);
        CHECK(o.mtp == "mtp" && !o.mtp.empty());
        CHECK(o.prefill_chunk == 0);          // the token path stays the token path
        CHECK(o.batch == 0);
        CHECK(o.vram_reserve_mib == (int) strata::core::mtp_reserve_mib(256, 131072, 1));
    }
    {   // a roomy card, explicit chunk 1024, 4 slots: reserve for (1024, 131072, 4), chunk and slots kept
        Opts o; o.mtp = "mtp"; o.pack = dir.string(); o.prefill_chunk = 1024; o.prefill_chunk_given = true; o.batch = 4; o.max_context = 131072;
        g_free_b = (uint64_t) 20000 << 20;
        run_plan(o);
        CHECK(o.prefill_chunk == 1024 && o.batch == 4 && !o.mtp.empty());
        CHECK(o.vram_reserve_mib == (int) strata::core::mtp_reserve_mib(1024, 131072, 4));
    }
    {   // a tight card: the ladder lowers the slots first (batch 8 -> fewer), the chunk and the drafter stay
        Opts o; o.mtp = "mtp"; o.pack = dir.string(); o.prefill_chunk = 256; o.batch = 8; o.max_context = 131072;
        g_free_b = (uint64_t) 6000 << 20;
        run_plan(o);
        CHECK(!o.mtp.empty() && o.batch < 8 && o.batch >= 1);
    }
    {   // a very tight card with an explicit chunk: the chunk is never touched, the drafter goes
        Opts o; o.mtp = "mtp"; o.pack = dir.string(); o.prefill_chunk = 1024; o.prefill_chunk_given = true; o.batch = 1; o.max_context = 131072;
        g_free_b = (uint64_t) 4000 << 20;
        run_plan(o);
        CHECK(o.mtp.empty() && o.prefill_chunk == 1024);
    }
    {   // a larger user reserve wins over the computed one
        Opts o; o.mtp = "mtp"; o.pack = dir.string(); o.prefill_chunk = 256; o.batch = 1; o.max_context = 8192; o.vram_reserve_mib = 3000;
        g_free_b = (uint64_t) 20000 << 20;
        run_plan(o);
        CHECK(o.vram_reserve_mib == 3000);
    }
    {   // the spec < 2 gate: --mtp without --spec 2 is the engine's own "ignored" path, the plan stays out
        Opts o; o.mtp = "mtp"; o.spec = 1; o.pack = dir.string();
        g_free_b = (uint64_t) 20000 << 20;
        run_plan(o);
        CHECK(o.mtp == "mtp" && o.vram_reserve_mib == 700);
    }
    {   // a missing pack: the size reads 0, the plan still runs (the 1.5-GiB rule then needs free < 1500)
        Opts o; o.mtp = "mtp"; o.pack = "no/such/pack"; o.prefill_chunk = 512; o.batch = 1; o.max_context = 131072;
        g_free_b = (uint64_t) 20000 << 20;
        run_plan(o);
        CHECK(o.prefill_chunk == 512 && !o.mtp.empty());
        CHECK(o.vram_reserve_mib == (int) strata::core::mtp_reserve_mib(512, 131072, 1));
    }
    std::filesystem::remove_all(dir, ec);
    if (g_bad == 0) std::printf("plan_block_check: ok\n");
    return g_bad == 0 ? 0 : 1;
}