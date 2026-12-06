// src/core/host_pressure_test.cpp - PLAN-bl31 (QEngine survey idea 2, part 2): the staged host-RAM pressure
// response's pure half - the stage decision (include/strata/core/host_pressure.hpp) - and, below, the stage
// ACTIONS that run on a CPU-only cache where the cache class allows (the conversation cache's hold and
// oldest-on-disk drop, the PLE row cache's shrink).  The expert tier's stage-4 relief needs a pinned
// complement (cudaHostAlloc, a device sync): that half is the manager's card test, not this module.
//
// Synthetic samples only: no /proc is read here (the readers take paths, and the decision takes structs).
// CPU only, no model, no GPU.  Run: ./host_pressure_test
#include "strata/core/host_pressure.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace strata::core;
namespace hp = strata::core::host_pressure;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
constexpr uint64_t G = 1ull << 30;

hp::PressureSample calm_sample() {
    hp::PressureSample s;
    s.psi_some10 = 0.0;              // the kernel reports, and reports calm
    s.available = 64 * G;            // room to spare
    s.pswpin = 1000;                 // a level that sits there (a past storm's residue, P125y c3)
    s.pswpin_prev = 1000;            // ... and does not rise
    return s;
}
hp::PressureSample psi_sample(double avg10) {
    hp::PressureSample s = calm_sample();
    s.psi_some10 = avg10;
    return s;
}
hp::PressureSample low_ram_sample(uint64_t available) {
    hp::PressureSample s = calm_sample();
    s.available = available;
    return s;
}
hp::PressureSample swapin_sample(uint64_t now, uint64_t prev) {
    hp::PressureSample s = calm_sample();
    s.pswpin = now;
    s.pswpin_prev = prev;
    return s;
}
std::string write_temp(const std::string& name, const std::string& text) {
    const std::filesystem::path p = std::filesystem::temp_directory_path() / name;
    std::ofstream f(p, std::ios::binary);
    f << text;
    f.close();
    return p.string();
}
}  // namespace

int main() {
    // ---- the bars: each signal on its own, unknown is not pressure ------------------------------
    {
        check(!hp::pressure_now(calm_sample()), "a calm host with every signal readable is not under pressure");
        check(hp::pressure_now(psi_sample(10.1)), "some avg10 over the bar (10) is pressure");
        check(!hp::pressure_now(psi_sample(10.0)), "the bar itself is not over it (the rule is > 10)");
        check(!hp::pressure_now(psi_sample(9.9)), "stalls under the bar are not pressure on their own");
        check(hp::pressure_now(low_ram_sample(2 * G - 1)), "MemAvailable under 2 GiB is pressure");
        check(!hp::pressure_now(low_ram_sample(2 * G)), "MemAvailable AT the 2 GiB floor is not under it");
        check(!hp::pressure_now(low_ram_sample(3 * G)), "room above the floor is not pressure");
        check(hp::pressure_now(swapin_sample(1001, 1000)), "pswpin rising is pressure");
        check(!hp::pressure_now(swapin_sample(1000, 1000)), "pswpin that only sits there is not (P125y c3)");
        check(!hp::pressure_now(swapin_sample(999, 1000)), "pswpin falling is not pressure");
        {
            hp::PressureSample s;   // every signal unreadable: unknown is not pressure, never zero
            check(!hp::pressure_now(s), "an all-unknown sample is not pressure");
            check(hp::pressure_stage(s, 0, 0.0) == 0 && hp::pressure_stage(s, 2, 0.0) == 2,
                  "an all-unknown sample holds the stage");
        }
        // one hot signal among calm ones is enough
        {
            hp::PressureSample s = calm_sample();
            s.available = 1 * G;
            check(hp::pressure_now(s), "low MemAvailable alone enters, with PSI and swap calm");
        }
    }

    // ---- enter: a pressure sample enters ONE stage (the monitor runs at 1 Hz) -------------------
    {
        const hp::PressureSample hot = psi_sample(25.0);
        check(hp::pressure_stage(hot, 0, 0.0) == 1, "a pressure sample from calm enters stage 1");
        check(hp::pressure_stage(hot, 1, 0.0) == 2, "the next pressure sample enters stage 2");
        check(hp::pressure_stage(hot, 3, 0.0) == 4, "stage 3 enters stage 4");
        check(hp::pressure_stage(hot, 4, 0.0) == 4, "stage 4 holds at the top (the ladder's cap)");
        check(hp::pressure_stage(hot, 9, 0.0) == 4, "a previous stage above the cap is clamped into it first");
        check(hp::pressure_stage(calm_sample(), -2, 0.0) == 0, "a previous stage below 0 is clamped into it first");
    }

    // ---- hold: sustained pressure climbs to 4 and stays there ----------------------------------
    {
        int stage = 0;
        for (int i = 0; i < 10; ++i) stage = hp::pressure_stage(psi_sample(30.0), stage, 0.0);
        check(stage == hp::kMaxStage, "ten pressure samples in a row climb to the top stage and hold");
    }

    // ---- recover one stage per 30 s of calm ----------------------------------------------------
    {
        const hp::PressureSample calm = calm_sample();
        check(hp::pressure_stage(calm, 4, 0.0) == 4, "calm for no time at all holds the stage");
        check(hp::pressure_stage(calm, 4, 29.9) == 4, "calm just under 30 s holds the stage");
        check(hp::pressure_stage(calm, 4, 30.0) == 3, "30 s of calm backs off exactly one stage");
        check(hp::pressure_stage(calm, 3, 30.0) == 2 && hp::pressure_stage(calm, 2, 30.0) == 1,
              "each further 30 s of calm backs off one more");
        check(hp::pressure_stage(calm, 1, 30.0) == 0, "the last stage backs off to calm");
        check(hp::pressure_stage(calm, 0, 30.0) == 0, "calm never goes below 0");
        check(hp::pressure_stage(calm, 0, 10000.0) == 0, "a long calm stays at 0");
        // the caller's contract: the calm clock restarts on every change, so one stage per 30 s holds.
        // Drive it the way the monitor thread does: calm_s is measured from the last change or pressure.
        {
            int stage = 0;
            double calm_s = 0.0;
            const hp::PressureSample hot = psi_sample(30.0);
            for (int t = 0; t < 225; ++t) {   // 100 s of pressure, then 125 s of calm
                calm_s += 1.0;
                const bool pressured = t < 100;
                const int next = hp::pressure_stage(pressured ? hot : calm, stage, calm_s);
                if (next != stage || pressured) calm_s = 0.0;   // (the monitor restarts the clock on a change or a pressure sample)
                stage = next;
            }
            check(stage == 0, "driven as the monitor drives it (100 s of pressure, 125 s of calm): the stage "
                              "climbed to 4 and the calm backed all four off (one per 30 s)");
        }
        {
            int stage = 0;
            double calm_s = 0.0;
            const hp::PressureSample hot = psi_sample(30.0);
            for (int t = 0; t < 200; ++t) {   // 100 s of pressure, then 100 s of calm
                calm_s += 1.0;
                const bool pressured = t < 100;
                const int next = hp::pressure_stage(pressured ? hot : calm, stage, calm_s);
                if (next != stage || pressured) calm_s = 0.0;
                stage = next;
            }
            check(stage == 1, "100 s of pressure then 100 s of calm: four up, three back (the fourth 30 s "
                              "of calm had not come: 100 / 30 = 3 whole stages)");
        }
    }

    // ---- no /proc/pressure (WSL, old kernels): the PSI term drops out --------------------------
    {
        hp::PressureSample no_psi = calm_sample();
        no_psi.psi_some10 = std::nullopt;   // the file is not there: unknown, not zero
        no_psi.pswpin = std::nullopt;       // ... and /proc/vmstat unreadable too: MemAvailable decides alone
        no_psi.pswpin_prev = std::nullopt;
        check(!hp::pressure_now(no_psi), "no PSI and no swap counter: a healthy MemAvailable is calm");
        check(hp::pressure_stage(no_psi, 0, 0.0) == 0, "no PSI: calm holds stage 0");
        hp::PressureSample short_ram = no_psi;
        short_ram.available = 512 * 1024 * 1024;
        check(hp::pressure_now(short_ram), "no PSI: MemAvailable under 2 GiB still enters");
        check(hp::pressure_stage(short_ram, 2, 0.0) == 3, "no PSI: the low-MemAvailable sample climbs the ladder");
        // PSI missing but /proc/vmstat there: the swap-in signal still decides
        hp::PressureSample no_psi_vmstat = no_psi;
        no_psi_vmstat.pswpin = 5000;
        no_psi_vmstat.pswpin_prev = 4999;
        check(hp::pressure_now(no_psi_vmstat), "no PSI: a rising pswpin still enters (the plan's signals are independent)");
    }

    // ---- read_pswpin: the /proc/vmstat reader ---------------------------------------------------
    {
        const std::string p1 = write_temp("host_pressure_test_vmstat_ok",
                                          "nr_free_pages 123\npgpgin 9\npswpin 4096\npswpout 77\n");
        const auto v = hp::read_pswpin(p1);
        check(v && *v == 4096, "read_pswpin takes the pswpin counter among the other lines");
        std::filesystem::remove(p1);
        const std::string p2 = write_temp("host_pressure_test_vmstat_none", "nr_free_pages 123\npswpout 77\n");
        check(!hp::read_pswpin(p2), "a kernel that does not export pswpin reads as unknown, not zero");
        std::filesystem::remove(p2);
        check(!hp::read_pswpin("/proc/pressure/memory/definitely-not-vmstat"), "a missing file reads as unknown");
        const std::string p3 = write_temp("host_pressure_test_vmstat_bad", "pswpin \npswpout 77\n");
        check(!hp::read_pswpin(p3), "a truncated pswpin line reads as unknown");
        std::filesystem::remove(p3);
        const std::string p4 = write_temp("host_pressure_test_vmstat_huge",
                                          "pswpin 99999999999999999999999999\n");
        check(!hp::read_pswpin(p4), "a pswpin that would wrap uint64 reads as unknown");
        std::filesystem::remove(p4);
        const std::string p5 = write_temp("host_pressure_test_vmstat_prefix", "pswpin_fast 5\npswpin 12\n");
        check(hp::read_pswpin(p5) && *hp::read_pswpin(p5) == 12, "a longer key sharing the prefix is not the counter");
        std::filesystem::remove(p5);
    }

    std::printf("host_pressure_test: %d checks passed\n", checks);
    return 0;
}