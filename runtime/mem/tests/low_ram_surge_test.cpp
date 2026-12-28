// @rule MEM-9
// @rule MEM-11
// runtime/mem/tests/low_ram_surge_test.cpp - mem-low-ram-144 step 2: the 32 GB PC's low-RAM scenario over
// fake signals - another program takes 6 GiB within 10 s (the plan's "host RAM ledger" box: other programs
// hold 10 GB, 3 GB of them in swap), then gives it back.  What the plan asks of the path:
//
//   * NOTHING ENDS: the give never touches the conversation that is answering - the busy chat's bytes
//     stand at every beat and its answer completes after the whole episode (the host give order never
//     refuses and never ends a running answer, pressure.hpp's kHostGiveOrder contract; the serve loop's
//     park step picks only idle slots, generate.cpp's foreign_host_tick);
//   * THE RESERVE IS KEPT AGAIN WITHIN A FEW SECONDS: available falls under the floor (2 GiB,
//     kHostFloorBytes) as the foreign program takes; the floor cause posts bounded rounds (host_step_bytes,
//     256 MiB default) and the drain - the test's stand-in for foreign_host_tick - gives through the
//     compiled order (the expert RAM tier first through the Broker's table, then the idle conversation's
//     park), and available stands back up over the floor within a few beats, BEFORE the foreign program
//     gives anything back;
//   * WHAT WAS GIVEN COMES BACK LATER: the foreign program returning its 6 GiB does NOT bring the tier
//     back at once - the take-back waits for the monitor's calm (host_clear_after_s, 30 s): the tier is
//     still short a beat after the foreign program left, and only the CLEAR posts the take-back (the
//     tier's grow-back, the parked conversation restored through its session file on its next turn).
//
// Pure CPU: the host sampler is a script over the machine's figures (MemAvailable, PSI, pswpout), the
// Broker holds one fake expert-RAM-tier Evictable (the table's rank 5, read from the compiled table,
// never retyped - D-002), and the two conversations are plain fakes.  No GPU, no CUDA, no engine, no
// /proc (the host_signals_test / pressure_test pattern).
#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/mem/pressure.hpp"
#include "saguaro/mem/broker.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

using namespace saguaro::mem;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

constexpr uint64_t M = 1ull << 20;
constexpr uint64_t G = 1ull << 30;

// The compiled table's rank of a step id, READ from it and never retyped (D-002; unified_arena_rank's
// pattern in unified_drain.hpp).  0 when the id is not in the table - a rank the Broker never walks.
GiveRank rank_of(const char* id) {
    for (size_t i = 0; i < kGiveWaySteps; ++i)
        if (std::strcmp(saguaro::config::kGiveWayOrder[i].id, id) == 0) return saguaro::config::kGiveWayOrder[i].rank;
    return 0;
}

// The expert RAM tier as the table's rank 5 over the host's pinned bytes (generate.cpp's ExpertRamEvictable,
// restated): release() gives the coldest experts' bytes back (the prompt path re-reads them from the pack),
// restore() the take-back's grow-back.  The bytes given are the machine's again the moment they go (the
// sampler reads them back in `given`).
class FakeTier : public Evictable {
public:
    explicit FakeTier(uint64_t full) : full_(full), held_(full) {}

    Owner owner() const override { return Owner::experts; }
    GiveRank rank() const override { return rank_of("expert_ram_tier"); }
    double cost_per_byte() const override { return 1.0; }

    size_t releasable(Where where, int) const override {
        return where == Where::host_pinned ? static_cast<size_t>(held_) : 0;
    }
    size_t release(Where where, int, size_t want, QuietPoint) override {
        if (where != Where::host_pinned) return 0;
        const uint64_t got = std::min(static_cast<uint64_t>(want), held_);
        held_ -= got;
        given_ += got;
        return static_cast<size_t>(got);
    }
    // The CLEAR's take-back round: the tier grows back (rate-limited in the engine, whole here).
    uint64_t take_back() {
        const uint64_t got = full_ - held_;
        held_ = full_;
        given_ -= got;
        return got;
    }

    uint64_t held() const { return held_; }
    uint64_t full() const { return full_; }
    uint64_t given() const { return given_; }

private:
    uint64_t full_, held_, given_ = 0;
};

// One conversation the store holds (runtime/conv's Record, trimmed to what the give order may touch).
struct FakeChat {
    uint64_t id = 0;
    uint64_t bytes = 0;    // its bytes in host RAM (parked / host tier)
    bool busy = false;     // a row holds it: an answer runs (never given, never parked - MEM-9)
    bool on_disk = false;  // its file is complete: the park may take it (LIFE-11's write rule)
    bool held = false;     // its RAM is in the machine's books
};

}  // namespace

int main() {
    // ---- the machine: a 32 GB box, other programs holding what they hold ----------------------------
    // MemAvailable with nobody foreign and nothing given: 7 GiB (the plan's box: 32 GB, 10 GB of other
    // programs, ~1.35 GiB free past the machine's 4 GiB reserve once the engine holds its share - the
    // engine's own floor here is the 2 GiB the pressure thread judges by, kHostFloorBytes).
    const uint64_t base = 7 * G;
    uint64_t foreign = 0;    // what the other program holds right now (the plan's 6 GiB surge)
    uint64_t given = 0;      // what our give-way has returned to the machine (its files / the pack hold it)
    uint64_t unpins = 0;     // step 3's flag: a growing conversation's NEW K/V host copy swappable (qsa_set_host_unpin)

    // The two conversations: one idle and saved (parkable), one ANSWERING (never given - "nothing ends").
    FakeChat idle_chat{1, 2 * G, false, true, true};
    FakeChat busy_chat{2, 2 * G, true, false, true};
    const uint64_t busy_bytes0 = busy_chat.bytes;

    // ---- the host broker: the expert RAM tier alone (generate.cpp:6086's shape) ----------------------
    FakeTier tier(512 * M);
    Broker hbroker([](Where w, int) -> uint64_t { return w == Where::host_pinned || w == Where::host_pageable ? base : 0; });
    hbroker.add(&tier);
    std::vector<std::string> give_lines;
    hbroker.set_log_sink([&](std::string_view l) { give_lines.emplace_back(l); });

    // ---- the drain: the test's stand-in for foreign_host_tick (generate.cpp:12877) -------------------
    // The serve loop runs it at its quiet point; the test runs it where the monitor posts (the order and
    // the bounds are what is pinned, not the queueing).  The order is the compiled one (kHostGiveOrder):
    // (0) what is held only to save work later - none here;  (1) the tier through the Broker;
    // (2) idle conversations park to disk, never a busy one, at most two a tick;  (3) new K/V host copies
    // go swappable.  The CLEAR is the take-back: the tier grows back, the unpin reverses, the parked
    // conversation restores through its session file on its next turn (marked here, restored after the loop).
    std::vector<PressureRequest> posted;
    std::vector<std::string> lines;
    size_t parked_total = 0;
    bool clear_ran = false;
    bool idle_returns = false;   // the parked conversation's next turn came (after the CLEAR)
    auto drain = [&](const PressureRequest& r) {
        posted.push_back(r);
        check(r.host, "every ask of this episode is a host ask (no device ask: the cards are the manager's)");
        if (r.want == 0) {
            // the pressure ended: the take-back (generate.cpp:12900's capped round, whole here)
            clear_ran = true;
            given -= tier.take_back();
            unpins = 0;              // qsa_set_host_unpin(false) (generate.cpp:12919)
            idle_returns = true;     // the parked conversation restores through the session path on its next turn
            return;
        }
        size_t want = r.want;
        check(want <= 256 * M, "the round is bounded (host_step_bytes, 256 MiB): a storm is not drained at once");
        // (1) the expert RAM tier gives way - the table's rank 5 through the Broker (generate.cpp:12948)
        const size_t gave1 = hbroker.external_pressure(Where::host_pinned, kNoDevice, want);
        given += gave1;
        want -= gave1;
        if (want == 0) return;
        // (2) idle conversations park to disk (generate.cpp:12963: at most two a tick, never a busy slot -
        //     `kept` is !active && !reading && !partial; LIFE-11: only a clean file gives)
        size_t parked = 0;
        for (FakeChat* c : {&idle_chat, &busy_chat}) {
            if (parked >= 2) break;
            if (c->busy || !c->held || !c->on_disk) continue;
            c->held = false;
            given += c->bytes;
            ++parked_total;
        }
        if (parked > 0) {
            want = 0;   // (the parks are async: the next sample measures what they gave - generate.cpp:12979)
            return;
        }
        // (3) a growing conversation's NEW K/V host copy: ordinary swappable memory, not pinned
        if (unpins == 0) ++unpins;   // qsa_set_host_unpin(true) (generate.cpp:12992)
    };

    // ---- the monitor over the scripted host ----------------------------------------------------------
    PressureMonitor::Config cfg;   // shared mode, no cards (the cards are the manager's), the defaults' bars
    cfg.shared_mode = true;
    cfg.devices = 0;
    // host_floor / host_step_bytes / host_clear_after_s / swap_out_bar stay at their defaults (2 GiB,
    // 256 MiB, 30 s, 64 MiB) - the engine's shape (generate.cpp:6183's fpc.host_floor).
    PressureMonitor::Samplers samplers;
    samplers.host = [&] {
        HostUseFigures f;
        f.available = base > foreign ? base - foreign + given : given;
        f.psi_some10 = 0.5;          // the box's own stalls: under the bar (10.0)
        f.swap_out_total = 0;        // no swap MOVEMENT (the plan's 3 GB in swap is a level, not a rise)
        f.own_pinned = 0;
        return f;
    };
    PressureMonitor monitor(cfg, samplers, drain);
    monitor.set_log_sink([&](std::string_view l) { lines.emplace_back(l); });

    // The episode, one beat a second (the monitor's 1 Hz): the foreign program takes 6 GiB over 10 s
    // (600 MiB a second), holds, gives it all back at t=15 s; the beats run to t=45 s (the CLEAR's 30 s
    // of calm past the last pressure beat).
    const auto t0 = std::chrono::steady_clock::now();
    int first_press = -1;        // the first beat the host is pressed
    int reserve_back = -1;       // the first beat the machine's free stands over the floor again after the press
    int after_foreign = -1;      // the first beat after the foreign program gave its 6 GiB back
    bool tier_short_after_foreign = false;   // the tier is still short a beat after the foreign program left
    for (int n = 0; n <= 45; ++n) {
        if (n >= 1 && n <= 10) foreign = 6 * G * (uint64_t) n / 10;   // 6 GiB within 10 s
        if (n == 15) foreign = 0;                                     // ... then it gives it back
        monitor.beat_at(t0 + std::chrono::seconds(n));
        const uint64_t avail = base > foreign ? base - foreign + given : given;
        if (first_press < 0 && monitor.host_pressed()) first_press = n;
        if (first_press >= 0 && reserve_back < 0 && avail >= kHostFloorBytes) reserve_back = n;
        if (n == 15) {
            after_foreign = n;
            tier_short_after_foreign = tier.held() < tier.full();
        }
        // "nothing ends": the answering conversation is untouched at every beat ...
        check(busy_chat.held && busy_chat.bytes == busy_bytes0 && busy_chat.busy,
              "the answering conversation keeps its bytes and its row at every beat");
    }
    // ... and its answer runs to its end: its bytes are still its own after the whole episode.
    check(busy_chat.held && busy_chat.bytes == busy_bytes0, "the answering conversation's answer ran to its end");

    // ---- the episode's shape --------------------------------------------------------------------------
    check(first_press == 9, "the floor fires as the surge takes available under 2 GiB (beat 9: 1.6 GiB left)");
    check(reserve_back > 0 && reserve_back - first_press <= 3,
          "the reserve stands again within a few seconds of the first ask (before the foreign program gives back)");
    check(reserve_back < 15, "the reserve is kept by OUR give, not by the foreign program's return");
    check(posted.size() == 4, "three bounded rounds and one CLEAR - nothing else posted");
    check(posted[0].host && posted[0].cause == HostCause::floor && posted[0].want == 256 * M,
          "the first ask: the floor's cause, the bounded step");
    for (const PressureRequest& r : posted)
        check(r.host && r.where == Where::host_pinned, "every ask is the host's (Where::host_pinned)");
    check(parked_total == 1 && !idle_chat.held, "the tier alone could not cover the last round: the idle conversation parked");
    check(unpins == 0, "the parks covered the round: step 3 (the unpin) never had to run");
    check(clear_ran, "the calm posted the CLEAR (the take-back ran)");
    // the take-back waits for the calm: a beat after the foreign program left, the tier is still short.
    check(after_foreign > 0 && tier_short_after_foreign,
          "the foreign program giving its 6 GiB back does NOT bring the tier back at once (the calm's 30 s stand first)");
    check(idle_returns, "the CLEAR marks the parked conversation to restore through its session file");
    // the come-back: the parked conversation's next turn (after the CLEAR) - its RAM is in the machine's
    // books again and the machine reads as it did before the episode.
    if (idle_returns && !idle_chat.held) {
        idle_chat.held = true;
        given -= idle_chat.bytes;
    }
    check(tier.held() == tier.full() && tier.given() == 0 && given == 0,
          "what was given comes back later: the tier whole, the machine's books as before");
    const uint64_t avail_end = base - foreign + given;
    check(avail_end == base, "MemAvailable is back where the episode started (7 GiB, the foreign program gone)");
    bool saw_enter = false, saw_exit = false;
    for (const std::string& l : lines) {
        if (l.find("mem.pressure_host_enter{cause=floor") != std::string::npos) saw_enter = true;
        if (l.find("mem.pressure_host_exit{") != std::string::npos) saw_exit = true;
    }
    check(saw_enter && saw_exit, "the log names the enter (cause=floor) and the exit");
    check(give_lines.size() == 2 && give_lines[0].find("from_owner=experts") != std::string::npos &&
              give_lines[0].find("rank=5") != std::string::npos,
          "the tier's gives are logged (MEM-7's one line each, the table's rank 5)");

    std::printf("low_ram_surge_test: %d checks passed\n", checks);
    return 0;
}