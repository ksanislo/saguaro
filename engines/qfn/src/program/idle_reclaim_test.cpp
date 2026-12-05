// idle_reclaim.hpp: qe1 - when an idle --batch slot gives its VRAM back under pressure (SAGUARO_ELASTIC_IDLE_FAST_S).
#include "strata/program/idle_reclaim.hpp"

#include <cstdio>

using strata::program::IdleVerdict;
using strata::program::cache_short;
using strata::program::idle_reclaim;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // the cache's hold level: short under 90% of its slots (QEngine's bar)
    CHECK(cache_short(899, 1000));             // 89.9%: short
    CHECK(!cache_short(900, 1000));            // 90%: not short
    CHECK(cache_short(0, 1000));               // every slot given: short
    CHECK(!cache_short(1000, 1000));           // whole: not short
    CHECK(!cache_short(1200, 1000));           // past full (a lending cache): not short
    CHECK(!cache_short(10, 0));                // no cache: nothing to be short of
    CHECK(!cache_short(-1, 1000));             // a negative hold counts as nothing, not as pressure
    CHECK(cache_short(94, 100, 95));           // the bar moves with its argument
    CHECK(!cache_short(95, 100, 95));

    // the decision, the live shapes: the timer 300 s (the T4 setups run 300), the fast wait 2 s
    const double timer = 300.0, fast = 2.0;
    // the moving conversation never gives way - pressure, decoding beside it, a long stretch: nothing
    CHECK(idle_reclaim(1000.0, true, true, true, fast, timer) == IdleVerdict::None);
    CHECK(idle_reclaim(1000.0, true, false, false, fast, timer) == IdleVerdict::None);
    CHECK(idle_reclaim(301.0, true, true, true, fast, timer) == IdleVerdict::None);
    // pressure + another conversation decoding: the fast wait, at and past it
    CHECK(idle_reclaim(2.0, false, true, true, fast, timer) == IdleVerdict::Fast);
    CHECK(idle_reclaim(5.0, false, true, true, fast, timer) == IdleVerdict::Fast);
    CHECK(idle_reclaim(1.9, false, true, true, fast, timer) == IdleVerdict::None);   // not yet
    // no pressure (the cache whole): the fast wait never fires, however long the stretch
    CHECK(idle_reclaim(299.0, false, true, false, fast, timer) == IdleVerdict::None);
    // nobody else decoding: the fast wait never fires either
    CHECK(idle_reclaim(10.0, false, false, true, fast, timer) == IdleVerdict::None);
    // the timer, as before the policy: at and past it, with or without pressure
    CHECK(idle_reclaim(300.0, false, false, false, fast, timer) == IdleVerdict::Timer);
    CHECK(idle_reclaim(300.0, false, true, true, fast, timer) == IdleVerdict::Timer);
    CHECK(idle_reclaim(299.9, false, true, true, fast, timer) == IdleVerdict::Fast);
    // the fast wait off (SAGUARO_ELASTIC_IDLE_FAST_S=0, or below): the timer alone
    CHECK(idle_reclaim(10.0, false, true, true, 0.0, timer) == IdleVerdict::None);
    CHECK(idle_reclaim(-1.0, false, true, true, 0.0, timer) == IdleVerdict::None);
    CHECK(idle_reclaim(301.0, false, true, true, -2.0, timer) == IdleVerdict::Timer);
    // the default timer's shape (120 s, the engine's default)
    CHECK(idle_reclaim(119.0, false, true, true, fast, 120.0) == IdleVerdict::Fast);
    CHECK(idle_reclaim(120.0, false, false, false, fast, 120.0) == IdleVerdict::Timer);
    if (fails == 0) std::printf("idle_reclaim_test: all passed\n");
    return fails == 0 ? 0 : 1;
}