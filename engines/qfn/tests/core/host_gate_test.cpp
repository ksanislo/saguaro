// P125z2 unit test (no GPU): the elastic host pool's enqueue gate never lets an enqueue overlap the
// exclusive give-back section; the epoch check marks a captured graph stale exactly after a bump; and the
// backed bound (Part 2) accepts exactly the row ranges the registration covers. Pure structs - a HostGate
// is atomics, qsa_host_write_covers is one compare.
#include "strata/core/layer.hpp"
#include "strata/core/host_gate.hpp"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

using strata::core::HostGate;
using strata::core::kHostGateExclusive;
using strata::core::kHostGateReaders;

static std::atomic<int> g_failures{0};
static void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

// 1. The ordering: readers (enqueue side) and an exclusive holder (grow/trim side) never overlap.
static void ordering_test() {
    constexpr int kReaders = 4, kWriters = 2, kIters = 3000;
    HostGate g;
    std::atomic<int> violations{0};
    std::atomic<long long> enters{0};
    std::atomic<bool> excl_section{false};   // set while the exclusive holder is INSIDE its section
    std::vector<std::thread> th;
    for (int r = 0; r < kReaders; ++r) {
        th.emplace_back([&] {
            for (int i = 0; i < kIters; ++i) {
                strata::core::host_gate_enter(g);
                // an enqueue that started must never see the exclusive holder in its section (the holder
                // only gets in after every reader left - that is the P125z2 invariant). seq_cst so the oracle
                // is sound off x86 too (finding: the relaxed flags relied on TSO).
                if (excl_section.load(std::memory_order_seq_cst)) ++violations;
                ++enters;
                strata::core::host_gate_leave(g);
            }
        });
    }
    for (int w = 0; w < kWriters; ++w) {
        th.emplace_back([&] {
            for (int i = 0; i < kIters / 50; ++i) {
                strata::core::host_gate_lock(g);   // the grow/trim side takes it exclusive
                excl_section.store(true, std::memory_order_seq_cst);
                if ((g.lk.load(std::memory_order_seq_cst) & kHostGateReaders) != 0) ++violations;
                excl_section.store(false, std::memory_order_seq_cst);
                strata::core::host_gate_unlock(g, /*bump=*/true);
                std::this_thread::yield();
            }
        });
    }
    for (auto& t : th) t.join();
    check(violations.load() == 0, "no enqueue overlaps the exclusive hold");
    check(enters.load() == (long long)kReaders * kIters, "every enqueue completed (no lost wakeup)");
    check((g.lk.load(std::memory_order_relaxed) & kHostGateExclusive) == 0, "no exclusive hold left held");
    check((g.lk.load(std::memory_order_relaxed) & kHostGateReaders) == 0, "no reader count left over");
}

// 2. The epoch: every bump (with the exclusive release) is exactly what marks a graph stale.
static void epoch_test() {
    HostGate g;
    const uint64_t e0 = strata::core::host_gate_epoch(g);
    uint64_t captured = e0;
    check(!strata::core::host_graph_stale(captured, e0), "a fresh capture is current");
    strata::core::host_gate_lock(g);
    strata::core::host_gate_unlock(g, true);      // a remap: bump
    const uint64_t e1 = strata::core::host_gate_epoch(g);
    check(e1 != e0, "the epoch moved");
    check(strata::core::host_graph_stale(captured, e1), "the captured epoch is stale after the bump");
    check(strata::core::host_epoch_ensure(captured, e1), "ensure recaptures (reports the change)");
    check(!strata::core::host_epoch_ensure(captured, e1), "and reports nothing twice (a recaptured set stands)");
    check(captured == e1 && !strata::core::host_graph_stale(captured, e1), "recaptured is current again");
    strata::core::host_gate_lock(g);
    strata::core::host_gate_unlock(g, false);     // an unregister of bytes nobody could write to
    check(strata::core::host_gate_epoch(g) == e1, "a release without a bump keeps the epoch");
    const uint64_t f0 = strata::core::host_epoch_fold(nullptr, 0);
    const uint64_t one[1] = {e1};
    check(strata::core::host_epoch_fold(one, 1) != f0, "a pool with an epoch moves the fold");
}

// 3. The Part-2 bound: rows up to `end_cell` are writable exactly while they are inside `backed`.
static void bound_test() {
    HostGate g;
    g.backed.store(100, std::memory_order_relaxed);
    strata::core::QsaState st;
    st.host_elastic = 7;
    st.host_gate = &g;
    check(strata::core::qsa_host_write_covers(st, 100), "rows up to the backed end are covered");
    check(!strata::core::qsa_host_write_covers(st, 101), "one row past it is not");
    check(!strata::core::qsa_host_write_covers(st, 1000), "far past it is not");
    st.host_gate = nullptr;
    check(strata::core::qsa_host_write_covers(st, 1LL << 40), "a pinned-whole copy is always covered");
}

// 4. Nested reader entry (finding 2): the decode path takes a guard, then calls qsa_kv_resolve, which takes a
// guard on the SAME gate. If the inner entry spun on the exclusive bit while a give-back sat draining the outer
// count, the thread - and every later grow/trim behind `g_host_mu` - would wedge. The reader side is re-entrant
// per thread, so a nested enter returns at once even with the exclusive bit set (a give-back that arrived
// between the two entries), and the nested pair is ONE reader count that the OUTERMOST leave drops. Single-
// threaded and deterministic: a broken primitive spins here and the test hangs (the timeout is the signal).
static void nesting_test() {
    HostGate g;
    strata::core::host_gate_enter(g);                                          // the outer (decode) guard
    g.lk.fetch_or(kHostGateExclusive, std::memory_order_relaxed);              // a give-back set the bit, still draining
    strata::core::host_gate_enter(g);                                          // the inner (resolve) guard: no spin
    check((g.lk.load(std::memory_order_relaxed) & kHostGateReaders) == 1, "a nested pair is one reader count");
    strata::core::host_gate_leave(g);                                          // the inner leave keeps the outer hold
    check((g.lk.load(std::memory_order_relaxed) & kHostGateReaders) == 1, "the inner leave kept the reader count");
    strata::core::host_gate_leave(g);                                          // the outermost leave releases it
    check((g.lk.load(std::memory_order_relaxed) & kHostGateReaders) == 0, "the outermost leave dropped the count");
    g.lk.fetch_and(static_cast<uint64_t>(~kHostGateExclusive), std::memory_order_relaxed);   // clear the hand-set bit
    check(strata::core::host_gate_epoch(g) == 0, "no epoch moved in the nesting test");
}

int main() {
    ordering_test();
    epoch_test();
    bound_test();
    nesting_test();
    if (g_failures.load() == 0) {
        std::printf("host_gate_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "host_gate_test: %d failures\n", g_failures.load());
    return 1;
}
