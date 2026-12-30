// tests/hy4_hot_residency_test.cpp - hy4-tiers-145 step 1 (ref/MAP-hy4.md 2.2): HY4_HOT's learned placement
// on the shared residency policy (runtime/experts, saguaro_experts_residency) makes the same choices the
// engine's own rule made - the same choices on a recorded visit list, with the numbers of both.  No recorded
// routing trace is in the tree (data/ holds profiles and synthetic tensor dumps, not --dump-routing output;
// runtime/experts/tests/residency_sim_test.cpp says the same), so the visit list is a fixed-seed synthetic
// one - the stand-in that test uses - and its numbers feed both policies: the engine's rule as it stands in
// src/hy4/hy4_model.cu's hot_rebalance before hy4-tiers-145 (the fold with the horizon's decay, the per-layer
// pairing of the layer's lowest scored VRAM experts with its highest scored CPU-lane ones, the
// ratio x resident + margin guard, the gain-sorted capped swaps), transcribed here as the reference, and
// experts::Residency per layer with the engine's settings (swap_gain = the ratio, swap_margin = the margin,
// the folded scores as the live counts - "its scores become the heat source", the table seeded from what
// stands, HY4_LEND's experts pinned).  CPU only, no GPU, no engine: a Mover stands in for the byte movement
// (the engine's HotMover's slot bookkeeping: the swap's slot to the expert coming in, the layer's lowest
// free one to a fill).  Build: see CMakeLists.txt's hy4_hot_residency_test.
#include "saguaro/experts/residency.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <vector>

using namespace saguaro::experts;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

// ---- the geometry --------------------------------------------------------------------------------
//
// 3 layers x 16 experts, 6 VRAM slots a layer, one expert's bytes a budget unit.  The engine's HY4_HOT
// defaults (src/hy4/hy4_model.cu's Hot: horizon 1024, margin 2.0, ratio 1.25).
constexpr int L = 3;
constexpr int E = 16;
constexpr int NRES = 6;
constexpr int BLOB = 1024;
constexpr double HORIZON = 1024.0, MARGIN = 2.0, RATIO = 1.25;
constexpr int TOKENS = 8;   // a round's kept tokens (the fold's decay input)

// A deterministic LCG (residency_sim_test's): the same visit list every run.
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed * 6364136223846793005ull + 1442695040888963407ull) {}
    uint64_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    int below(int n) { return n <= 0 ? 0 : (int) (next() % (uint64_t) n); }
    double uni() { return (double) (next() >> 11) / 9007199254740992.0; }
};

// The recorded visit list: per round, per layer, the kept picks' counts - the numbers both policies are
// fed.  Zipf-ish per layer (the hot experts the low indices, a stationary workload as the engines' saved
// profiles assume); with 24-56 visits over 16 experts the counts tie often enough to check the tie order
// (both order equal heats by the expert's index).
struct VisitList {
    std::vector<std::vector<std::vector<uint32_t>>> win;   // [round][L][E]
};

VisitList make_visits(uint64_t seed, int rounds) {
    Lcg rng(seed);
    VisitList v;
    v.win.resize((size_t) rounds);
    for (int r = 0; r < rounds; ++r) {
        v.win[(size_t) r].assign(L, std::vector<uint32_t>((size_t) E, 0));
        for (int l = 0; l < L; ++l) {
            double cum[(size_t) E];
            double sum = 0;
            for (int e = 0; e < E; ++e) {
                sum += 1.0 / (double) (e + 1);
                cum[(size_t) e] = sum;
            }
            const int n = 24 + rng.below(32);
            for (int i = 0; i < n; ++i) {
                const double u = rng.uni() * sum;
                int e = (int) (std::upper_bound(cum, cum + E, u) - cum);
                if (e >= E) e = E - 1;
                v.win[(size_t) r][(size_t) l][(size_t) e] += 1;
            }
        }
    }
    return v;
}

// ---- policy A: the engine's own rule, transcribed --------------------------------------------------
//
// src/hy4/hy4_model.cu's hot_rebalance as it was before hy4-tiers-145 step 1: the fold, the per-layer
// pairing, the guard in the engine's float, the gain sort and the cap; the execution is the slot
// bookkeeping (the one coming in takes the one leaving's slot - the bytes are the engine's HotMover's).
struct PolicyA {
    std::vector<std::vector<float>> score;   // [L][E]
    std::vector<std::vector<int>> slot;      // [L][E]: the slot, -1 the CPU lane's
    std::vector<std::vector<char>> lent;     // [L][E]: 1: HY4_LEND's - neither leaves nor takes a slot

    void init(const std::vector<std::vector<float>>& sc) {
        score = sc;
        slot.assign(L, std::vector<int>(E, -1));
        lent.assign(L, std::vector<char>(E, 0));
    }
    // the engine's load placement: the most routed ones by the scores (stable: equal scores by the index),
    // the first n_res of them, the slots in the experts' order
    void place_at_load() {
        for (int l = 0; l < L; ++l) {
            std::vector<int> order(E);
            for (int e = 0; e < E; ++e) order[(size_t) e] = e;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return score[(size_t) l][(size_t) a] > score[(size_t) l][(size_t) b];
            });
            std::vector<int> res(order.begin(), order.begin() + NRES);
            std::sort(res.begin(), res.end());
            for (int s = 0; s < NRES; ++s) slot[(size_t) l][(size_t) res[(size_t) s]] = s;
        }
    }
    // the fold (the engine's: sc[e] = sc[e] * decay + w[e], in float)
    void fold(const std::vector<std::vector<uint32_t>>& win) {
        const float decay = (float) std::exp(-(double) TOKENS / HORIZON);
        for (int l = 0; l < L; ++l)
            for (int e = 0; e < E; ++e)
                score[(size_t) l][(size_t) e] =
                    score[(size_t) l][(size_t) e] * decay + (float) win[(size_t) l][(size_t) e];
    }
    // the rebalance: up to max_swaps swaps (the engine's cap; the test runs it uncapped), (layer, out, in)
    std::vector<std::tuple<int, int, int>> rebalance(int max_swaps) {
        std::vector<std::tuple<float, int, int, int>> all;   // (gain, layer, out, in)
        std::vector<int> res, cpu;
        for (int l = 0; l < L; ++l) {
            const float* sc = score[(size_t) l].data();
            res.clear();
            cpu.clear();
            for (int e = 0; e < E; ++e) {
                const int sl = slot[(size_t) l][(size_t) e];
                if (sl >= 0 && sl < NRES) res.push_back(e);
                else if (sl < 0 && !lent[(size_t) l][(size_t) e]) cpu.push_back(e);
            }
            std::stable_sort(res.begin(), res.end(), [&](int a, int b) { return sc[a] < sc[b]; });
            std::stable_sort(cpu.begin(), cpu.end(), [&](int a, int b) { return sc[a] > sc[b]; });
            for (size_t i = 0; i < res.size() && i < cpu.size(); ++i) {
                if (sc[cpu[i]] <= (float) RATIO * sc[res[i]] + (float) MARGIN) break;
                all.push_back({sc[cpu[i]] - sc[res[i]], l, res[i], cpu[i]});
            }
        }
        std::stable_sort(all.begin(), all.end(),
                         [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
        if ((int) all.size() > max_swaps) all.resize((size_t) std::max(0, max_swaps));
        std::vector<std::tuple<int, int, int>> plan;
        for (const auto& s : all) {
            const int l = std::get<1>(s), out = std::get<2>(s), in = std::get<3>(s);
            const int sl = slot[(size_t) l][(size_t) out];
            slot[(size_t) l][(size_t) out] = -1;
            slot[(size_t) l][(size_t) in] = sl;
            plan.push_back({l, out, in});
        }
        return plan;
    }
};

// ---- policy B: the shared residency -------------------------------------------------------------------

// The Mover: the engine's HotMover's slot bookkeeping without the bytes (upload: the swap's slot the drop
// just freed, else the layer's lowest free one; drop: the expert out, its slot remembered).  Seeding:
// uploads only look - an expert already standing is where it stands.
struct MoverB : Mover {
    std::vector<int>& slot;
    int layer = 0;
    bool seeding = false;
    int last_freed = -1, last_out = -1;
    std::vector<std::tuple<int, int, int>>* plan = nullptr;   // (layer, out, in), as executed

    explicit MoverB(std::vector<int>& s, int l) : slot(s), layer(l) {}
    bool upload(int64_t layer_, int64_t expert, int) override {
        if (layer_ != 0 || expert < 0 || expert >= E) return false;
        const int e = (int) expert;
        if (seeding) return slot[(size_t) e] >= 0;
        // (the engine's HotMover: the swap's slot the drop just freed; a fill is refused - the old rule only
        //  ever swapped, and the policy falls through to the swap)
        const int sl = last_freed;
        last_freed = -1;
        if (sl < 0 || sl >= NRES) return false;
        slot[(size_t) e] = sl;
        if (plan && last_out >= 0 && last_out != e) plan->push_back({layer, last_out, e});
        last_out = -1;
        return true;
    }
    bool drop(int64_t layer_, int64_t expert) override {
        if (layer_ != 0 || expert < 0 || expert >= E) return false;
        const int e = (int) expert;
        if (slot[(size_t) e] < 0) return false;
        last_freed = slot[(size_t) e];
        last_out = e;
        slot[(size_t) e] = -1;
        return true;
    }
    void compute_on_cpu(int64_t, int64_t) override {}
};

// The placing Mover for the load's placement check: every upload stands (the policy's choice is the record).
struct MoverPlace : Mover {
    std::vector<int> placed;   // the experts it stands
    bool upload(int64_t, int64_t expert, int) override {
        placed.push_back((int) expert);
        return true;
    }
    bool drop(int64_t, int64_t) override { return false; }
    void compute_on_cpu(int64_t, int64_t) override {}
};

// One layer's residency the way the engine builds it in hot_rebalance: the layer's slots on its card (a
// lent expert's record a slot too, so the seed's look marks every standing expert), the folded scores the
// live counts, the engine's ratio and margin as the gain guard.
Residency layer_residency(const std::vector<float>& sc, int n_lent) {
    Facts f;
    f.geo.n_layers = 1;
    f.geo.n_expert = E;
    f.geo.layer_bytes.assign(1, (uint64_t) BLOB);
    CardOffer co;
    co.dev = 0;
    co.slot_bytes.assign((size_t) NRES + (size_t) n_lent, (uint64_t) BLOB);
    f.cards.push_back(std::move(co));
    f.layer_card.assign(1, 0);
    Usage u;
    u.n_layers = 1;
    u.n_expert = E;
    u.live.assign((size_t) E, 0.0);
    for (int e = 0; e < E; ++e) u.live[(size_t) e] = sc[(size_t) e];
    Residency r(f, std::move(u));
    r.swap_gain = RATIO;
    r.swap_margin = MARGIN;
    return r;
}

std::vector<int> residents(const std::vector<std::vector<int>>& slot, int l) {
    std::vector<int> out;
    for (int e = 0; e < E; ++e)
        if (slot[(size_t) l][(size_t) e] >= 0) out.push_back(e);
    return out;
}

std::vector<std::tuple<int, int, int>> sorted_swaps(std::vector<std::tuple<int, int, int>> v) {
    std::sort(v.begin(), v.end());
    return v;
}

// ---- the checks ---------------------------------------------------------------------------------------

// (1) the load's placement: the engine's top-n_res by the scores and the policy's place_at_load agree on
// every expert that stands, on the same numbers.
void test_load_placement(const VisitList& v) {
    std::vector<std::vector<float>> sc(L, std::vector<float>(E, 0.0f));
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < E; ++e) sc[(size_t) l][(size_t) e] = (float) v.win[0][(size_t) l][(size_t) e];
    PolicyA a;
    a.init(sc);
    a.place_at_load();
    for (int l = 0; l < L; ++l) {
        Residency r = layer_residency(sc[(size_t) l], 0);   // (none lent at the load)
        MoverPlace mp;
        r.place_at_load(mp);
        std::sort(mp.placed.begin(), mp.placed.end());
        check(mp.placed == residents(a.slot, l),
              "the load's placement: the shared policy and the engine's rule stand the same experts");
        check((int) mp.placed.size() == NRES, "the load's placement: every layer's slots are filled");
    }
}

// (2) the rebalance over the recorded visit list: every round, the two policies swap the same experts in
// and out and stand the same set afterwards - with and without a lent expert pinned.
void test_replay(uint64_t seed, int rounds, bool with_lent) {
    const VisitList v = make_visits(seed, rounds);
    std::vector<std::vector<float>> sc(L, std::vector<float>(E, 0.0f));
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < E; ++e) sc[(size_t) l][(size_t) e] = (float) v.win[0][(size_t) l][(size_t) e];
    PolicyA a;
    a.init(sc);
    a.place_at_load();
    std::vector<std::vector<int>> slot_b = a.slot;   // (the policy's own placement: it moves on its own)
    if (with_lent) {   // (HY4_LEND: layer 1's expert 0 lent a record - pinned, never a swap's)
        a.slot[1][0] = NRES;
        a.lent[1][0] = 1;
        slot_b[1][0] = NRES;
    }
    int swaps_seen = 0;
    for (int r = 0; r < rounds; ++r) {
        a.fold(v.win[(size_t) r]);   // (the engine folds once; the policy reads the folded scores)
        const std::vector<std::tuple<int, int, int>> swaps_a = a.rebalance(1 << 20);
        std::vector<std::tuple<int, int, int>> swaps_b;
        for (int l = 0; l < L; ++l) {
            int n_lent = 0;
            for (int e = 0; e < E; ++e)
                if (slot_b[(size_t) l][(size_t) e] >= NRES) ++n_lent;
            Residency rl = layer_residency(a.score[(size_t) l], n_lent);
            MoverB mv(slot_b[(size_t) l], l);
            mv.plan = &swaps_b;
            mv.seeding = true;
            rl.place_at_load(mv);   // (the seed's look: the policy's table starts at what stands)
            mv.seeding = false;
            std::vector<std::pair<int32_t, int32_t>> pins;
            for (int e = 0; e < E; ++e)
                if (slot_b[(size_t) l][(size_t) e] >= NRES) pins.push_back({0, e});
            rl.pin_step(pins.data(), (int64_t) pins.size());
            rl.step_plan(mv, ~(uint64_t) 0 / 2);
        }
        swaps_seen += (int) swaps_a.size();
        check(sorted_swaps(swaps_a) == sorted_swaps(swaps_b),
              "the rebalance: the shared policy swaps the same experts in and out");
        for (int l = 0; l < L; ++l)
            check(residents(a.slot, l) == residents(slot_b, l),
                  "the rebalance: the shared policy stands the same experts after the round");
    }
    check(swaps_seen > 0, "the replay: the visit list actually swaps (a test that never exercises the guard proves nothing)");
}

}  // namespace

int main() {
    const VisitList v = make_visits(20261230, 12);
    test_load_placement(v);
    test_replay(20261230, 12, false);
    test_replay(777, 16, true);   // (another list, and a lent expert pinned through it)
    test_replay(424242, 24, false);
    std::printf("hy4_hot_residency_test: %d checks ok\n", checks);
    return 0;
}