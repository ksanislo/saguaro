// tests/mm3_lane_split_test.cpp - maya-mm3's CPU lane / staging split and the load's RAM headroom
// (mm3-promote-145 step 2): the shared rules (runtime/experts cpu_lane.hpp's lane_stage over LaneCosts,
// ram_budget.hpp's headroom_bytes) against the engine's old ones - kept here verbatim from the deleted
// mm3_model.cu code - the same timings give the same split, at 1, 2 and 4 cards and on 2 NUMA nodes, through
// the token and window paths' decisions.  No GPU.
//     g++ -O2 -std=c++17 -Iruntime/experts/include tests/mm3_lane_split_test.cpp -o build/mm3_lane_split_test && build/mm3_lane_split_test
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "saguaro/experts/cpu_lane.hpp"
#include "saguaro/experts/ram_budget.hpp"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace ex = saguaro::experts;

// the engine's old rules, verbatim from the deleted mm3_model.cu code (the parity reference)
namespace old {

int lane_split(double lane_cpu1, double lane_cpu_add, double lane_copy, int m) {
    if (lane_copy <= 0 || m <= 0) return 0;
    const auto cpu = [&](int c) { return c > 0 ? lane_cpu1 + (c - 1) * lane_cpu_add : 0.0; };
    int best = 0;
    double bt = cpu(m);
    for (int s = 1; s <= m; ++s) {
        const double t = std::max(cpu(m - s), s * lane_copy);
        if (t < bt * 0.9) {
            bt = t;
            best = s;
        }
    }
    return best;
}

int lane_split2(double lane_cpu1, double lane_cpu_add, double lane_copy, int m) {
    if (lane_copy <= 0 || m <= 0) return 0;
    const auto cpu = [&](int c) { return c > 0 ? lane_cpu1 + (c - 1) * lane_cpu_add : 0.0; };
    int best = 0;
    double bt = cpu(m);
    for (int s = 1; s <= m; ++s) {
        const double t = std::max(cpu(m - s), ((s + 1) / 2) * lane_copy + 0.1);   // (+0.1 ms: the helper's hand-offs)
        if (t < bt * 0.9) {
            bt = t;
            best = s;
        }
    }
    return best;
}

double ram_headroom(const char* h, uint64_t total, bool hip) {
    if (h) return std::max(0.0, std::atof(h)) * (1u << 30);
    if (hip) return 16.0 * (1u << 30);
    const double t = (double) total;
    return t > 0 ? std::min(16.0, std::max(4.0, t / 10.0 / (1u << 30))) * (1u << 30) : 8.0 * (1u << 30);
}

}  // namespace old

// a made-up card's face the decisions read (helper_of_any's tests besides the node: the slot count, the slot's
// bytes - the engine's buffer tests stand for every card here having its buffers)
struct Card {
    int node = 0;
    int n_slots = 0;
    uint64_t slot_bytes = 0;
};

// the engine's helper pick (helper_of_any), cardless: the first other card on d's NUMA node with two slots to
// stage with
int helper_of(const std::vector<Card>& D, int di) {
    const int nd = D[(size_t) di].node;
    for (size_t i = 0; i < D.size(); ++i)
        if ((int) i != di && D[i].n_slots >= 2 && D[i].node == nd) return (int) i;
    return -1;
}

// one token pass's decision (mm3_model.cu's): the helper's experts, this card's staged ones - through the old
// rule or the shared one
struct Split {
    int to_help = 0, to_stage = 0;
};

Split token_split(const std::vector<Card>& D, int di, int cand, uint64_t blob, double cpu1, double add, double copy,
                  bool help_on, bool shared) {
    const ex::LaneCosts k{cpu1, add, copy};
    Split s;
    const int hi = help_on && cand >= 2 ? helper_of(D, di) : -1;
    if (hi >= 0 && D[(size_t) hi].slot_bytes >= blob) {
        const int s2 = shared ? ex::lane_stage(k, cand, 2, 0.1) : old::lane_split2(cpu1, add, copy, cand);
        s.to_help = s2 / 2;
        s.to_stage = s2 - s.to_help;
    } else {
        s.to_stage = shared ? ex::lane_stage(k, cand) : old::lane_split(cpu1, add, copy, cand);
    }
    return s;
}

int main() {
    // the split rule: the same timings give the same split as before - one link and two, every m, the measured
    // figures the engine has seen (#552's 0.40 / +0.45 and 0.44 / +1.27, the disturbed 3.98, a copy faster than
    // the lane, a lane faster than the copy, nothing measured)
    {
        const double c1s[] = {0.0, 0.05, 0.31, 0.40, 0.44, 1.00, 3.98};
        const double ads[] = {0.0, 0.05, 0.45, 1.27};
        const double cps[] = {0.0, 0.02, 0.10, 0.30, 0.87, 2.50, 5.00};
        for (double c1 : c1s)
            for (double add : ads)
                for (double cp : cps) {
                    const ex::LaneCosts k{c1, add, cp};
                    for (int m = 0; m <= 12; ++m) {
                        CHECK(ex::lane_stage(k, m) == old::lane_split(c1, add, cp, m));
                        CHECK(ex::lane_stage(k, m, 2, 0.1) == old::lane_split2(c1, add, cp, m));
                    }
                }
    }
    // the hand-off is the engine's figure to set, and it moves the two-link split (the engine's 0.1 stages 2 of
    // 3 here, none would stage 3)
    {
        const ex::LaneCosts k{1.0, 0.5, 0.4};
        CHECK(ex::lane_stage(k, 3, 2, 0.1) == 2 && ex::lane_stage(k, 3, 2, 0.0) == 3);
        CHECK(ex::lane_stage(k, 3, 2, 0.1) == old::lane_split2(1.0, 0.5, 0.4, 3));
    }
    // the topologies: 1 card (no helper), 2 on one node, 4 on two NUMA nodes, 4 on one with few slots, 2 split
    // across nodes - the token path's decision (a helper with big enough slots: two links, the copies split;
    // none: one link) and the window path's (the split capped by half the card's slots) the same as before
    // through the shared rule
    {
        const uint64_t big = (uint64_t) 1 << 30, small = (uint64_t) 1 << 20;
        const std::vector<std::vector<Card>> tops = {
            {{0, 4, big}},                                                // 1 card: no helper
            {{0, 4, big}, {0, 4, big}},                                   // 2 cards, one node
            {{0, 4, big}, {0, 4, big}, {1, 4, big}, {1, 4, big}},         // 4 cards, 2 NUMA nodes
            {{0, 2, small}, {0, 2, small}, {0, 2, small}, {0, 2, small}}, // 4 cards, one node, few small slots
            {{0, 4, big}, {1, 4, big}},                                   // 2 cards, two nodes: no helper
        };
        const double c1s[] = {0.31, 0.40, 3.98};
        const double ads[] = {0.0, 0.45, 1.27};
        const double cps[] = {0.10, 0.87, 2.50};
        for (const auto& D : tops)
            for (int di = 0; di < (int) D.size(); ++di)
                for (int cand = 0; cand <= 8; ++cand)
                    for (bool help : {false, true})
                        for (uint64_t blob : {big, big + 1})   // the helper's slots big enough / too small
                            for (double c1 : c1s)
                                for (double add : ads)
                                    for (double cp : cps) {
                                        const Split o = token_split(D, di, cand, blob, c1, add, cp, help, false);
                                        const Split n = token_split(D, di, cand, blob, c1, add, cp, help, true);
                                        CHECK(o.to_help == n.to_help && o.to_stage == n.to_stage);
                                        const int wo = std::min(cand, std::min(old::lane_split(c1, add, cp, cand),
                                                                               D[(size_t) di].n_slots / 2));
                                        const int wn = std::min(cand, std::min(ex::lane_stage(ex::LaneCosts{c1, add, cp}, cand),
                                                                               D[(size_t) di].n_slots / 2));
                                        CHECK(wo == wn);
                                    }
    }
    // the headroom reading: the shared function against the old rule - the override given / not (clamped,
    // negative and garbage alike), the AMD figure, the tenth of the RAM at the totals the machines read
    {
        const char* hs[] = {nullptr, "0", "4", "16", "20", "-3", "abc"};
        const uint64_t totals[] = {0, 8ull << 30, 40ull << 30, 91ull << 30, 200ull << 30};
        for (const char* h : hs)
            for (uint64_t t : totals)
                for (bool hip : {false, true})
                    CHECK(ex::headroom_bytes(h != nullptr, h ? std::atof(h) : 0.0, t, hip) == old::ram_headroom(h, t, hip));
        // the reading's shape: no override - AMD 16 GB whole, a tenth kept between 4 and 16, 8 GB unknown; the
        // override wins on every platform
        CHECK(ex::headroom_bytes(false, 0.0, 91ull << 30, true) == 16.0 * (double) (1u << 30));
        CHECK(ex::headroom_bytes(false, 0.0, 200ull << 30, false) == 16.0 * (double) (1u << 30));   // (a tenth: capped)
        CHECK(ex::headroom_bytes(false, 0.0, 40ull << 30, false) == 4.0 * (double) (1u << 30));     // (a tenth: 4)
        CHECK(ex::headroom_bytes(false, 0.0, 0, false) == 8.0 * (double) (1u << 30));               // (unknown: 8)
        CHECK(ex::headroom_bytes(true, -3.0, 91ull << 30, false) == 0.0);                           // (clamped)
        CHECK(ex::headroom_bytes(true, 4.0, 91ull << 30, true) == 4.0 * (double) (1u << 30));       // (AMD too)
    }
    std::puts("mm3 lane split: the shared split rule against the engine's old one (one link, two links, the "
              "hand-off's figure), the same splits at 1, 2 and 4 cards and on 2 NUMA nodes through the token and "
              "window paths, the headroom reading against the old rule passed");
    return 0;
}