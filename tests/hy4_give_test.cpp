// hy4-give-144 unit 4's card-less tests: src/hy4/hy4_give.hpp's block and slot arithmetic - the decisions
// the engine's give_vram / take_vram run (docs/design/HY4-ON-HOST.md 6.7):
//  - block_slots / n_blocks / block_range: the block (64 MiB or one layer's slots, whichever is less), the
//    blocks' count, the last block's slots whatever is left
//  - pick_block: the mapped block with the least routed experts, ties from the layer's end; -1 when none is
//    mapped (a give more than there is gives what there is)
//  - give_plan: the block's experts, most routed first, into the lower free slots (the lowest free one
//    first); the rest to the CPU lane; an empty block gives nothing and gives no one
//  - take_plan / fill_order: whole blocks back, lowest first, at most what was asked; the lane's experts,
//    most routed first
//  - valid after every step of a seeded give / take sequence: the maps a permutation (an expert with a slot
//    has it in a mapped block, no two experts share a slot) and never an expert without a slot and without
//    a lane row
#include "../src/hy4/hy4_give.hpp"

#include <cstdio>
#include <random>
#include <vector>

#define CHECK(expr)                                                          \
    do {                                                                     \
        if (!(expr)) {                                                       \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);          \
            return 1;                                                        \
        }                                                                    \
    } while (0)

namespace {

namespace G = ::hy4::give;

// The layer the engine's arithmetic works on: n_cap slots in blocks of B, the load's map (the most routed
// experts at the lowest slots: expert e at slot e), the scores falling with the expert's order.
G::State layer(int n_cap, int n_expert, int B) {
    G::State s;
    s.n_cap = n_cap;
    s.B = B;
    s.n_blk = G::n_blocks(n_cap, B);
    s.mapped.assign((size_t) s.n_blk, 1);
    s.slot_of.assign((size_t) n_expert, -1);
    for (int e = 0; e < n_cap && e < n_expert; ++e) s.slot_of[(size_t) e] = e;
    return s;
}

// The scores the layer carries: expert e's routed-ness falls with its order (the load's order).
std::vector<float> scores_of(int n_expert) {
    std::vector<float> sc((size_t) n_expert, 0.0f);
    for (int e = 0; e < n_expert; ++e) sc[(size_t) e] = (float) (1000 - e);
    return sc;
}

// One give, as the engine runs it: the pick, the plan, the moves and the gone applied, the block unmapped.
// The bytes and the copies are the engine's; this is the arithmetic alone.  Returns the block given,
// -1: nothing mapped (a give more than there is).
int give_one(G::State& s, std::vector<G::Move>& moves, std::vector<int>& gone) {
    const int k = G::pick_block(s);
    if (k < 0) return -1;
    moves.clear();
    gone.clear();
    G::give_plan(s, k, moves, gone);
    for (const G::Move& m : moves) s.slot_of[(size_t) m.e] = m.to;
    for (int e : gone) s.slot_of[(size_t) e] = -1;
    s.mapped[(size_t) k] = 0;
    return k;
}

// One take, as the engine runs it: whole blocks back, lowest first, their slots filled with the most routed
// lane experts (the fill's order, the slots in slot order).  Returns the blocks mapped.
int take_one(G::State& s, int want) {
    std::vector<int> blocks;
    const int n = G::take_plan(s, want, blocks);
    for (int k : blocks) s.mapped[(size_t) k] = 1;
    std::vector<int> slots;
    for (int k : blocks) {
        int lo, hi;
        G::block_range(k, s.B, s.n_cap, lo, hi);
        for (int f = lo; f < hi; ++f) slots.push_back(f);
    }
    const std::vector<int> order = G::fill_order(s);
    size_t i = 0;
    for (int f : slots) {
        if (i >= order.size()) break;   // (fewer lane experts than slots: the rest stand free)
        s.slot_of[(size_t) order[i++]] = f;
    }
    return n;
}

int test_block_shape() {
    // 64 MiB of blobs or one layer's slots, whichever is less
    CHECK(G::block_slots(1ull << 20, 64) == 64);   // (a 1 MiB blob: 64 slots of 64 MiB, the layer holds 64)
    CHECK(G::block_slots(1ull << 20, 65) == 64);   // (65 slots: 64 MiB's worth, not the layer's)
    CHECK(G::block_slots(1ull << 23, 100) == 8);   // (8 MiB a blob: 8 a block)
    CHECK(G::block_slots(128ull << 20, 100) == 1);   // (over 64 MiB a blob: one slot a block)
    CHECK(G::block_slots(0, 7) == 7);              // (no blob known: the layer's slots)
    CHECK(G::block_slots(1024, 0) == 1);           // (no slots: at least one)
    CHECK(G::n_blocks(0, 4) == 0 && G::n_blocks(7, 0) == 0);
    CHECK(G::n_blocks(16, 4) == 4 && G::n_blocks(17, 4) == 5 && G::n_blocks(1, 4) == 1);
    int lo, hi;
    G::block_range(0, 4, 9, lo, hi);
    CHECK(lo == 0 && hi == 4);
    G::block_range(2, 4, 9, lo, hi);
    CHECK(lo == 8 && hi == 9);   // (the last block's slots whatever is left)
    return 0;
}

int test_pick() {
    G::State s = layer(16, 24, 4);
    const std::vector<float> sc = scores_of(24);
    s.score = sc.data();
    // (all mapped: every block's score the sum of its four experts', the least at the end - the pick is 3)
    CHECK(G::pick_block(s) == 3);
    s.mapped[3] = 0;
    CHECK(G::pick_block(s) == 2);   // (the unmapped is skipped)
    s.mapped[2] = 0;
    s.mapped[1] = 0;
    s.mapped[0] = 0;
    CHECK(G::pick_block(s) == -1);   // (nothing mapped: a give more than there is gives nothing more)
    // (ties from the layer's end: both blocks score the same - the higher wins)
    G::State t = layer(8, 8, 4);
    std::vector<float> even((size_t) 8, 5.0f);
    t.score = even.data();
    CHECK(G::pick_block(t) == 1);
    return 0;
}

int test_give_plan() {
    // (16 slots, 4 a block, experts 0..15 in slots 0..15, scores falling with the slot)
    G::State s = layer(16, 24, 4);
    const std::vector<float> sc = scores_of(24);
    s.score = sc.data();
    std::vector<G::Move> moves;
    std::vector<int> gone;
    // (give the coldest block, 3: its experts 12..15 - no free slot below (every lower slot is held): all
    //  to the CPU lane)
    int k = give_one(s, moves, gone);
    CHECK(k == 3 && moves.empty() && gone.size() == 4);
    CHECK(s.mapped[3] == 0 && G::valid(s));
    // (an empty mapped block scores 0 and is picked first - it holds no expert to lose)
    G::State s2 = layer(16, 24, 4);
    const std::vector<float> sc2 = scores_of(24);
    s2.score = sc2.data();
    for (int e = 8; e < 12; ++e) s2.slot_of[(size_t) e] = -1;   // (block 2 stays mapped, its slots stand free)
    CHECK(G::valid(s2));
    k = give_one(s2, moves, gone);
    CHECK(k == 2 && moves.empty() && gone.empty() && s2.mapped[2] == 0 && G::valid(s2));
    // (the moves, as give_plan works them: block 2's experts into the lower free slots - block 1 mapped and
    //  holding free slots 4..7 (experts 4..7 on the lane): 8 -> 4, 9 -> 5, 10 -> 6, 11 -> 7, hottest first)
    G::State w = layer(16, 24, 4);
    const std::vector<float> sc3 = scores_of(24);
    w.score = sc3.data();
    for (int e = 4; e < 8; ++e) w.slot_of[(size_t) e] = -1;
    G::give_plan(w, 2, moves, gone);
    CHECK(moves.size() == 4 && gone.empty());
    CHECK(moves[0].e == 8 && moves[0].from == 8 && moves[0].to == 4);
    CHECK(moves[1].e == 9 && moves[1].to == 5 && moves[2].e == 10 && moves[2].to == 6 && moves[3].e == 11 &&
          moves[3].to == 7);
    for (const G::Move& m : moves) w.slot_of[(size_t) m.e] = m.to;
    CHECK(G::valid(w));
    // (fewer free slots than experts: the two hottest take the two free slots, the rest go to the lane)
    G::State x = layer(16, 24, 4);
    const std::vector<float> sc4 = scores_of(24);
    x.score = sc4.data();
    for (int e = 6; e < 8; ++e) x.slot_of[(size_t) e] = -1;   // (block 1's upper half free: slots 6 and 7)
    G::give_plan(x, 2, moves, gone);
    CHECK(moves.size() == 2 && gone.size() == 2);
    CHECK(moves[0].e == 8 && moves[0].to == 6 && moves[1].e == 9 && moves[1].to == 7);
    CHECK(gone[0] == 10 && gone[1] == 11);
    for (const G::Move& m : moves) x.slot_of[(size_t) m.e] = m.to;
    for (int e : gone) x.slot_of[(size_t) e] = -1;
    CHECK(G::valid(x));
    // (an empty block gives nothing and gives no one)
    G::State y = layer(16, 24, 4);
    const std::vector<float> sc5 = scores_of(24);
    y.score = sc5.data();
    for (int e = 12; e < 16; ++e) y.slot_of[(size_t) e] = -1;
    G::give_plan(y, 3, moves, gone);
    CHECK(moves.empty() && gone.empty() && G::valid(y));
    return 0;
}

int test_take_plan() {
    G::State s = layer(16, 24, 4);
    const std::vector<float> sc = scores_of(24);
    s.score = sc.data();
    std::vector<int> blocks;
    CHECK(G::take_plan(s, 2, blocks) == 0);   // (all mapped: nothing to take)
    s.mapped[1] = 0;
    s.mapped[3] = 0;
    CHECK(G::take_plan(s, 5, blocks) == 2 && blocks[0] == 1 && blocks[1] == 3);   // (lowest first, at most asked)
    s.mapped[1] = 1;
    CHECK(G::take_plan(s, 1, blocks) == 1 && blocks[0] == 3);
    // (the fill's order: the lane's experts, most routed first; equal scores keep the expert order)
    G::State t = layer(4, 8, 4);
    std::vector<float> sc2 = scores_of(8);
    t.score = sc2.data();
    for (int e = 0; e < 4; ++e) t.slot_of[(size_t) e] = e;
    std::vector<int> order = G::fill_order(t);
    CHECK(order.size() == 4 && order[0] == 4 && order[3] == 7);
    std::vector<float> even((size_t) 8, 1.0f);
    t.score = even.data();
    order = G::fill_order(t);
    CHECK(order.size() == 4 && order[0] == 4 && order[1] == 5 && order[2] == 6 && order[3] == 7);
    for (int e = 4; e < 8; ++e) t.slot_of[(size_t) e] = e - 4;
    CHECK(G::fill_order(t).empty());
    return 0;
}

// The sequence the design names: give, take, give more than there is - the maps a permutation and never an
// expert without a slot and without a lane row after every step, over a seeded mix of gives and takes.
int test_sequence() {
    std::mt19937 rng(144);
    for (int round = 0; round < 200; ++round) {
        const int n_expert = 8 + (int) (rng() % 40);
        const int n_cap = 4 + (int) (rng() % 32);
        const int B = 1 + (int) (rng() % 8);
        G::State s = layer(n_cap, n_expert, B);
        const std::vector<float> sc = scores_of(n_expert);
        s.score = sc.data();
        CHECK(G::valid(s));
        for (int step = 0; step < 60; ++step) {
            std::vector<G::Move> moves;
            std::vector<int> gone;
            if (rng() % 2 == 0) {
                CHECK(give_one(s, moves, gone) >= -1);   // (-1: a give more than there is - nothing there)
            } else
                take_one(s, 1 + (int) (rng() % 4));
            CHECK(G::valid(s));
        }
        // (give more than there is: drain every block, then the pick finds nothing and the state stands)
        std::vector<G::Move> moves;
        std::vector<int> gone;
        while (give_one(s, moves, gone) >= 0) CHECK(G::valid(s));
        CHECK(give_one(s, moves, gone) == -1);
        CHECK(G::valid(s));
        for (int e = 0; e < n_expert; ++e) CHECK(s.slot_of[(size_t) e] < 0);   // (every expert on the lane)
        // (drain the takes back and give again: every expert ends on the lane, each with its lane row)
        for (int i = 0; i < 40; ++i) take_one(s, 2);
        while (give_one(s, moves, gone) >= 0) {
            CHECK(G::valid(s));
            for (int e : gone) CHECK(s.slot_of[(size_t) e] < 0);   // (on the lane: its row is the file's)
        }
        for (int e = 0; e < n_expert; ++e) CHECK(s.slot_of[(size_t) e] < 0);   // (every expert on the lane)
        CHECK(G::valid(s));
    }
    return 0;
}

}  // namespace

int main() {
    if (test_block_shape()) return 1;
    std::puts("  block_slots / n_blocks / block_range: ok");
    if (test_pick()) return 1;
    std::puts("  pick_block: ok");
    if (test_give_plan()) return 1;
    std::puts("  give_plan: ok");
    if (test_take_plan()) return 1;
    std::puts("  take_plan / fill_order: ok");
    if (test_sequence()) return 1;
    std::puts("  the sequence: gives, takes, more than there is - the maps a permutation, every expert with a "
              "slot or a lane row");
    std::puts("hy4_give_test: ok");
    return 0;
}