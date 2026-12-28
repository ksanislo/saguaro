// src/hy4/hy4_give.hpp - HY4's give-way: a layer's expert slots in blocks that can go back (unit 4,
// docs/design/HY4-ON-HOST.md 6).  The part with no GPU in it - the block and slot arithmetic the engine's
// give_vram / take_vram run and tests/hy4_give_test.cpp checks.  (No CUDA runtime call: the reservation and
// the copies are hy4_model.cu's; the kernels read one base and a stride a layer, so the blocks are mapped
// behind one reserved range and a slot's block is slot / B - no kernel change.)
//
// Today a layer's experts are one allocation and Impl::give_way frees whole layers for good.  New, external
// path only (Options::give_way): the layer's slots in blocks of B slots, each its own allocation mapped at
// its block's offset of the reservation.  A give unmaps a block (its experts to the CPU lane, a wanted one
// moved into a lower free slot first); a take maps whole blocks back (at most the load's count - the
// reservation is the load's extent) and fills them with the most routed lane experts.  The maps stay a
// permutation: an expert with a slot has it in a mapped block, no two experts share a slot, and no expert
// is neither in a slot nor on the lane.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace hy4 {
namespace give {

// The invented block: 64 MiB of blobs or one layer's slots, whichever is less (at least one slot).
constexpr uint64_t kBlockBytes = 64ull << 20;

// A layer's slots per block: 64 MiB worth of its blobs, at most the layer's slots, at least 1.
inline int block_slots(uint64_t blob, int n_cap) {
    if (n_cap <= 0) return 1;
    if (blob == 0 || kBlockBytes / blob >= (uint64_t) n_cap) return n_cap;
    const uint64_t b = kBlockBytes / blob;
    return b < 1 ? 1 : (int) b;
}

// The blocks the reservation holds: the slots in whole blocks, the last one's slots whatever is left.
inline int n_blocks(int n_cap, int B) { return n_cap <= 0 || B <= 0 ? 0 : (n_cap + B - 1) / B; }

// Block k's slots [lo, hi) (the last block's may be fewer than B).
inline void block_range(int k, int B, int n_cap, int& lo, int& hi) {
    lo = k * B;
    hi = lo + B < n_cap ? lo + B : n_cap;
}

// One layer's state the arithmetic works on (the engine's own, per layer that has blocks).
struct State {
    int n_cap = 0;             // the reservation's slots: the layer's slots at the load
    int B = 0;                 // slots a block
    int n_blk = 0;             // n_blocks(n_cap, B)
    std::vector<char> mapped;  // [n_blk]: the block's range of the reservation is mapped (its slots may run)
    std::vector<int> slot_of;  // [n_expert]: each expert's slot, -1: the CPU lane's
    const float* score = nullptr;   // [n_expert]: the routed-ness (HY4_HOT's scores, else the profile's counts);
                                    // null: every expert scores 0 and the pick falls to the order
    int score_of(int e) const { return score != nullptr ? (int) score[e] : 0; }
};

inline State make_state(int n_cap, uint64_t blob, int n_expert) {
    State s;
    s.n_cap = n_cap;
    s.B = block_slots(blob, n_cap);
    s.n_blk = n_blocks(n_cap, s.B);
    s.mapped.assign((size_t) s.n_blk, 1);   // (the load maps them all; the tests give some back)
    s.slot_of.assign((size_t) n_expert, -1);
    return s;
}

inline int block_of(const State& s, int slot) { return slot / s.B; }

// A slot the kernels can read: one of the reservation's, in a mapped block.
inline bool slot_mapped(const State& s, int slot) {
    return slot >= 0 && slot < s.n_cap && (size_t) block_of(s, slot) < s.mapped.size() && s.mapped[(size_t) block_of(s, slot)];
}

// A block's routed-ness: the sum of its experts' scores (the ones it holds; a slot no expert holds adds
// nothing).  The blocks with the least of it give first (the pick below).
inline double block_score(const State& s, int k) {
    int lo, hi;
    block_range(k, s.B, s.n_cap, lo, hi);
    double sum = 0;
    for (int e = 0; e < (int) s.slot_of.size(); ++e)
        if (s.slot_of[e] >= lo && s.slot_of[e] < hi) sum += (double) s.score_of(e);
    return sum;
}

// The give's pick within one layer: the mapped block with the least routed experts, ties from the layer's
// end (the higher block index).  -1: no block is mapped.  (The engine picks across the card's layers by the
// same rule - the least score first, then the far ends - walking the layers and blocks from their ends and
// keeping the first strict minimum.)
inline int pick_block(const State& s) {
    int best = -1;
    double best_score = 0;
    for (int k = 0; k < s.n_blk; ++k) {
        if (!s.mapped[(size_t) k]) continue;
        const double sc = block_score(s, k);
        if (best < 0 || sc <= best_score) {   // (a tie keeps the higher block: from the layer's end)
            best = k;
            best_score = sc;
        }
    }
    return best;
}

// A move the give runs: expert e's blob from slot `from` to slot `to` (a lower free slot of a mapped block).
struct Move {
    int e, from, to;
};

// One give's decision: block k's experts, most routed first, into the lower free slots (a mapped slot below
// the block no expert holds - the lowest free one first); the experts no free slot takes go to the CPU lane
// (`gone`: their slot_of becomes -1).  The engine runs the copies, sets the maps, uploads the map and then
// unmaps the block - a slot's bytes are read until the unmap.
inline void give_plan(const State& s, int k, std::vector<Move>& moves, std::vector<int>& gone) {
    moves.clear();
    gone.clear();
    int lo, hi;
    block_range(k, s.B, s.n_cap, lo, hi);
    std::vector<int> es;
    for (int e = 0; e < (int) s.slot_of.size(); ++e)
        if (s.slot_of[e] >= lo && s.slot_of[e] < hi) es.push_back(e);
    std::stable_sort(es.begin(), es.end(), [&](int a, int b) { return s.score_of(a) > s.score_of(b); });
    // the free slots below the block, lowest first (the hottest experts take them first: `es` is sorted)
    std::vector<char> taken((size_t) s.n_cap, 0);
    for (int e = 0; e < (int) s.slot_of.size(); ++e)
        if (s.slot_of[e] >= 0 && s.slot_of[e] < s.n_cap) taken[(size_t) s.slot_of[e]] = 1;
    int next = 0;
    auto free_below = [&]() -> int {
        while (next < lo) {
            const int f = next++;
            if (!taken[(size_t) f] && slot_mapped(s, f)) return f;
        }
        return -1;
    };
    for (int e : es) {
        const int f = free_below();
        if (f >= 0) {
            taken[(size_t) f] = 1;
            moves.push_back({e, s.slot_of[(size_t) e], f});
        } else
            gone.push_back(e);
    }
}

// The take's plan: the unmapped blocks, lowest first, whole, up to `want` of them (the engine maps them -
// at most the load's count, which the reservation's extent is - and fills them).  The count planned.
inline int take_plan(const State& s, int want, std::vector<int>& blocks) {
    blocks.clear();
    for (int k = 0; k < s.n_blk && (int) blocks.size() < want; ++k)
        if (!s.mapped[(size_t) k]) blocks.push_back(k);
    return (int) blocks.size();
}

// The fill's order: the layer's CPU-lane experts (no slot), most routed first (the scores; equal scores keep
// the expert order).  The engine fills the taken blocks' slots with them, through the staging bounce.
inline std::vector<int> fill_order(const State& s) {
    std::vector<int> out;
    for (int e = 0; e < (int) s.slot_of.size(); ++e)
        if (s.slot_of[e] < 0) out.push_back(e);
    std::stable_sort(out.begin(), out.end(), [&](int a, int b) { return s.score_of(a) > s.score_of(b); });
    return out;
}

// The invariants every give and take keeps (tests/hy4_give_test.cpp checks them after every step):
//  - an expert with a slot has it in a mapped block (the kernels never read an unmapped slot),
//  - no two experts share a slot (the map is a permutation onto the slots it names),
//  - no expert is neither in a slot nor on the CPU lane (every expert's slot_of is a mapped slot or -1).
inline bool valid(const State& s) {
    std::vector<char> held((size_t) std::max(1, s.n_cap), 0);
    for (int e = 0; e < (int) s.slot_of.size(); ++e) {
        const int sl = s.slot_of[(size_t) e];
        if (sl < 0) continue;
        if (!slot_mapped(s, sl)) return false;
        if (held[(size_t) sl]) return false;
        held[(size_t) sl] = 1;
    }
    return true;
}

}  // namespace give
}  // namespace hy4