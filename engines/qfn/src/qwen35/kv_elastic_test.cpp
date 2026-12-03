// P4 (q36): the elastic K/V's arithmetic (include/strata/qwen35/kv_elastic.hpp) on the CPU - the start a session pays
// whatever --max-context says, the doubling grows, the trim, the chunk ranges of the planes, and the give-way order
// (free VRAM, then expert slots, then whole arrays to host memory) with the take-back after a trim.
#include "strata/qwen35/kv_elastic.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::qwen35::kv;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
constexpr uint64_t ROW = 256 * 4;          // one cell of one kv head's plane: head dim 256, f32
constexpr uint64_t GRAN = 2ull << 20;      // the CUDA chunk
constexpr int64_t STEP = 2048;             // cells a chunk holds per plane
constexpr int64_t START = 32768;
}  // namespace

int main() {
    // ---- the start: the same at any max
    for (int64_t ctx : {32768LL, 262144LL, 1048576LL})
        check(grow_cells(0, 1, START, STEP, ctx) == START, "a fresh chat backs the start span, whatever the max");
    check(grow_cells(0, 1, START, STEP, 8192) == 8192, "...never more than the context");
    check(grow_cells(0, 100000, START, STEP, 1048576) == step_up(100000, STEP), "a long prompt is backed whole, ahead");
    // ---- doubling: O(log) grows to 1M
    {
        int64_t b = grow_cells(0, 1, START, STEP, 1048576), n = 1;
        for (int64_t need = START + 1; need <= 1048576; need += 4096) {
            const int64_t nb = grow_cells(b, need, START, STEP, 1048576);
            check(nb >= need && nb % STEP == 0 && nb <= 1048576, "a grow covers the need in whole steps, capped");
            if (nb != b) ++n;
            b = nb;
        }
        check(b == 1048576 && n <= 7, "32K -> 1M in a handful of grows");
    }
    check(grow_cells(40960, 40000, START, STEP, 1048576) == 40960, "backed already: nothing to do");
    check(grow_cells(32768, 1048000, START, STEP, 1048576) == 1048576, "the cap at the context");
    check(grow_cells(32768, 1048576, START, STEP, 1000000) == 1000000, "a context that is not a whole step");
    // ---- trim
    check(trim_cells(524288, 0, START, STEP) == START, "a replaced conversation keeps the start");
    check(trim_cells(524288, 70000, START, STEP) == step_up(70000, STEP), "...or what its kept cells need");
    check(trim_cells(8192, 0, START, STEP) == 8192, "never more than it holds");
    // ---- planes on chunk bounds
    {
        const int64_t s = plane_stride(1000000, ROW, GRAN);
        check(s % STEP == 0 && s >= 1000000 && s < 1000000 + STEP, "the plane stride rounds the context to a chunk");
        int64_t lo, hi;
        plane_chunks(0, s, START, ROW, GRAN, lo, hi);
        check(lo == 0 && hi == START / STEP, "plane 0's start span: its first chunks");
        plane_chunks(1, s, START, ROW, GRAN, lo, hi);
        check(lo == s / STEP && hi == lo + START / STEP, "plane 1's start span: from its own first chunk");
        plane_chunks(1, s, 0, ROW, GRAN, lo, hi);
        check(lo == hi, "nothing backed: no chunks");
        plane_chunks(1, s, 1, ROW, GRAN, lo, hi);
        check(hi == lo + 1, "one cell: one chunk");
        check(array_bytes(2, s, START, ROW, GRAN) == 2 * START * ROW, "an array's bytes at the start: 2 planes x 32K x 1 KiB");
        // one session at the start: 22 arrays (K and V of 10 attention layers and the MTP block) = 1.375 GiB
        check(22 * array_bytes(2, s, START, ROW, GRAN) == 22ull * 64 * (1ull << 20), "a session's start: 1.375 GiB");
    }
    // ---- give way: free first, then slots, then arrays to host
    {
        const uint64_t MiB = 1ull << 20, slot = 70 * MiB;   // one slot in each of 41 hybrid layers, ~1.7 MiB each
        GrowPlan p = plan_grow(100 * MiB, 1000 * MiB, 256 * MiB, slot, 200, 8, true, 64 * MiB, 22, true);
        check(p.ok && p.give_slots == 0 && p.spill_arrays == 0, "room on the card: no one gives");
        p = plan_grow(1000 * MiB, 300 * MiB, 256 * MiB, slot, 200, 8, true, 64 * MiB, 22, true);
        check(p.ok && p.give_slots == (int64_t) ((956 * MiB + slot - 1) / slot) && p.spill_arrays == 0,
              "short: the expert slots give the shortfall, whole slots");
        p = plan_grow(1000 * MiB, 300 * MiB, 256 * MiB, slot, 10, 8, true, 64 * MiB, 22, true);
        check(p.ok && p.give_slots == 2 && p.spill_arrays == (int) ((956 * MiB - 2 * slot + 64 * MiB - 1) / (64 * MiB)),
              "slots at their floor: the rest goes to host memory, whole arrays");
        p = plan_grow(1000 * MiB, 300 * MiB, 256 * MiB, slot, 200, 8, false, 64 * MiB, 22, true);
        check(p.ok && p.give_slots == 0 && p.spill_arrays > 0, "no hybrid slots (every expert resident): host memory");
        p = plan_grow(100000 * MiB, 0, 256 * MiB, slot, 10, 8, true, 64 * MiB, 22, true);
        check(!p.ok && p.spill_arrays == 22, "more than everything: refused (the conversation ends there)");
        p = plan_grow(1000 * MiB, 0, 256 * MiB, slot, 8, 8, true, 64 * MiB, 22, false);
        check(!p.ok && p.give_slots == 0 && p.spill_arrays == 0, "no host spill allowed and no slots: refused");
        // take back after a trim, keeping the next grow's room
        check(take_back_slots(2000 * MiB, 256 * MiB, 512 * MiB, slot, 30) == (int64_t) ((1232 * MiB) / slot),
              "a trim's room comes back as slots, keeping the next step's room");
        check(take_back_slots(2000 * MiB, 256 * MiB, 0, slot, 3) == 3, "...never more than were given");
        check(take_back_slots(500 * MiB, 256 * MiB, 512 * MiB, slot, 30) == 0, "...and none while the card is short");
        // a slot arena keeps whole chunks up to its last slot and the MMQ tail
        check(slot_chunks_kept(0, 1800000, 4096, GRAN) == 1, "an empty arena keeps the tail's chunk");
        check(slot_chunks_kept(10, 1800000, 4096, GRAN) == (int64_t) ((10ull * 1800000 + 4096 + GRAN - 1) / GRAN),
              "ten slots keep the chunks they touch");
    }
    std::printf("q36 kv elastic: %d checks passed\n", checks);
    return 0;
}
