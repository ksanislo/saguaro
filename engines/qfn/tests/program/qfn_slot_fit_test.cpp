// tests/program/qfn_slot_fit_test.cpp - the Mac card's slot-fit arithmetic (slot_fit.hpp, finding 2b), on any
// CPU: the card's fault was a --batch 2 start whose two CUDA-shaped 6.56 GiB slot sessions ate the free
// memory, the expert cache ended at 0 slots, the residency table was never sized and the adaptive tier read
// past the empty host_res (signal 11 at 0x0).  The rule: a slot is carved only when the card keeps a working
// expert cache behind it.  Header-only arithmetic - no GPU, no Metal, the card's numbers checked as plain
// integers.
#include "strata/program/slot_fit.hpp"

#include <cstdint>
#include <cstdio>

namespace {

using strata::program::slot_fit::slot_still_fits;

constexpr uint64_t GIB = 1ull << 30;
constexpr uint64_t MIB = 1ull << 20;

int g_bad = 0;

void expect(bool ok, const char* what) {
    std::printf("  %-64s %s\n", what, ok ? "OK" : "*** WRONG ***");
    if (!ok) ++g_bad;
}

}  // namespace

int main() {
    using strata::program::slot_fit::kReserveFloorMib;

    // The floor's pairing: the header's reserve floor is generate.cpp's kSmallReserveMib (#496) - the same
    // 300 MiB the expert-cache sizing itself lowers to.  Two transcriptions of one number: this is the pin.
    expect(kReserveFloorMib == 300, "the reserve floor is generate.cpp's kSmallReserveMib (300 MiB)");

    // The Mac card, 262144: ~13.5 GiB free after the solo session, the CUDA-shaped slot session 6.56 GiB,
    // the expert cache's floor the 128 loan-kept slots (+ the reserve) at ~10 MiB of blob.  Slot 1 still
    // leaves a working cache; slot 2 would leave 0.36 GiB - exactly the state the card segfaulted in - so
    // the rule must refuse it, and the caller's fit < 2 turns --batch off instead.
    const uint64_t slot = (uint64_t) (6.56 * (double) GIB), blob = 10 * MIB, floor_slots = 150;
    const uint64_t free1 = (uint64_t) (13.48 * (double) GIB);
    expect(slot_still_fits(free1, slot, blob, floor_slots), "262K Mac: slot 1 fits behind a working cache");
    const uint64_t free2 = free1 - slot;                                  // the 6.92 GiB left after slot 1
    expect(!slot_still_fits(free2, slot, blob, floor_slots),
           "262K Mac: slot 2 would starve the cache: refused (batch off, not segfault)");
    expect(!slot_still_fits((uint64_t) (0.36 * (double) GIB), slot, blob, 1),
           "262K Mac: no slot carves from the 0.36 GiB the two CUDA carves left");

    // The Mac's own per-conversation state set (the window's, with the lazy K/V) is ~122 MB: even the lean
    // carve (SAGUARO_ELASTIC_SLOTS) may not take the last of the cache's room.
    expect(!slot_still_fits(1 * GIB, (uint64_t) (0.12 * (double) GIB), blob, floor_slots),
           "the lean slot refuses too when the cache floor does not stand");

    // The 32768 context the Mac card PASSED with --parallel 2: 0.82 GiB sessions leave the cache room for
    // both slots (and more) - the clamp must not touch that layout.
    const uint64_t s32k = (uint64_t) (0.82 * (double) GIB);
    const uint64_t f32k = (uint64_t) (11.8 * (double) GIB);
    expect(slot_still_fits(f32k, s32k, blob, floor_slots), "32K Mac: slot 1 fits");
    expect(slot_still_fits(f32k - s32k, s32k, blob, floor_slots), "32K Mac: slot 2 fits (both answer)");
    expect(slot_still_fits(f32k - 2 * s32k, s32k, blob, floor_slots), "32K Mac: a third slot still fits");

    // The rule's own arithmetic: the boundary fits (>=), one byte below refuses; min_slots 0 means one
    // slot (a cache with nothing is not a cache); a size that cannot be read refuses rather than carves.
    const uint64_t floor_b = 300 * MIB + 2 * blob;
    expect(slot_still_fits(slot + floor_b, slot, blob, 2), "free exactly at slot+reserve+2 slots: fits");
    expect(!slot_still_fits(slot + floor_b - 1, slot, blob, 2), "one byte short: refused");
    expect(slot_still_fits(slot + 300 * MIB + blob, slot, blob, 0), "min_slots 0 counts as one slot");
    expect(!slot_still_fits(100 * GIB, 0, blob, 1), "a 0-byte slot: refused (cannot size the carve)");
    expect(!slot_still_fits(100 * GIB, slot, 0, 1), "a 0-byte blob: refused (no cache floor to keep)");

    std::printf("\nqfn slot fit: %d failures\n", g_bad);
    if (g_bad == 0) std::printf("qfn_slot_fit_test OK\n");
    return g_bad ? 1 : 0;
}
