// include/strata/program/slot_fit.hpp - whether the next --batch slot session may still be carved without
// starving the expert cache (the Mac card's finding 2b, after MP4/MP5).  No GPU needed: the whole rule is
// arithmetic, so a CPU test (tests/program/qfn_slot_fit_test.cpp) holds it on any machine.
//
// generate.cpp carves every --batch slot its CUDA-shaped session: a whole SessionState at --max-context
// (ring, state, tables - 6.56 GiB each at 262144; the engine's own line: "2 slot sessions on CUDA0 (6.56 GiB
// each); 0.36 GiB free").  On a CUDA card that is the trade the line printed after the carve says is being
// struck ("the slot sessions take X GiB of VRAM that the expert cache would otherwise hold"), and the
// cudaMalloc itself refuses when the card runs out.  On a 32 GB Mac at 262144 the malloc did NOT refuse:
// two of those carves left 0.36 GiB, the expert cache ended at 0 slots, the residency table was never sized
// (host_res empty), and the adaptive tier read past it (r[e], a fault at 0x0 on the first two requests).
//
// The rule that refuses that instead: a slot is carved only when, after its bytes, the card keeps BOTH the
// reserve the expert-cache sizing is allowed to shrink to (generate.cpp's kSmallReserveMib, #496) AND a
// working cache - the same minimum that sizing enforces (#174/#496: with the prompt path borrowing, the
// 256-token chunk's buffers plus the 128 slots a loan leaves; one slot otherwise).  A card that fails it
// gets fewer slots; at fit < 2 the batch turns itself off with the line the malloc-failure path already
// says, and the engine answers one at a time.  Solo runs may still start with no cache (slow, uncached);
// a BATCH may not, because its tier runs against the residency table the empty cache never built.
//
// What the Mac's window actually needs per conversation is its own state set - about 122 MB with the lazy
// K/V - so the whole-session carve is what costs GiB here.  Making the Metal slot sessions lean is the
// card's alternative fix; it touches code no machine in this worktree can compile, so the clamp (which
// needs no Metal build to test) is what a fix round carries, and the lean carve stays written down as the
// follow-up (see the report).
#pragma once

#include <cstdint>

namespace strata::program::slot_fit {

/// The reserve an auto-sized cache may be lowered to: the same 300 MiB as generate.cpp's kSmallReserveMib
/// (#496: below it a card ends with less than the 256 MiB the serve check calls LOW).  The CPU test pins
/// the two figures equal, so they cannot drift.
constexpr uint64_t kReserveFloorMib = 300;

/// Whether the next --batch slot session can be carved from `free_b` bytes of device-free memory.  A slot
/// fits when what is left after its `slot_bytes` still covers the reserve floor AND a working expert cache
/// of `min_slots` slots of `blob` bytes each (the #496 minimum the cache sizing itself enforces).  A figure
/// of 0 where a size is expected means the card cannot be sized: refuse (the caller then takes the fewer-
/// slots path: fit < 2 turns --batch off with its existing line).
inline bool slot_still_fits(uint64_t free_b, uint64_t slot_bytes, uint64_t blob, uint64_t min_slots) {
    if (slot_bytes == 0 || blob == 0) return false;
    const uint64_t floor_b = (kReserveFloorMib << 20) + blob * (min_slots == 0 ? 1 : min_slots);
    return free_b >= slot_bytes + floor_b;
}

}  // namespace strata::program::slot_fit
