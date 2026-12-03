// include/strata/qwen35/kv_elastic.hpp - P4: the q36 engine's elastic K/V, the arithmetic.
//
// Every session's attention arrays (K and V of the 10 attention layers and the MTP block, [kv head][stride][256] f32)
// reserve address space for the whole --max-context and are backed in 2 MiB chunks as the conversation's cells need
// them: a start span at load (~32K cells whatever the max), then doubling grows, a trim back to the start when the
// conversation is replaced.  When the card has no room for a grow the hybrid expert slots give way (whole slots of every
// hybrid layer) and take it back after a trim; what is still short moves whole arrays of that conversation to pinned host
// memory, read by the kernels over the bus.  Pure arithmetic - no GPU - so q36_kv_elastic_test pins it on the CPU.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::qwen35::kv {

inline int64_t step_up(int64_t cells, int64_t step) {
    const int64_t s = std::max<int64_t>(step, 1);
    return (std::max<int64_t>(cells, 0) + s - 1) / s * s;
}

/// The cells a session backs for a write reaching `need` cells when it holds `backed`: the first backing takes the
/// whole ask but at least `start` (a prompt is backed ahead of need, a fresh chat pays the start), a later one doubles
/// what it holds (a long conversation pays O(log) grows), always whole steps, never past `ctx`.
inline int64_t grow_cells(int64_t backed, int64_t need, int64_t start, int64_t step, int64_t ctx) {
    if (need <= backed) return backed;
    const int64_t want = backed <= 0 ? std::max(need, start) : std::max(need, 2 * backed);
    return std::min(std::max(step_up(want, step), need), ctx);
}

/// The cells a session keeps when its conversation is replaced or ends: what `keep` cells need (whole steps), never
/// less than the start (when it held that much), never more than it holds.
inline int64_t trim_cells(int64_t backed, int64_t keep, int64_t start, int64_t step) {
    return std::min(backed, std::max(step_up(keep, step), std::min(start, backed)));
}

/// The plane stride (cells between two kv heads' planes): the context rounded up so that every plane starts on a chunk
/// (and on a host page): `row` bytes a cell, chunks of `gran` bytes.
inline int64_t plane_stride(int64_t ctx, uint64_t row, uint64_t gran) {
    const int64_t per = (int64_t) std::max<uint64_t>(gran / std::max<uint64_t>(row, 1), 1);
    return step_up(ctx, per);
}

/// Chunks [lo, hi) an array must have mapped for its first `cells` cells in plane `kh` (stride `stride` cells).
inline void plane_chunks(int kh, int64_t stride, int64_t cells, uint64_t row, uint64_t gran, int64_t& lo, int64_t& hi) {
    const uint64_t b0 = (uint64_t) kh * (uint64_t) stride * row, b1 = b0 + (uint64_t) std::max<int64_t>(cells, 0) * row;
    lo = (int64_t) (b0 / gran);
    hi = cells > 0 ? (int64_t) ((b1 + gran - 1) / gran) : lo;
}

/// Bytes one array holds at `cells` (planes x cells x row, whole chunks per plane).
inline uint64_t array_bytes(int planes, int64_t stride, int64_t cells, uint64_t row, uint64_t gran) {
    uint64_t n = 0;
    for (int kh = 0; kh < planes; ++kh) {
        int64_t lo = 0, hi = 0;
        plane_chunks(kh, stride, cells, row, gran, lo, hi);
        n += (uint64_t) (hi - lo) * gran;
    }
    return n;
}

/// How a grow that needs `need` more bytes of VRAM gets them: the free VRAM above `reserve` first, then expert slots
/// (`slot_bytes` frees one slot in every hybrid layer; at most `slots_now - slots_floor`), then whole arrays of the
/// growing conversation to host memory (each frees `array_after` of the need: its held VRAM and its share of the grow).
struct GrowPlan {
    int64_t give_slots = 0;
    int spill_arrays = 0;
    bool ok = true;
};
inline GrowPlan plan_grow(uint64_t need, uint64_t free_bytes, uint64_t reserve, uint64_t slot_bytes, int64_t slots_now,
                          int64_t slots_floor, bool give_ok, uint64_t array_after, int arrays_in_vram, bool host_ok) {
    GrowPlan p;
    const uint64_t avail = free_bytes > reserve ? free_bytes - reserve : 0;
    uint64_t shortfall = need > avail ? need - avail : 0;
    if (shortfall == 0) return p;
    if (give_ok && slot_bytes > 0 && slots_now > slots_floor) {
        const int64_t want = (int64_t) ((shortfall + slot_bytes - 1) / slot_bytes);
        p.give_slots = std::min(want, slots_now - slots_floor);
        const uint64_t got = (uint64_t) p.give_slots * slot_bytes;
        shortfall = got >= shortfall ? 0 : shortfall - got;
    }
    if (shortfall > 0 && host_ok && array_after > 0 && arrays_in_vram > 0) {
        const int64_t want = (int64_t) ((shortfall + array_after - 1) / array_after);
        p.spill_arrays = (int) std::min<int64_t>(want, arrays_in_vram);
        const uint64_t got = (uint64_t) p.spill_arrays * array_after;
        shortfall = got >= shortfall ? 0 : shortfall - got;
    }
    p.ok = shortfall == 0;
    return p;
}

/// The slots given away that come back once the conversations let go: as many as the free VRAM above `reserve` and
/// `keep_free` (the room the next grow step of the live conversations will want) holds, at most `given`.
inline int64_t take_back_slots(uint64_t free_bytes, uint64_t reserve, uint64_t keep_free, uint64_t slot_bytes,
                               int64_t given) {
    if (given <= 0 || slot_bytes == 0) return 0;
    const uint64_t floor = reserve + keep_free;
    if (free_bytes <= floor) return 0;
    return std::min<int64_t>(given, (int64_t) ((free_bytes - floor) / slot_bytes));
}

/// The bytes of a hybrid layer's slot arena that stay mapped with `slots` slots (`stride` apart, the MMQ tail after the
/// last), as whole chunks: everything from the chunk this returns on may be unmapped.
inline int64_t slot_chunks_kept(int64_t slots, uint64_t stride, uint64_t tail, uint64_t gran) {
    const uint64_t b = (uint64_t) std::max<int64_t>(slots, 0) * stride + tail;
    return (int64_t) ((b + gran - 1) / gran);
}

}  // namespace strata::qwen35::kv
