// src/ds4/ds4_read_yield.hpp - the give-way of one prompt read, pure: what the engine's run of chunks does with a
// Stop and a yield asked while its main thread waits, and what it reports as read.  Tested in
// tests/ds4_read_yield_test.cpp (no device, no engine).
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

namespace maya::ds4 {

// (ds4-read-yield-145) Ling's ReadFeed, ported (src/ling/ling_host_seam.hpp:45-62): its `blk > 0` is the guard
// here - **the first chunk is always read**.  A yield seen before the first chunk starts would end the call with
// fed() 0, and the host reads a stopped call with done 0 and no parts as a cancel
// (runtime/sched/src/host_loop.cpp read_ended), so a read the plan meant to keep would end.  A Stop is never held:
// a cancel ends the read wherever it stands, done 0 and all, and that is the cancel's own meaning.
//
// `started` is the last chunk index a device started (-1: none yet) - the run's own figure, so on several cards
// every device stops at the one chunk all of them reach (Impl::chunk_go / past_halt).
struct ReadYield {
    // May the run end now, and on which flag?  (`stop`: a Stop was asked; `yield`: a yield was asked.)
    static constexpr bool takes(bool stop, bool yield, int started) { return stop || (yield && started >= 0); }
    // The chunk the run ends at: the one past the last a device started, at most the run's own count - a yield at
    // the last chunk leaves nothing to give way for.
    static constexpr int halt_at(int started, int chunks) { return std::min(started + 1, chunks); }
    // The tokens read when the run ends at chunk `k` of a run whose chunks start at p0 (positions, in chunk
    // order): the ones before it, or all of them once the end is past the last chunk.  Never 0 for a yield -
    // that is the guard above.
    static int64_t tokens_read(std::span<const int64_t> p0, int k, int64_t n) {
        return k >= 0 && k < (int) p0.size() ? (int64_t) (p0[(size_t) k] - p0[0]) : n;
    }
};

}  // namespace maya::ds4