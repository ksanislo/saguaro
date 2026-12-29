// tests/ds4_read_yield_test.cpp - the read's give-way (src/ds4/ds4_read_yield.hpp): a yield waits for the first
// chunk (Ling's `blk > 0`, src/ling/ling_host_seam.hpp:51), a Stop never does, and the tokens a run reports are
// never 0 on a yield.  CPU only, no engine, no device.
#include "../src/ds4/ds4_read_yield.hpp"

#include <climits>
#include <cstdio>
#include <vector>

namespace d = maya::ds4;

static int fails = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);  \
            ++fails;                                                  \
        }                                                             \
    } while (0)

namespace {

// One run of chunks as forward_chunks plans it: `chunks` of `per` tokens starting at `pos`.
struct Run {
    int pos = 1000, per = 8192, chunks = 4;
    std::vector<int64_t> p0() const {
        std::vector<int64_t> v;
        for (int k = 0; k < chunks; ++k) v.push_back(pos + k * per);
        return v;
    }
    int64_t n() const { return (int64_t) per * chunks; }
};

// The engine's wait loop, as Impl::forward_chunks runs it: every pass asks the two flags and the last chunk a
// device started, and the run ends at the first pass that takes one.  (`started` is halt_seen: the device
// threads' figure, -1 before any chunk starts.)
struct Wait {
    int halt_k = INT_MAX;
    bool yielding = false, stopping = false, halting = false;
    int passes = 0;
    // one pass: the flags asked and how far the devices have got.  Returns the run's end (halt_k) or -1.
    int pass(bool stop, bool yield, int started) {
        ++passes;
        if (stop || yield) {
            const bool end = d::ReadYield::takes(stop, yield, started);   // (the guard: a yield waits, a Stop never does)
            if (end) {
                stopping = stopping || stop;
                yielding = !stopping;
                halting = true;
                if (halt_k == INT_MAX) halt_k = d::ReadYield::halt_at(started, 4);
            }
        }
        return halting ? halt_k : -1;
    }
    // what the run reports as read (the engine's `took`): all of it unless a yield cut it
    int64_t took(const Run& r) const {
        return yielding ? d::ReadYield::tokens_read(r.p0(), halt_k, r.n()) : r.n();
    }
};

}  // namespace

int main() {
    const Run r;   // 4 chunks of 8192 from position 1000: 32768 tokens
    const std::vector<int64_t> p0 = r.p0();

    {   // takes(): a Stop always ends the run; a yield only once a chunk is through
        CHECK(!d::ReadYield::takes(false, false, -1) && !d::ReadYield::takes(false, false, 0));
        CHECK(d::ReadYield::takes(true, false, -1) && d::ReadYield::takes(true, false, 3));   // (a cancel: wherever it stands)
        CHECK(!d::ReadYield::takes(false, true, -1));                                         // (before the first chunk: held)
        CHECK(d::ReadYield::takes(false, true, 0) && d::ReadYield::takes(false, true, 3));
        CHECK(d::ReadYield::takes(true, true, -1));
    }
    {   // halt_at(): the chunk past the last one started, at most the run's own count
        CHECK(d::ReadYield::halt_at(-1, 4) == 0);   // (a Stop before the first chunk: nothing read)
        CHECK(d::ReadYield::halt_at(0, 4) == 1 && d::ReadYield::halt_at(2, 4) == 3);
        CHECK(d::ReadYield::halt_at(3, 4) == 4);   // (the last chunk: nothing left to give way for)
        CHECK(d::ReadYield::halt_at(9, 4) == 4);   // (clamped: no chunk past the run's)
    }
    {   // tokens_read(): the chunks before the end, all of them once the end is past the last
        CHECK(d::ReadYield::tokens_read(p0, 0, r.n()) == 0);
        CHECK(d::ReadYield::tokens_read(p0, 1, r.n()) == 8192);
        CHECK(d::ReadYield::tokens_read(p0, 2, r.n()) == 16384);
        CHECK(d::ReadYield::tokens_read(p0, 3, r.n()) == 24576);
        CHECK(d::ReadYield::tokens_read(p0, 4, r.n()) == r.n());
        CHECK(d::ReadYield::tokens_read(p0, INT_MAX, r.n()) == r.n());
        CHECK(p0[1] - p0[0] == 8192 && p0[3] - p0[0] == 24576);
    }
    {   // (a) a yield before the first chunk: held on the first pass, taken once one is through - and the call
        //     reports a chunk, never 0 (the host reads done 0 as a cancel, host_loop.cpp read_ended)
        Wait w;
        CHECK(w.pass(false, false, -1) == -1);
        CHECK(w.pass(false, true, -1) == -1);   // (the flag is seen before any device started a chunk)
        CHECK(w.pass(false, false, 0) == -1);   // (the first chunk goes; the yield is still asked)
        CHECK(w.pass(false, true, 0) == 1);
        CHECK(w.took(r) == 8192 && w.passes == 4);
    }
    {   // (b) a yield in the middle: the run ends at the chunk past the last one started
        Wait w;
        CHECK(w.pass(false, false, 0) == -1);
        CHECK(w.pass(false, false, 1) == -1);
        CHECK(w.pass(false, true, 1) == 2);
        CHECK(w.took(r) == 16384);
    }
    {   // (c) a yield at the last chunk: the whole call is read - there is nothing to give way for
        Wait w;
        CHECK(w.pass(false, false, 2) == -1);
        CHECK(w.pass(false, true, 3) == 4);
        CHECK(w.took(r) == r.n());
    }
    {   // (d) a Stop before the first chunk: taken at once, its cut before every chunk - the cancel's own meaning
        //     (the engine reports the feed as failed on a Stop, cancelled(); fed() is not what its caller reads)
        Wait w;
        CHECK(w.pass(true, false, -1) == 0);
        CHECK(w.stopping && !w.yielding && w.halting);
        CHECK(d::ReadYield::tokens_read(p0, w.halt_k, r.n()) == 0);
    }
    {   // several cards: the halt point is the run's one figure - the last chunk any device started - so every
        //     device stops at the same chunk (the engine's halt_k / chunk_go, not a per-device cut)
        Wait w;
        const int started = 1;   // (device 0 started chunk 0, device 1 its chunk 1: the hand-off)
        CHECK(w.pass(false, true, started) == d::ReadYield::halt_at(started, r.chunks));
        CHECK(d::ReadYield::halt_at(started, r.chunks) == 2 && d::ReadYield::tokens_read(p0, 2, r.n()) == 16384);
        for (int dev = 0; dev < 2; ++dev)   // (both devices' view of the run: one end, one figure of tokens)
            CHECK(d::ReadYield::tokens_read(p0, d::ReadYield::halt_at(started, r.chunks), r.n()) == 16384);
    }
    {   // the property the host needs, over every shape: a yield never ends a call with nothing read, and a Stop
        //     before the first chunk does (the two flags are not the same thing)
        for (int chunks : {1, 2, 3, 8, 16}) {
            const Run run{1000, 512, chunks};
            const std::vector<int64_t> q0 = run.p0();
            for (int started = -1; started < chunks; ++started) {
                const bool end = d::ReadYield::takes(false, true, started);
                const int64_t took = d::ReadYield::tokens_read(q0, d::ReadYield::halt_at(started, chunks), run.n());
                CHECK(!end || took > 0);
                CHECK(d::ReadYield::halt_at(started, chunks) <= chunks);
                if (end) CHECK(took <= run.n());
            }
            CHECK(d::ReadYield::takes(true, false, -1));
            CHECK(d::ReadYield::tokens_read(q0, d::ReadYield::halt_at(-1, chunks), run.n()) == 0);
        }
    }
    if (fails) {
        std::printf("ds4_read_yield_test: %d FAILED\n", fails);
        return 1;
    }
    std::printf("ds4_read_yield_test: ok\n");
    return 0;
}