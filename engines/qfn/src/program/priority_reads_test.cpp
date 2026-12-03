// src/program/priority_reads_test.cpp - SAGUARO_PRIORITY_READS' read scheduling decisions (header-only, CPU): while a
// high request decodes or reads, a lower read runs in the gaps (a smaller chunk, a decode share that protects the
// high rows) and is paused keeping what it read when a high arrives; with no high, or for a high read itself, as
// today.  Pure - no device, no clock, no environment.
#include "strata/program/priority_reads.hpp"

#include <cstdio>

namespace pr = strata::program::priority_reads;

namespace {
int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
const pr::Cfg kDefault = {};
}  // namespace

int main() {
    using pr::Cfg;
    using pr::In;
    using pr::kHigh;
    using pr::kLow;
    using pr::kNormal;

    // no high around: every read keeps its full chunk, the plain decode share, no pause, not in a gap
    {
        const pr::Out o = pr::decide({kNormal, false, false, 2048}, kDefault);
        expect(!o.gap && !o.pause && o.chunk == 2048 && o.decode_share_scale == 1.0, "no high: a normal read as today");
        const pr::Out l = pr::decide({kLow, false, false, 2048}, kDefault);
        expect(!l.gap && l.chunk == 2048, "no high: a low read as today");
    }

    // a high is active: a lower read runs in the gaps - a smaller chunk, the high-protected decode share
    {
        const pr::Out o = pr::decide({kNormal, true, false, 2048}, kDefault);
        expect(o.gap && !o.pause, "high active: a normal read runs in a gap");
        expect(o.chunk == 1024, "a gap chunk is half the full chunk (default)");
        expect(o.decode_share_scale == 1.0, "the decode share is kept for the high rows by default");
        const pr::Out l = pr::decide({kLow, true, false, 2048}, kDefault);
        expect(l.gap && l.chunk == 1024, "a low read runs in a gap too (normal vs low keeps today's rule)");
    }

    // a high read is never gap-lowered, never paused: it IS the high
    {
        const pr::Out o = pr::decide({kHigh, true, false, 2048}, kDefault);
        expect(!o.gap && !o.pause && o.chunk == 2048 && o.decode_share_scale == 1.0, "a high read is never lowered");
        const pr::Out arrived = pr::decide({kHigh, true, true, 2048}, kDefault);
        expect(!arrived.pause, "a high read is never paused for a high arriving");
    }

    // a high arrives: a lower read in flight pauses keeping what it read (the slot-keepread cut)
    {
        const pr::Out o = pr::decide({kNormal, true, true, 2048}, kDefault);
        expect(o.pause, "a high arrival pauses a normal read");
        const pr::Out l = pr::decide({kLow, false, true, 2048}, kDefault);
        expect(l.pause, "a high arrival pauses a low read even with the high not yet decoding");
        // pause and gap are not exclusive: paused now, and would run in gaps if it goes on
        expect(o.gap, "while the high is active the read is also flagged in a gap");
    }

    // the knobs: the gap chunk scale (0 / >1 clamped), the decode-share multiplier (clamped to [0, 4])
    {
        Cfg c;
        c.gap_chunk_scale = 0.25;
        c.high_decode_share = 2.0;
        const pr::Out o = pr::decide({kNormal, true, false, 1000}, c);
        expect(o.chunk == 250, "gap chunk scale 0.25 of 1000");
        expect(o.decode_share_scale == 2.0, "decode share multiplier 2 gives the high rows a longer window");
        c.gap_chunk_scale = 0.0;   // off: no shrink (1.0)
        expect(pr::decide({kNormal, true, false, 1000}, c).chunk == 1000, "gap chunk scale <= 0: no shrink");
        c.gap_chunk_scale = 3.0;   // > 1 clamps to 1
        expect(pr::decide({kNormal, true, false, 1000}, c).chunk == 1000, "gap chunk scale > 1 clamps to full");
        c.high_decode_share = 99.0;
        expect(pr::decide({kNormal, true, false, 1000}, c).decode_share_scale == 4.0, "decode share clamps at 4");
        c.high_decode_share = -1.0;
        expect(pr::decide({kNormal, true, false, 1000}, c).decode_share_scale == 0.0, "decode share clamps at 0");
    }

    // a full chunk of one still advances by one (no zero-chunk read)
    {
        const pr::Out o = pr::decide({kNormal, true, false, 1}, kDefault);
        expect(o.chunk == 1, "a one-token chunk stays one token in a gap");
    }

    if (fails == 0) std::printf("priority_reads_test: ok\n");
    return fails == 0 ? 0 : 1;
}
