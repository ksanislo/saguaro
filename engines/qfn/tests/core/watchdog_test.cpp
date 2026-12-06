// The serve watchdog's decision (include/strata/core/progress.hpp's WatchdogState - issues #29, #31, #1407):
// what the --serve thread runs once a second over the request's heartbeat, the file tier's activity and a
// blocking step's allowance.  Header-only, CPU, no device, no threads: the clock is fed in.
#include "strata/core/progress.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

using strata::core::WatchdogSample;
using strata::core::WatchdogState;
using strata::core::WatchdogVerdict;

WatchdogSample samp(int64_t now_ms, uint64_t beats, bool busy = true, uint64_t activity = 0, uint64_t ticks = 0,
                    int64_t allow_until_ms = 0) {
    return WatchdogSample{now_ms, beats, busy, activity, ticks, allow_until_ms};
}

constexpr int64_t kSec = 1000;
constexpr int64_t kLimit = 60 * kSec;      // the default SAGUARO_WATCHDOG_S
constexpr int64_t kIoLimit = 600 * kSec;   // its default: 10 x the limit
}  // namespace

int main() {
    // a request that is not in flight never fires, however long it is quiet
    {
        WatchdogState st;
        st.tick(samp(0, 0, false), kLimit, kIoLimit);
        for (int64_t t = kSec; t <= 1000 * kSec; t += kSec)
            check(st.tick(samp(t, 0, false), kLimit, kIoLimit) == WatchdogVerdict::Keep, "idle never fires");
    }
    // a moving heartbeat never fires, however slow the steps
    {
        WatchdogState st;
        st.tick(samp(0, 1), kLimit, kIoLimit);
        uint64_t beats = 1;
        for (int64_t t = kSec; t <= 1000 * kSec; t += kSec)
            check(st.tick(samp(t, ++beats), kLimit, kIoLimit) == WatchdogVerdict::Keep, "beats keep it alive");
    }
    // quiet past the limit with a file tier that is not reading: the engine ends
    {
        WatchdogState st;
        st.tick(samp(0, 5), kLimit, kIoLimit);
        check(st.tick(samp(kLimit - kSec, 5), kLimit, kIoLimit) == WatchdogVerdict::Keep, "one second under the limit");
        check(st.tick(samp(kLimit, 5), kLimit, kIoLimit) == WatchdogVerdict::Fire, "at the limit, quiet: Fire");
    }
    // #1407: the file tier still being read is "slow, not stuck" - NoteSlow once, then Keep to the allowance's end
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 100), kLimit, kIoLimit);
        uint64_t act = 100;
        for (int64_t t = kSec; t < kLimit; t += kSec) {
            act += 20;   // faults + MiB read in the second: busy
            check(st.tick(samp(t, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep,
                  "under the limit the tier's reading changes nothing");
        }
        act += 20;
        check(st.tick(samp(kLimit, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::NoteSlow,
              "the first second past the limit with the tier reading: NoteSlow");
        for (int64_t t = kLimit + kSec; t < kIoLimit; t += kSec) {
            act += 20;
            check(st.tick(samp(t, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep,
                  "the allowance holds, said once");
        }
        act += 20;
        check(st.tick(samp(kIoLimit, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Fire,
              "the allowance's end fires even with the tier reading");
    }
    // a beat inside the allowance starts a new window (and the note may come again)
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0), kLimit, kIoLimit);
        uint64_t act = 0;
        for (int64_t t = kSec; t < kLimit; t += kSec) {
            act += 20;
            check(st.tick(samp(t, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep, "under the limit");
        }
        act += 20;
        check(st.tick(samp(kLimit, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::NoteSlow,
              "the first note of the window");
        act += 20;
        check(st.tick(samp(kLimit + kSec, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep,
              "the note is said once");
        act += 20;
        check(st.tick(samp(100 * kSec, 6, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep,
              "a beat inside the allowance resets the window");
        for (int64_t t = 101 * kSec; t < 160 * kSec; t += kSec) {
            act += 20;
            check(st.tick(samp(t, 6, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep, "the new window holds");
        }
        act += 20;
        check(st.tick(samp(160 * kSec, 6, true, act), kLimit, kIoLimit) == WatchdogVerdict::NoteSlow,
              "and the new window's own note comes");
    }
    // the tier quiet for over 10 s inside the allowance: the allowance no longer holds
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0), kLimit, kIoLimit);
        uint64_t act = 0;
        for (int64_t t = kSec; t <= 20 * kSec; t += kSec) {
            act += 20;
            check(st.tick(samp(t, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep, "reading: alive");
        }
        for (int64_t t = 21 * kSec; t < kLimit; t += kSec)
            check(st.tick(samp(t, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Keep,
                  "under the limit: nothing to decide yet");
        check(st.tick(samp(kLimit, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Fire,
              "the tier idle 10 s: the allowance is over");
    }
    // a blocking step's explicit allowance (progress_allow) holds the Fire past it
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0, 0, 200 * kSec), kLimit, 0);
        for (int64_t t = kSec; t < 200 * kSec; t += kSec)
            check(st.tick(samp(t, 5, true, 0, 0, 200 * kSec), kLimit, 0) == WatchdogVerdict::Keep,
                  "within the allowance: Keep");
        check(st.tick(samp(200 * kSec, 5, true, 0, 0, 200 * kSec), kLimit, 0) == WatchdogVerdict::Fire,
              "the allowance's end: Fire");
    }
    // io_limit no larger than the limit (0 = no allowance): the tier's reading buys nothing
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0), kLimit, 0);
        uint64_t act = 0;
        for (int64_t t = kSec; t < kLimit; t += kSec) {
            act += 20;
            st.tick(samp(t, 5, true, act), kLimit, 0);
        }
        act += 20;
        check(st.tick(samp(kLimit, 5, true, act), kLimit, 0) == WatchdogVerdict::Fire,
              "no allowance: the limit alone fires");
    }
    // the tier's "busy" threshold is 16 a second: 15 is not reading
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0), kLimit, kIoLimit);
        uint64_t act = 0;
        for (int64_t t = kSec; t < kLimit; t += kSec) {
            act += 15;
            st.tick(samp(t, 5, true, act), kLimit, kIoLimit);
        }
        act += 15;
        check(st.tick(samp(kLimit, 5, true, act), kLimit, kIoLimit) == WatchdogVerdict::Fire,
              "15 a second is not the tier being read");
    }
    // the quiet clock runs from the last beat (or the last idle second), not from the request's start
    {
        WatchdogState st;
        st.tick(samp(0, 5), kLimit, kIoLimit);
        for (int64_t t = kSec; t <= 30 * kSec; t += kSec)
            check(st.tick(samp(t, 6, true), kLimit, kIoLimit) == WatchdogVerdict::Keep, "the beats hold it");
        check(st.tick(samp(31 * kSec, 6, false), kLimit, kIoLimit) == WatchdogVerdict::Keep, "an idle second resets");
        check(st.tick(samp(32 * kSec, 6, true), kLimit, kIoLimit) == WatchdogVerdict::Keep, "busy again");
        check(st.tick(samp(90 * kSec, 6, true), kLimit, kIoLimit) == WatchdogVerdict::Keep,
              "59 s since the idle second: still under");
        check(st.tick(samp(91 * kSec, 6, true), kLimit, kIoLimit) == WatchdogVerdict::Fire,
              "60 s since the idle second: Fire");
    }
    // stall_report's figure: the layers served since the last finished step
    {
        WatchdogState st;
        st.tick(samp(0, 5, true, 0, 100), kLimit, kIoLimit);
        check(st.ticks_since(samp(kLimit, 5, true, 0, 137)) == 37, "the layers since the last reset");
        st.tick(samp(kLimit + kSec, 6, true, 0, 140), kLimit, kIoLimit);   // a beat: ticks_at moves to 140
        check(st.ticks_since(samp(kLimit + 2 * kSec, 6, true, 0, 145)) == 5, "and from the new reset");
    }

    if (failures != 0) return EXIT_FAILURE;
    std::printf("watchdog_test: ok\n");
    return EXIT_SUCCESS;
}