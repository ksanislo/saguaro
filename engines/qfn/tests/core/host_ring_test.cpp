// P125z2 unit test (no GPU): the host-range event ring - it wraps a fixed static array (no allocation per
// event), keeps the last N readable in time order, publishes every range with its base/size/dptr/pool/
// epoch/thread/monotonic time, prints the last N ordered (the FATAL path's and SIGUSR1's format), and a
// slot being overwritten mid-read reports the gap instead of a torn event.
#include "strata/core/host_ring.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::core::host_ring;

static int g_failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

int main() {
    // 1. Record one of every op and read it back: the fields survive, the time is monotonic.
    const uint64_t n0 = count();
    Event e;
    record(kReserve, 0, 3, 11, 0x1000, 0x8000, 0x1000, "kv host copy VA (elastic)");
    record(kPin, 0, 3, 11, 0x1000, 0x2000, 0x9000, "kv host prefix");
    record(kUnpin, 0, 3, 11, 0x1000, 0x2000, 0x9000, "kv host prefix");
    record(kBoundFail, -1, 7, 2, 0, 0x1234, 0, "host write past backed: suppressed");
    check(count() == n0 + 4, "four events recorded");
    check(host_ring_event(n0, &e) && e.op == kReserve && e.base == 0x1000 && e.size == 0x8000 &&
              e.pool == 3 && e.epoch == 11,
          "reserve event reads back");
    check(host_ring_event(n0 + 1, &e) && e.op == kPin && e.dptr == 0x9000,
          "pin event carries the device pointer the kernels use");
    check(host_ring_event(n0 + 2, &e) && e.op == kUnpin, "unpin event");
    check(host_ring_event(n0 + 3, &e) && e.op == kBoundFail && e.pool == 7, "bound-fail event");
    Event p;
    bool mono = host_ring_event(n0, &p);
    uint64_t prev_ns = p.t_ns;
    for (uint64_t i = n0 + 1; i < n0 + 4; ++i) {
        Event x;
        mono = mono && host_ring_event(i, &x) && x.t_ns >= prev_ns;
        prev_ns = x.t_ns;
    }
    check(mono, "the timestamps are monotonic");
    check(prev_ns != 0, "the time is a real monotonic stamp");

    // 2. Wrap: more than kCapacity events - the newest kCapacity read back in order, the overwritten
    //    middle ones report as gone, and the slot array is the same static storage throughout.
    const Event* slots_a = slots();
    const uint64_t before = count();
    for (int i = 0; i < kCapacity * 2 + 17; ++i)
        record(kPin, 0, 1, 0, 0x2000 + (uint64_t)i * 0x1000, 0x1000, 0, "kv host piece");
    check(count() == before + kCapacity * 2 + 17, "the head keeps counting past the capacity");
    check(slots() == slots_a, "no allocation per event: the same static array");
    int ordered = 0, over = 0;
    uint64_t prev_base = 0;
    for (uint64_t i = count() - kCapacity; i < count(); ++i) {
        Event x;
        if (!host_ring_event(i, &x)) {
            ++over;
            continue;
        }
        if (x.base >= prev_base) ++ordered;   // records were made with rising bases: order survives
        prev_base = x.base;
    }
    check(over == 0 && ordered == (int)kCapacity, "the last kCapacity events survive the wrap in order");
    Event gone;
    check(!host_ring_event(count() - kCapacity - 1, &gone), "an overwritten older event reads as gone");

    // 3. The dump: the last N lines, ascending event numbers, the format naming op/pool/epoch/range.
    char buf[4096];
    Event last;
    host_ring_event(count() - 1, &last);
    int len = host_ring_format(buf, sizeof buf, count() - 1, last);
    check(len > 0 && std::strstr(buf, "saguaro ring:") != nullptr &&
              std::strstr(buf, "pin") != nullptr && std::strstr(buf, "kv host piece") != nullptr,
          "the formatted line names the op, the range and the owner");
    dump(stderr, 3);   // must not crash and stays within the last N; the FATAL path calls the same

    // 4. A stable snapshot: reading an event twice (no writer) gives identical fields.
    Event x1, x2;
    check(host_ring_event(count() - 5, &x1) && host_ring_event(count() - 5, &x2) &&
              x1.base == x2.base && x1.size == x2.size && x1.dptr == x2.dptr && x1.epoch == x2.epoch &&
              x1.dev == x2.dev && x1.pool == x2.pool && x1.op == x2.op && x1.tid == x2.tid &&
              x1.t_ns == x2.t_ns && std::strcmp(x1.what, x2.what) == 0,
          "a quiet slot reads back identically twice");

    if (g_failures == 0) {
        std::printf("host_ring_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "host_ring_test: %d failures\n", g_failures);
    return 1;
}
