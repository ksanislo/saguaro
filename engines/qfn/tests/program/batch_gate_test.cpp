// Why --batch is off (include/strata/program/batch_gate.hpp).  MP2 (audit B8) refused it on the Mac outright;
// MP4 (P1+P2) lifted that: the Metal window runs one state set per conversation and interleaves a T=1 window per
// slot, so on Metal the shared reasons stay and nothing else switches it off (the slot count is clamped to
// mac_slot_cap by the caller - the Mac build's own cap).  Off Metal every reason stays exactly as generate.cpp
// said it before.  Header-only rule, no GPU.
#include "strata/program/batch_gate.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

using namespace strata::program::batch_gate;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
}  // namespace

int main() {
    // MP4 (P1+P2): the Mac build answers several conversations at once.  With --serve and 2 or more slots it stays
    // on (off Metal a layer split on one GPU would still refuse; the Mac has none); the shared reasons still hold
    // there: no --serve, and --batch < 2.  The count above the Mac cap is clamped by the caller, not switched off.
    check(off_reason(true, true, 2, false) == nullptr, "Metal: --serve --batch 2 stays on (MP4)");
    check(off_reason(true, true, 4, false) == nullptr, "Metal: --serve --batch 4 stays on (MP4)");
    check(off_reason(true, true, 8, false) == nullptr,
          "Metal: --serve --batch 8 is not switched off here (the caller clamps it to mac_slot_cap)");
    check(std::strcmp(off_reason(true, false, 4, false), "it needs --serve") == 0,
          "Metal without --serve: it needs --serve");
    check(std::strcmp(off_reason(true, true, 1, false), "it needs 2 or more slots") == 0,
          "Metal --batch 1: it needs 2 or more slots");
    check(mac_slot_cap == 4, "the Mac build's own slot cap is 4");

    // no --batch asked: nothing to switch off, nothing to say (on either build)
    check(off_reason(false, false, 0, false) == nullptr, "off Metal without --batch: no reason said");
    check(off_reason(true, false, 0, false) == nullptr, "on Metal without --batch: no reason said");
    check(off_reason(true, true, 0, true) == nullptr, "on Metal, --serve, no --batch: still nothing said");

    // off Metal, today's gate stands, order and words included: --serve first, then the slot count, then the split
    check(std::strcmp(off_reason(false, false, 4, false), "it needs --serve") == 0, "no --serve: it needs --serve");
    check(std::strcmp(off_reason(false, false, 1, true), "it needs --serve") == 0,
          "no --serve outranks the shorter --batch and the split (today's order)");
    check(std::strcmp(off_reason(false, true, 1, false), "it needs 2 or more slots") == 0,
          "--batch 1: it needs 2 or more slots");
    check(std::strcmp(off_reason(false, true, 1, true), "it needs 2 or more slots") == 0,
          "a short --batch outranks the split (today's order)");
    check(std::strcmp(off_reason(false, true, 4, true), "it needs each stage of a layer split on its own GPU") == 0,
          "one GPU carrying several stages: each stage needs its own GPU");

    // and with --serve, real slots and a stage per GPU, --batch stays on off Metal, at any count
    check(off_reason(false, true, 2, false) == nullptr, "--serve --batch 2 stays on off Metal");
    check(off_reason(false, true, 8, false) == nullptr, "--serve --batch 8 stays on off Metal");

    std::printf("batch_gate_test: %d checks OK\n", checks);
    return 0;
}
