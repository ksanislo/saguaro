// Why --batch is off (include/strata/program/batch_gate.hpp, MP2 / audit B8): the Mac build refuses it outright -
// the batch slots have no Metal arm, and an engine that carved them anyway would claim batch_slots= to the server
// and die in the first batch kernel stub - while every other reason stays exactly as generate.cpp said it before.
// Header-only rule, no GPU.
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
constexpr const char* kMac =
    "several conversations at once are not in the Mac build yet: answering one at a time";
}  // namespace

int main() {
    // the Mac build: --batch is off whatever else the command line says - with --serve and enough slots it used to
    // carve its slots through the metal_compat shim, claim batch_slots= and crash-loop under the server (B8);
    // the server only says "one at a time" when the engine claims nothing, so the claim is refused here
    for (const bool serve : {true, false})
        for (const int batch : {1, 2, 4, 8})
            for (const bool split_same : {true, false}) {
                const char* why = off_reason(true, serve, batch, split_same);
                check(why != nullptr && std::strcmp(why, kMac) == 0,
                      "Metal: --batch is off, said in the one honest reason");
            }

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
