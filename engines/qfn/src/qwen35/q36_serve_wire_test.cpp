// src/qwen35/q36_serve_wire_test.cpp - the q36 serve loop's control lines (the roadmap P3 pause): what the stdin
// reader classifies through src/qwen35/q36_serve_wire.hpp - STOP / STOP <rid> / PAUSE / PAUSE keep / PAUSE <rid> /
// PAUSE <rid> keep / QUIT as serve/server.py sends them (the line driver of the standalone saguaro-q36 binary:
// stop() solo, pause() solo and its first-slice `keep` form, close()'s STOP + QUIT), and every ordinary line
// (GEN, BSTOP, BYIELD, junk) staying ordinary - a control-shaped line must never reach the request queue, and a
// wrong one must never be answered with an ERR the driver would read mid-request.  No GPU, no model.
#include "q36_serve_wire.hpp"

#include <cstdio>

using strata::qwen35::wire::classify_control_line;
using strata::qwen35::wire::Control;
using strata::qwen35::wire::ControlHit;

static int g_fail = 0;
#define EXPECT(cond, msg, ...)                                                                     \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);    \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

static void test_stop_lines() {
    const ControlHit s0 = classify_control_line("STOP");
    EXPECT(s0.kind == Control::Stop && !s0.keep && s0.all, "a bare STOP cuts the request on the control lines");
    const ControlHit s1 = classify_control_line("STOP 7");
    EXPECT(s1.kind == Control::Stop && s1.all == false && s1.rid == 7, "STOP <rid> keeps the family's tagged shape");
    const ControlHit s2 = classify_control_line("STOP x");
    EXPECT(s2.kind == Control::Stop && s2.all == false && s2.rid == 0, "STOP <text> keeps the atoll rule");
    const ControlHit s3 = classify_control_line("STOP keep");
    EXPECT(s3.kind == Control::Stop && !s3.keep && s3.rid == 0, "a STOP never takes the keep flag");
}

static void test_pause_lines() {
    const ControlHit p0 = classify_control_line("PAUSE");
    EXPECT(p0.kind == Control::Pause && !p0.keep && p0.all, "PAUSE: the cut at the next boundary, state kept");
    const ControlHit p1 = classify_control_line("PAUSE keep");
    EXPECT(p1.kind == Control::Pause && p1.keep && p1.all, "PAUSE keep: the first slice's set-the-prompt-aside form");
    const ControlHit p2 = classify_control_line("PAUSE 12");
    EXPECT(p2.kind == Control::Pause && !p2.keep && p2.all == false && p2.rid == 12, "PAUSE <rid>: the tagged form");
    const ControlHit p3 = classify_control_line("PAUSE 12 keep");
    EXPECT(p3.kind == Control::Pause && p3.keep && p3.all == false && p3.rid == 12, "PAUSE <rid> keep: both, tagged");
}

static void test_quit_line() {
    const ControlHit q = classify_control_line("QUIT");
    EXPECT(q.kind == Control::Quit && q.all, "QUIT ends the engine after the request in flight");
}

static void test_ordinary_lines_stay_ordinary() {
    const char* const plain[] = {"", "GEN 16 1,2,3", "GENI 8 p.bin 1,2", "BGEN 2 16 1,2", "BSTOP 2", "BYIELD 1",
                                 "PAUSEME", "PAUSE x", "PAUSE keep keep", "PAUSE keep x", "pause", "stop", "quit",
                                 "QUIT now", "STOPX", "VRAM 512", "ELASTIC 65536"};
    for (const char* l : plain) {
        const ControlHit h = classify_control_line(l);
        EXPECT(h.kind == Control::None && !h.keep, "ordinary line is no control: '%s'", l);
    }
    // (trailing junk behind the words is not ours: a wrong line goes to the queue, the loop answers ERR as before)
    EXPECT(classify_control_line("PAUSE ").kind == Control::None, "PAUSE with an empty tail is no control");
    EXPECT(classify_control_line("PAUSE 12  keep").kind == Control::None, "a doubled space is not the server's wire");
    EXPECT(classify_control_line("PAUSE 12x").kind == Control::None, "PAUSE <junk> is not the server's wire");
}

int main() {
    test_stop_lines();
    test_pause_lines();
    test_quit_line();
    test_ordinary_lines_stay_ordinary();
    if (g_fail) {
        std::printf("q36_serve_wire_test: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("q36_serve_wire_test: all checks passed\n");
    return 0;
}
