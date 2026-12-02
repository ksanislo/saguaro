// src/ling/ling_serve_wire.hpp - the serve loop's control lines (STOP / PAUSE / PAUSE keep / WRAP), as one pure
// classification so the stdin reader in ling_main.cu and the CPU unit test (tests/ling_unit_test.cpp) read the same
// rule.  Pure C++20 (zero CUDA dependency), like ling_restore.hpp.
//
// The words are what serve/server.py sends: stop() writes `STOP`; pause() writes `PAUSE` or `PAUSE keep` (its first
// slice) - GLM's wire (src/program/generate.cpp:1320) is the model, and Ling is solo (READY says no multi=), so the
// `PAUSE <rid>` form the multi engines route per request never arrives and stays an ordinary (rejected) line.
// A PAUSE arms the cut through the STOP flag the prefill stop-flag and the decode tick already watch; `keep` marks
// the request whose prompt's state shall stand set aside for its chat's next turn (for Ling that is what the
// snapshot at every full read's end already is, so the flag changes nothing else here).
#pragma once

#include <string>

namespace ling::wire {

enum class Control { None, Stop, Pause, Wrap };

struct ControlHit {
    Control kind = Control::None;
    bool keep = false;   // only meaningful for Pause (`PAUSE keep`)
};

inline ControlHit classify_control_line(const std::string& l) {
    if (l == "STOP" || l.rfind("STOP ", 0) == 0) return {Control::Stop, false};
    if (l == "PAUSE" || l == "PAUSE keep") return {Control::Pause, l == "PAUSE keep"};
    if (l == "WRAP") return {Control::Wrap, false};
    return {Control::None, false};
}

}  // namespace ling::wire
