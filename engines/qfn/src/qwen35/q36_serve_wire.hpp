// src/qwen35/q36_serve_wire.hpp - the q36 serve loop's control lines (STOP / STOP <rid> / PAUSE / PAUSE keep /
// PAUSE <rid> / PAUSE <rid> keep / QUIT), as one pure classification so the stdin reader in q36_engine.cu and the
// CPU unit test (q36_serve_wire_test.cpp) read the same rule.  Pure C++ (zero CUDA dependency), like
// src/ds4/ds4_serve_wire.hpp and src/ling/ling_serve_wire.hpp.  This engine says no multi= on its READY, so the
// line driver (serve/server.py, the driver of the standalone saguaro-q36 binary) tags nothing: the bare forms are
// what it sends - stop() writes `STOP`, pause() `PAUSE`, and `PAUSE keep` for a request's first slice, and close()
// writes `STOP` + `QUIT`.  The <rid> shapes are classified too (one rule for the family, and a tagged line is a
// cut of the one request rather than a line to answer with an ERR that would land in another request's stream).
//
// A PAUSE arms the cut through the same stop flag a STOP arms - the read's chunk checks and the decode's token
// checks already watch that flag - and a STOP already keeps this engine's state (a stopped read keeps what it
// read in its session, a stopped answer stands at the token it wrote; the held tokens say so, so the next prompt
// of the conversation continues from there - the same keep the RESUME line reports), so the pause's own flag only
// says that the PAUSE - not a plain cut - ended the request (its note goes to stderr).  `keep` (GLM's
// first-slice form, the set-the-prompt-aside ask) is what the kept conversation already is here: nothing else
// changes.  A PAUSE with no request on the control lines is swallowed: an ERR line would reach the driver
// mid-request, so the stdin reader must never queue one of these lines and never answer one on stdout.
#pragma once

#include <cstdlib>
#include <string>

namespace strata::qwen35::wire {

enum class Control { None, Stop, Pause, Quit };

struct ControlHit {
    Control kind = Control::None;
    bool keep = false;   // only meaningful for Pause (`PAUSE keep`, `PAUSE <rid> keep`)
    bool all = true;     // bare line (or QUIT's line): every request; false: the one `rid`
    long long rid = 0;   // (valid when !all)
};

inline ControlHit classify_control_line(const std::string& l) {
    if (l == "STOP") return {Control::Stop, false, true, 0};
    // (a `STOP <rest>` stops what atoll reads out of it, digits or not - the family's rule)
    if (l.rfind("STOP ", 0) == 0) return {Control::Stop, false, false, std::atoll(l.c_str() + 5)};
    if (l == "PAUSE") return {Control::Pause, false, true, 0};
    if (l == "PAUSE keep") return {Control::Pause, true, true, 0};
    if (l.rfind("PAUSE ", 0) == 0) {
        const std::string rest = l.substr(6);
        const size_t sp = rest.find(' ');
        const std::string tok = sp == std::string::npos ? rest : rest.substr(0, sp);
        if (tok.empty() || tok.find_first_not_of("0123456789") != std::string::npos) return {};
        if (sp != std::string::npos && rest.substr(sp + 1) != "keep") return {};   // (PAUSE <rid> what: not ours)
        return {Control::Pause, sp != std::string::npos, false, std::atoll(tok.c_str())};
    }
    if (l == "QUIT") return {Control::Quit, false, true, 0};
    return {};   // (an ordinary line: GEN, GENI, BSTOP, BYIELD and the rest go to the request queue as they did)
}

}  // namespace strata::qwen35::wire
