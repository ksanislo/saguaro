// sm61_batch_notes_test - batch-line-144 step 1: the two decode window settings' load line
// (saguaro_qfn/core/sm61_batch_notes.hpp, printed by QfnEngine::load for saguaro-qfn and the model host
// alike).  A setting the user turned on says at the load that it is on, or why it is not taken - the wrong
// card, an off dependency, an AMD build; a setting left off says nothing.  Header-only, no GPU.  Built
// twice: as the CUDA build sees the rules, and with SAGUARO_USE_HIP, where every on setting is refused.
// The ACTIVE / not-taken answers are then cross-checked against the kernels' own card rules
// (batch_gdn::takes_card, batch_attn::takes_card): the note never says what a gate would refuse.
#include "saguaro_qfn/core/sm61_batch_notes.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int bad = 0;

static void check(bool ok, const char* what) {
    if (ok) return;
    ++bad;
    std::printf("FAIL %s\n", what);
}

static bool has(const std::vector<std::string>& lines, const char* part) {
    for (const std::string& l : lines)
        if (l.find(part) != std::string::npos) return true;
    return false;
}

int main() {
    strata::core::KernelSwitches sw;   // the schema's defaults: both settings off
    // off: silence - the two settings are not in the line at all
    check(strata::core::sm61_batch_load_notes(sw, 6, 1).empty(), "both off: no line");
    sw.sm61_batch_gdn = true;
    sw.sm61_batch_attn = true;
    const std::vector<std::string> both = strata::core::sm61_batch_load_notes(sw, 6, 1);
    check(both.size() == 2, "both on: one line each");
    check(!both.empty() && both[0].find("sm61_batch_gdn") == 0, "the gdn line comes first");
    check(!both.empty() && both.size() > 1 && both[1].find("sm61_batch_attn") == 0, "the attn line comes second");
#if defined(SAGUARO_USE_HIP)
    // an AMD build: every on setting says it is not taken - whatever the card and the dependencies say
    check(has(both, "not taken") && has(both, "AMD"), "HIP: both on settings say not taken (AMD build)");
    sw.gdn_p40 = false;
    sw.attn_p40 = false;
    sw.scores_p40 = false;
    check(strata::core::sm61_batch_load_notes(sw, 0, 0).size() == 2, "HIP: the dependencies do not change the count");
    for (int cc : {0, 6, 7, 8, 9, 10, 12})
        check(has(strata::core::sm61_batch_load_notes(sw, cc, 1), "AMD"), "HIP: every card hears the AMD build's reason");
#else
    // a Pascal card with every dependency on: both ACTIVE
    check(has(both, "ACTIVE") && both[0].find("sm61_batch_gdn: ACTIVE") == 0, "CUDA sm_61: gdn ACTIVE");
    check(both.size() > 1 && both[1].find("sm61_batch_attn: ACTIVE") == 0, "CUDA sm_61: attn ACTIVE");
    // a setting which does not apply is said: the wrong card, each dependency off, the query failed
    for (int cc : {0, 5, 7, 8, 9, 10, 12, 61}) {
        const std::vector<std::string> lines = strata::core::sm61_batch_load_notes(sw, cc, cc == 0 ? 0 : 5);
        check(lines.size() == 2, "the wrong card still says both");
        if (cc == 0) {
            check(has(lines, "could not be read"), "cc 0: the query's failure is said");
        } else {
            check(has(lines, "not taken") && has(lines, "not Pascal"), "the wrong card's reason is said");
        }
        check(!has(lines, "ACTIVE"), "the wrong card takes nothing");
    }
    sw.gdn_p40 = false;
    check(has(strata::core::sm61_batch_load_notes(sw, 6, 1), "gdn_p40 is off"), "gdn_p40 off is said");
    sw.gdn_p40 = true;
    sw.attn_p40 = false;
    check(has(strata::core::sm61_batch_load_notes(sw, 6, 1), "attn_p40 is off"), "attn_p40 off is said");
    sw.attn_p40 = true;
    sw.scores_p40 = false;
    check(has(strata::core::sm61_batch_load_notes(sw, 6, 1), "scores_p40 is off"), "scores_p40 off is said");
    // one setting off: only the other's line, and the off one says nothing
    sw.scores_p40 = true;
    sw.sm61_batch_attn = false;
    const std::vector<std::string> gdn_only = strata::core::sm61_batch_load_notes(sw, 6, 1);
    check(gdn_only.size() == 1 && gdn_only[0].find("sm61_batch_gdn") == 0, "attn off: only the gdn line");
    sw.sm61_batch_gdn = false;
    sw.sm61_batch_attn = true;
    const std::vector<std::string> attn_only = strata::core::sm61_batch_load_notes(sw, 6, 1);
    check(attn_only.size() == 1 && attn_only[0].find("sm61_batch_attn") == 0, "gdn off: only the attn line");
    // the note agrees with the kernels' own gates: every card and dependency answer the note gives is the
    // gate's answer (takes_card - the rule the note's ACTIVE rests on)
    for (int cc : {0, 5, 6, 7, 8, 9, 10, 12})
        for (int gdn = 0; gdn < 2; ++gdn)
            for (int attn = 0; attn < 2; ++attn)
                for (int scores = 0; scores < 2; ++scores) {
                    strata::core::KernelSwitches s;
                    s.sm61_batch_gdn = gdn != 0;
                    s.sm61_batch_attn = attn != 0;
                    s.gdn_p40 = gdn != 0;
                    s.attn_p40 = attn != 0;
                    s.scores_p40 = scores != 0;
                    const bool g_taken = strata::kernels::batch_gdn::takes_card(s.sm61_batch_gdn, s.gdn_p40, cc);
                    const bool a_taken = strata::kernels::batch_attn::takes_card(s.sm61_batch_attn, s.attn_p40,
                                                                                 s.scores_p40, cc);
                    const std::vector<std::string> lines = strata::core::sm61_batch_load_notes(s, cc, cc);
                    const auto line_of = [&](const char* name) {
                        for (const std::string& l : lines)
                            if (l.find(name) == 0) return l;
                        return std::string();
                    };
                    const std::string g_line = line_of("sm61_batch_gdn");
                    const std::string a_line = line_of("sm61_batch_attn");
                    const bool g_active = g_line.find(": ACTIVE") != std::string::npos;
                    const bool a_active = a_line.find(": ACTIVE") != std::string::npos;
                    if (gdn && g_active != g_taken) {
                        check(false, "the gdn note disagrees with takes_card");
                        break;
                    }
                    if (attn && a_active != a_taken) {
                        check(false, "the attn note disagrees with takes_card");
                        break;
                    }
                }
#endif
    std::printf("sm61_batch_notes_test: %s (%d wrong answers)\n", bad ? "FAIL" : "OK", bad);
    return bad;
}