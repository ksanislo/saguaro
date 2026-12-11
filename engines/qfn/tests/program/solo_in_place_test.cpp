// SAGUARO_SOLO_IN_PLACE: the rules a slot's window shape runs on (include/strata/program/solo_in_place.hpp):
// how wide the draft chain follows the active conversations (chain_width, PLAN-solo-mode-flag-2's one rule), how
// many proposals it puts in the window (chain_drafts) and which prefix the window commits (keep_prefix, the
// --batch-mtp two-row rule generalised).  Header-only rules, no GPU.
#include "strata/program/solo_in_place.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::program::solo_in_place;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
}  // namespace

int main() {
    // chain_width (PLAN-solo-mode-flag-2): the draft width follows the active conversations - one rule for the
    // serial and the pipelined windows: the solo width while one conversation decodes, the band's width
    // (`piped_drafts`: SAGUARO_PIPED_MTP_DRAFTS on the pipelined groups, one on the serial windows) while
    // 2..SAGUARO_PIPED_MTP_MAX decode, none above it; 0 or less for the knob: never
    check(chain_width(1, 6, 2, 2) == 6, "one active: the solo width");
    check(chain_width(2, 6, 2, 2) == 2, "SAGUARO_PIPED_MTP_MAX active: the band's drafts");
    check(chain_width(3, 6, 2, 2) == 0, "past SAGUARO_PIPED_MTP_MAX: none");
    check(chain_width(1, 6, 2, 4) == 6, "one active: the solo width (max 4)");
    check(chain_width(2, 6, 2, 4) == 2, "two of four: the band's drafts");
    check(chain_width(3, 6, 2, 4) == 2, "three of four: the band's drafts");
    check(chain_width(4, 6, 2, 4) == 2, "four of four: the band's drafts");
    check(chain_width(5, 6, 2, 4) == 0, "past the knob: none");
    check(chain_width(2, 6, 1, 1) == 0, "the knob at 1: none past one active");
    check(chain_width(1, 6, 1, 1) == 6, "the knob at 1: the solo width at one active");
    check(chain_width(1, 6, 2, 0) == 0, "the knob at 0: never");
    check(chain_width(2, 6, 2, 0) == 0, "the knob at 0: never (two active)");
    check(chain_width(1, 6, 2, -1) == 0, "the knob below 0: never");
    check(chain_width(0, 6, 2, 2) == 0, "nothing active: none");
    check(chain_width(-1, 6, 2, 2) == 0, "nonsense: none");
    check(chain_width(1, 0, 2, 2) == 0, "no solo width: none");
    check(chain_width(1, -1, 2, 2) == 0, "no solo width: none (negative)");
    check(chain_width(2, 6, 0, 4) == 0, "no band drafts: none");
    check(chain_width(2, 6, -1, 4) == 0, "no band drafts: none (negative)");
    check(chain_width(1, 6, 0, 4) == 6, "no band drafts: the solo width at one active");
    {   // the rule: the solo chain at one, the band's drafts to the knob, none past it (the card runs of 12-10:
        // scaling the width down as conversations arrive lost - 4 chats fewer drafts, 8 none)
        for (int n = 1; n <= 6; ++n) {
            const int w = chain_width(n, 6, 2, 4);
            check(w == (n == 1 ? 6 : (n <= 4 ? 2 : 0)), "the width: the solo chain, the band, then none");
        }
        check(chain_width(4, 6, 3, 4) == 3 && chain_width(5, 6, 3, 4) == 0, "the band is the knob's width, not the solo width's");
    }
    {   // the width feeds chain_drafts as the drafter's chain cap (the serial windows' call site)
        check(chain_drafts(6, chain_width(1, 6, 1, 2), 100, 100, 1000, 7) == 6, "a lone slot's chain is the solo width");
        check(chain_drafts(6, chain_width(2, 6, 1, 2), 100, 100, 1000, 7) == 1, "two slots, serial: rc1's two rows");
        check(chain_drafts(6, chain_width(2, 6, 2, 4), 100, 100, 1000, 7) == 2, "two of four, pipelined: the band's drafts");
        check(chain_drafts(6, chain_width(5, 6, 2, 4), 100, 100, 1000, 7) == 0, "above the knob: a one-row window");
    }

    // chain_drafts: the drafter's last round's kept proposals, capped by the drafter's chain, the request's remaining
    // tokens, the context left after the window, and the window's free rows
    check(chain_drafts(3, 2, 10, 100, 1000, 7) == 2, "the drafter's chain cap");
    check(chain_drafts(5, 7, 3, 100, 1000, 7) == 2, "at most left - 1 (keeping k rows emits k tokens)");
    check(chain_drafts(5, 7, 1, 100, 1000, 7) == 0, "no token left: a one-row window");
    check(chain_drafts(5, 7, 0, 100, 1000, 7) == 0, "nothing left at all");
    check(chain_drafts(5, 7, 10, 997, 1000, 7) == 1, "the window's last row needs p + k + 2 <= max_context");
    check(chain_drafts(5, 7, 10, 996, 1000, 7) == 2, "two drafts fit in the context left");
    check(chain_drafts(5, 7, 10, 998, 1000, 7) == 0, "no room in the context left");
    check(chain_drafts(5, 7, 10, 1000, 1000, 7) == 0, "at the context's end");
    check(chain_drafts(5, 7, 10, 100, 1000, 0) == 0, "no free rows");
    check(chain_drafts(5, 7, 10, 100, 1000, 1) == 1, "one free row");
    check(chain_drafts(0, 7, 10, 100, 1000, 7) == 0, "nothing drafted: a one-row window");
    check(chain_drafts(7, 7, 10, 100, 1000, 7) == 7, "a full chain fits");

    // keep_prefix: the accepted prefix of a chain window.  The --batch-mtp two-row rule (keep 2 when out[0] ==
    // fed[1] and the pick is not an end-of-turn token and the window may still emit and write, keep 1 otherwise),
    // generalised: row j's draft commits while out[j] == fed[j + 1] under the same bounds
    {
        const int32_t out[] = {5, 7};
        const int32_t fed[] = {3, 5};
        const bool eos[] = {false};
        check(keep_prefix(out, fed, eos, 2, 0, 10, 100, 1000, false) == 2, "two rows, the draft accepted");
        check(keep_prefix(out, fed, eos, 2, 9, 10, 100, 1000, false) == 1, "the second token would pass max_new");
        check(keep_prefix(out, fed, eos, 2, 0, 10, 998, 1000, false) == 1, "the next position would pass max_context");
    }
    {
        const int32_t out[] = {5, 7};
        const int32_t fed[] = {3, 6};
        const bool eos[] = {false};
        check(keep_prefix(out, fed, eos, 2, 0, 10, 100, 1000, false) == 1, "two rows, the draft rejected");
    }
    {
        const int32_t out[] = {5, 7};
        const int32_t fed[] = {3, 5};
        const bool eos[] = {true, false};
        check(keep_prefix(out, fed, eos, 2, 0, 10, 100, 1000, false) == 1, "the pick is an end-of-turn token");
    }
    {
        const int32_t out[] = {5, 7};
        const int32_t fed[] = {3, 5};
        const bool eos[] = {false, false};
        check(keep_prefix(out, fed, eos, 2, 0, 10, 100, 1000, true) == 1, "the slot is stopped");
    }
    {   // a chain: out[j] is the pick after the token fed at p + j
        const int32_t out[] = {5, 5, 7, 9};
        const int32_t fed[] = {3, 5, 5, 7};
        const bool eos[] = {false, false, false};
        check(keep_prefix(out, fed, eos, 4, 0, 10, 100, 1000, false) == 4, "a four-row chain, all accepted");
    }
    {
        const int32_t out[] = {5, 6, 7, 9};
        const int32_t fed[] = {3, 5, 5, 7};
        const bool eos[] = {false, false, false};
        check(keep_prefix(out, fed, eos, 4, 0, 10, 100, 1000, false) == 2, "a rejected draft ends the prefix");
    }
    {
        const int32_t out[] = {5, 5, 7, 9};
        const int32_t fed[] = {3, 5, 5, 7};
        const bool eos[] = {false, false, true};
        check(keep_prefix(out, fed, eos, 4, 0, 10, 100, 1000, false) == 3, "an end-of-turn pick ends the prefix");
    }
    {   // the bounds apply row by row mid-chain
        const int32_t out[] = {5, 5, 7, 9};
        const int32_t fed[] = {3, 5, 5, 7};
        const bool eos[] = {false, false, false};
        check(keep_prefix(out, fed, eos, 4, 0, 3, 100, 1000, false) == 3, "max_new stops the chain mid-window");
        check(keep_prefix(out, fed, eos, 4, 0, 10, 996, 1000, false) == 3, "max_context stops the chain mid-window");
    }
    {   // the token itself always commits: row 0 needs nothing accepted
        const int32_t out[] = {6, 7};
        const int32_t fed[] = {3, 5};
        const bool eos[] = {true, false};
        check(keep_prefix(out, fed, eos, 2, 0, 10, 100, 1000, false) == 1, "row 0 commits on its own");
    }

    std::printf("solo_in_place_test: %d checks OK\n", checks);
    return 0;
}