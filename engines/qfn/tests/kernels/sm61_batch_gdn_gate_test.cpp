// sm61_batch_gdn: which cards and which windows the one-launch recurrence takes (saguaro_qfn/kernels/sm61_batch_gdn.hpp).
// Header-only, no GPU.  Built twice: as the CUDA build sees the rules, and with SAGUARO_USE_HIP, where every answer is no.
// The same questions are then put to rules with one mistake each; a mistake the questions miss fails the test too.
#include "saguaro_qfn/kernels/sm61_batch_gdn.hpp"

#include <cstdio>
#include <functional>
#include <vector>

namespace bg = strata::kernels::batch_gdn;
using Card = std::function<bool(bool, bool, int)>;
using Window = std::function<bool(const std::vector<int>&)>;

static int wrong(const Card& card, const Window& window, bool say) {
    int bad = 0;
    auto want = [&](bool got, bool should, const char* what) {
        if (got == should) return;
        ++bad;
        if (say) std::printf("FAIL %s: %s\n", what, got ? "taken" : "not taken");
    };
#if defined(SAGUARO_USE_HIP)
    constexpr bool cuda = false;
#else
    constexpr bool cuda = true;
#endif
    // gdn_step_p40's rule (gdn_p40_on): compute capability major 6 and the gdn_p40 setting
    want(card(true, true, 6), cuda, "a Pascal card, both settings on");
    want(card(false, true, 6), false, "sm61_batch_gdn off");
    want(card(true, false, 6), false, "gdn_p40 off");
    for (int cc : {0, 5, 7, 8, 9, 10, 12, 61}) want(card(true, true, cc), false, "a card that is not Pascal");
    for (const std::vector<int>& w : std::vector<std::vector<int>>{{1, 1}, {5, 1, 1, 1}, {1, 1, 1, 5}, {4, 4}, {7, 1}, {2, 1, 3, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1}})
        want(window(w), cuda, "a window of several slots");
    for (int n = 1; n <= 8; ++n) want(window({n}), false, "one slot alone");
    want(window({}), false, "no slots");
    want(window({5, 1, 1, 1, 1}), false, "nine rows");
    want(window({8, 1}), false, "nine rows of two slots");
    want(window({3, 0, 1}), false, "a slot without rows");
    want(window({3, -1, 1}), false, "a slot with a negative count");
    want(window({1, 1, 1, 1, 1, 1, 1, 1, 1}), false, "nine slots");
    return bad;
}

int main() {
    const Card card = bg::takes_card;
    const Window window = [](const std::vector<int>& w) { return bg::takes_window(w.data(), (int) w.size()); };
    const int bad = wrong(card, window, true);
    int missed = 0;
#if !defined(SAGUARO_USE_HIP)
    const Card right_card = [](bool s, bool p, int cc) { return s && p && cc == 6; };
    auto rule = [](int min_slots, int max_rows, int min_each) {
        return Window([=](const std::vector<int>& w) {
            int sum = 0;
            for (int n : w) { if (n < min_each) return false; sum += n; }
            return (int) w.size() >= min_slots && w.size() <= 8 && sum <= max_rows;
        });
    };
    if (wrong(right_card, rule(2, 8, 1), true)) { std::printf("FAIL the questions refuse a right rule\n"); ++missed; }
    struct { const char* what; Card c; Window w; } mistakes[] = {
        {"takes one slot alone", right_card, rule(1, 8, 1)},
        {"takes nine rows", right_card, rule(2, 9, 1)},
        {"takes a slot without rows", right_card, rule(2, 8, 0)},
        {"takes one-row slots only", right_card, [](const std::vector<int>& w) { for (int n : w) if (n != 1) return false; return w.size() >= 2 && w.size() <= 8; }},
        {"ignores its own setting", [](bool, bool p, int cc) { return p && cc == 6; }, rule(2, 8, 1)},
        {"ignores gdn_p40", [](bool s, bool, int cc) { return s && cc == 6; }, rule(2, 8, 1)},
        {"takes every card before sm_75", [](bool s, bool p, int cc) { return s && p && cc < 7; }, rule(2, 8, 1)},
        {"reads 61 for the major version", [](bool s, bool p, int cc) { return s && p && cc == 61; }, rule(2, 8, 1)},
    };
    for (const auto& m : mistakes) {
        const int n = wrong(m.c, m.w, false);
        std::printf("a rule that %s: %s\n", m.what, n ? "caught" : "MISSED");
        missed += n == 0;
    }
#endif
    std::printf("sm61_batch_gdn_gate_test: %s (%d wrong answers, %d mistakes missed)\n", bad || missed ? "FAIL" : "OK", bad, missed);
    return bad || missed;
}
