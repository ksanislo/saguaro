// sm61_batch_attn: which cards, windows and K/V the one-launch attention takes (saguaro_qfn/kernels/sm61_batch_attn.hpp).
// Header-only, no GPU.  Built twice: as the CUDA build sees the rules, and with SAGUARO_USE_HIP, where every answer is no.
// The same questions are then put to rules with one mistake each; a mistake the questions miss fails the test too.
#include "saguaro_qfn/kernels/sm61_batch_attn.hpp"

#include <cstdio>
#include <functional>
#include <vector>

namespace ba = strata::kernels::batch_attn;
using Card = std::function<bool(bool, bool, bool, int)>;
using Window = std::function<bool(const std::vector<int>&)>;
using Kv = std::function<bool(int, bool)>;
using Blocks = std::function<bool(int64_t, int, int64_t, int64_t)>;

// Qwen4-35B-A3B's selection: 2,051 cells in pages of 4, so a row can name 514 blocks
static int wrong_blocks(const Blocks& blocks, bool say) {
    int bad = 0;
    auto want = [&](int64_t slots, int rows, bool should) {
        if (blocks(slots, rows, 2051, 4) == should) return;
        ++bad;
        if (say) std::printf("FAIL %d rows in a window of %lld blocks: %s\n", rows, (long long) slots, should ? "not taken" : "taken");
    };
#if defined(SAGUARO_USE_HIP)
    constexpr bool cuda = false;
#else
    constexpr bool cuda = true;
#endif
    want(0, 8, cuda);               // the slot's K/V is resident: nothing is fetched
    want(2048, 3, cuda); want(2048, 4, false);
    want(5 * 514, 5, cuda); want(5 * 514 - 1, 5, false);
    want(1024, 1, cuda); want(1023, 1, false);   // kv_stream_resolve's sweep needs 1,024
    want(5120, 8, cuda);            // the smallest window the engine maps (qsa_kv_resident_min) holds every window taken
    return bad;
}

static int wrong(const Card& card, const Window& window, const Kv& kv, bool say) {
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
    // attn_p40_on's and scores_p40_sms' rule: compute capability major 6 and their settings
    want(card(true, true, true, 6), cuda, "a Pascal card, the three settings on");
    want(card(false, true, true, 6), false, "sm61_batch_attn off");
    want(card(true, false, true, 6), false, "attn_p40 off");
    want(card(true, true, false, 6), false, "scores_p40 off");
    for (int cc : {0, 5, 7, 8, 9, 10, 12, 61}) want(card(true, true, true, cc), false, "a card that is not Pascal");
    want(kv(strata::kernels::kKvInt8, false), cuda, "int8 K/V with FP32 keys");
    for (int f : {(int) strata::kernels::kKvF16, (int) strata::kernels::kKvQ4, (int) strata::kernels::kKvHybrid}) want(kv(f, false), false, "a K/V format without a kernel");
    want(kv(strata::kernels::kKvInt8, true), false, "FP16 indexer keys");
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
    const Card card = ba::takes_card;
    const Window window = [](const std::vector<int>& w) { return ba::takes_window(w.data(), (int) w.size()); };
    const Kv kv = ba::takes_kv;
    const int bad = wrong(card, window, kv, true) + wrong_blocks(ba::takes_blocks, true);
    int missed = 0;
#if !defined(SAGUARO_USE_HIP)
    const Card right_card = [](bool s, bool a, bool c, int cc) { return s && a && c && cc == 6; };
    const Kv right_kv = [](int fmt, bool fp16) { return fmt == strata::kernels::kKvInt8 && !fp16; };
    auto rule = [](int min_slots, int max_rows, int min_each) {
        return Window([=](const std::vector<int>& w) {
            int sum = 0;
            for (int n : w) { if (n < min_each) return false; sum += n; }
            return (int) w.size() >= min_slots && w.size() <= 8 && sum <= max_rows;
        });
    };
    const Window right_window = rule(2, 8, 1);
    if (wrong(right_card, right_window, right_kv, true)) { std::printf("FAIL the questions refuse a right rule\n"); ++missed; }
    struct { const char* what; Card c; Window w; Kv k; } mistakes[] = {
        {"takes one slot alone", right_card, rule(1, 8, 1), right_kv},
        {"takes nine rows", right_card, rule(2, 9, 1), right_kv},
        {"takes a slot without rows", right_card, rule(2, 8, 0), right_kv},
        {"takes one-row slots only", right_card, [](const std::vector<int>& w) { for (int n : w) if (n != 1) return false; return w.size() >= 2 && w.size() <= 8; }, right_kv},
        {"ignores its own setting", [](bool, bool a, bool c, int cc) { return a && c && cc == 6; }, right_window, right_kv},
        {"ignores attn_p40", [](bool s, bool, bool c, int cc) { return s && c && cc == 6; }, right_window, right_kv},
        {"ignores scores_p40", [](bool s, bool a, bool, int cc) { return s && a && cc == 6; }, right_window, right_kv},
        {"takes every card before sm_75", [](bool s, bool a, bool c, int cc) { return s && a && c && cc < 7; }, right_window, right_kv},
        {"reads 61 for the major version", [](bool s, bool a, bool c, int cc) { return s && a && c && cc == 61; }, right_window, right_kv},
        {"takes every K/V format", right_card, right_window, [](int, bool fp16) { return !fp16; }},
        {"takes FP16 indexer keys", right_card, right_window, [](int fmt, bool) { return fmt == strata::kernels::kKvInt8; }},
    };
    struct { const char* what; Blocks b; } block_mistakes[] = {
        {"asks for one row's blocks only", [](int64_t n, int, int64_t c, int64_t p) { return n == 0 || (n >= 1024 && n >= c / p + 2); }},
        {"asks for no block to spare", [](int64_t n, int r, int64_t c, int64_t p) { return n == 0 || (n >= 1024 && n >= r * (c / p)); }},
        {"asks for a block too many", [](int64_t n, int r, int64_t c, int64_t p) { return n == 0 || (n >= 1024 && n > r * (c / p + 2)); }},
        {"forgets the sweep's 1,024", [](int64_t n, int r, int64_t c, int64_t p) { return n == 0 || n >= r * (c / p + 2); }},
        {"refuses a resident slot", [](int64_t n, int r, int64_t c, int64_t p) { return n >= 1024 && n >= r * (c / p + 2); }},
    };
    if (wrong_blocks([](int64_t n, int r, int64_t c, int64_t p) { return n == 0 || (n >= 1024 && n >= r * (c / p + 2)); }, true)) { std::printf("FAIL the questions refuse a right rule\n"); ++missed; }
    for (const auto& m : block_mistakes) {
        const int n = wrong_blocks(m.b, false);
        std::printf("a rule that %s: %s\n", m.what, n ? "caught" : "MISSED");
        missed += n == 0;
    }
    for (const auto& m : mistakes) {
        const int n = wrong(m.c, m.w, m.k, false);
        std::printf("a rule that %s: %s\n", m.what, n ? "caught" : "MISSED");
        missed += n == 0;
    }
#endif
    std::printf("sm61_batch_attn_gate_test: %s (%d wrong answers, %d mistakes missed)\n", bad || missed ? "FAIL" : "OK", bad, missed);
    return bad || missed;
}
