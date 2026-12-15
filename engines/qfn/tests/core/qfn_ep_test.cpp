// tests/core/qfn_ep_test.cpp - SAGUARO_QFN_EP's load-time arithmetic (expert-parallel decode beside a layer split,
// DESIGN-qwen4-ep 4.5 step 2): the share's limit, the pairs' parsing, the ring the pairs give, the heat-ordered
// greedy pick and the group's static re-partition with its residency table the load runs through
// include/strata/core/qfn_ep.hpp (src/ds4/ds4_ep.hpp + tests/ds4_ep_test.cpp's shape: pure functions, no GPU, no
// CUDA - as route_window_test).  The exchange's card behaviour is the manager's A/B.
#include "strata/core/qfn_ep.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using strata::core::qfn_ep_align256;
using strata::core::qfn_ep_holder;
using strata::core::qfn_ep_parse_pairs;
using strata::core::qfn_ep_partition;
using strata::core::qfn_ep_ring;
using strata::core::qfn_ep_select_pool;
using strata::core::qfn_ep_share;
using strata::core::qfn_ep_share_ok;
using strata::core::qfn_ep_write_residency;
using strata::core::QfnEpCand;

static int g_fail = 0;
#define EXPECT(cond, msg, ...)                                                                    \
    do {                                                                                          \
        if (!(cond)) {                                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            ++g_fail;                                                                             \
        }                                                                                         \
    } while (0)

static void test_share() {
    EXPECT(qfn_ep_share_ok("1"), "the static re-partition's share 1.0 is on it (DESIGN-qwen4-ep 4.2)");
    EXPECT(qfn_ep_share_ok("0.5"), "a kept hot set's share 0.5 is fine");
    EXPECT(qfn_ep_share_ok("0.05"), "the bar 0.05 is on it");
    EXPECT(!qfn_ep_share_ok("1.01"), "over 1 is no share of a room");
    EXPECT(!qfn_ep_share_ok("0.04"), "share 0.04 is under the floor");
    EXPECT(!qfn_ep_share_ok("abc"), "not a number at all");
    EXPECT(!qfn_ep_share_ok("0.5x"), "trailing junk is not a share");
    EXPECT(!qfn_ep_share_ok(""), "an empty value is not a share");
    EXPECT(qfn_ep_share("0.75") == 0.75, "the share reads as its number");
}

static void test_pairs() {
    // the group's four cards: CUDA ids 0..3 at the same group indices (the split's order)
    auto gi = [](int id) { return (id >= 0 && id < 4) ? id : -1; };
    std::vector<std::pair<int, int>> out;
    std::string err;
    EXPECT(qfn_ep_parse_pairs("0:1,2:3", gi, out, err) && out.size() == 2 && out[0].first == 0 && out[0].second == 1 &&
               out[1].first == 2 && out[1].second == 3,
           "the default 0:1,2:3 pairs the two same-socket couples (err: %s)", err.c_str());
    EXPECT(qfn_ep_parse_pairs("1:0", gi, out, err) && out.size() == 1 && out[0].first == 1 && out[0].second == 0,
           "one pair reversed is one pair (err: %s)", err.c_str());
    err.clear();
    EXPECT(!qfn_ep_parse_pairs("0-1", gi, out, err) && !err.empty(), "a:b is the form, a dash is refused");
    err.clear();
    EXPECT(!qfn_ep_parse_pairs("1:1", gi, out, err) && !err.empty(), "a card is not its own partner");
    err.clear();
    EXPECT(!qfn_ep_parse_pairs("0:1,1:2", gi, out, err) && !err.empty(), "a card in two pairs is refused");
    err.clear();
    EXPECT(!qfn_ep_parse_pairs("0:4", gi, out, err) && !err.empty(), "CUDA4 is not in this engine");
    err.clear();
    EXPECT(!qfn_ep_parse_pairs("", gi, out, err) && !err.empty(), "an empty pairs list is refused");
}

static void test_ring() {
    std::vector<int> order;
    std::string err;
    EXPECT(qfn_ep_ring({{0, 1}, {2, 3}}, 4, order, err) && order.size() == 4 && order[0] == 0 && order[1] == 1 &&
               order[2] == 2 && order[3] == 3,
           "the default's ring is the pairs in order, each pair adjacent (err: %s)", err.c_str());
    EXPECT(qfn_ep_ring({{1, 0}, {3, 2}}, 4, order, err) && order[0] == 1 && order[1] == 0 && order[2] == 3 &&
               order[3] == 2,
           "a reversed pair keeps the ring inside the pair (err: %s)", err.c_str());
    EXPECT(qfn_ep_ring({{0, 1}, {2, 3}}, 4, order, err) && order.size() == 4, "a covering pair list passes");
    err.clear();
    EXPECT(!qfn_ep_ring({{0, 1}}, 4, order, err), "pairs that miss a card are refused: the ring must cover the group");
    EXPECT(!err.empty(), "the refusal says why (err: %s)", err.c_str());
    err.clear();
    EXPECT(!qfn_ep_ring({{0, 1}, {1, 2}}, 4, order, err), "a card twice is refused");
    err.clear();
    EXPECT(!qfn_ep_ring({{0, 1}, {2, 3}}, 2, order, err), "a pair outside the group is refused");
    err.clear();
    EXPECT(!qfn_ep_ring({}, 1, order, err), "one card is no group");
    EXPECT(qfn_ep_ring({{0, 1}, {2, 3}}, 4, order, err) && order.size() == 4, "the four-card ring takes every card once");
}

static void test_pool() {
    // three experts: the hottest does not fit beside the second, the smallest still takes its room after it
    const std::vector<QfnEpCand> c = {{5, 7, 0.9, 400}, {5, 2, 0.5, 200}, {6, 0, 0.5, 100}};
    std::vector<QfnEpCand> got = qfn_ep_select_pool(c, 350);
    EXPECT(got.size() == 2 && got[0].e == 2 && got[1].e == 0,
           "the most-routed first, a too-big one skipped, a smaller hot one still fills (got %zu)", got.size());
    got = qfn_ep_select_pool(c, 1000);
    EXPECT(got.size() == 3 && got[0].e == 7 && got[1].e == 2 && got[2].e == 0,
           "all fit: the order is the share's, ties the scan's");
    EXPECT(qfn_ep_select_pool(c, 99).empty(), "a cap under every expert holds none");
    EXPECT(qfn_ep_select_pool({}, 4096).empty(), "no candidates, no pool");
    EXPECT(qfn_ep_align256(0) == 0 && qfn_ep_align256(1) == 256 && qfn_ep_align256(256) == 256 &&
               qfn_ep_align256(257) == 512,
           "the caches' accounting aligns a blob's room up to 256");
}

static void test_partition() {
    // four cards, one pair each of two experts per layer; caps sized so the ring's order decides who keeps what
    std::vector<QfnEpCand> c;
    for (int l = 0; l < 4; ++l)
        for (int e = 0; e < 4; ++e)
            c.push_back({l, e, (double) (16 - (l * 4 + e)), 100});   // hottest first in candidate order
    std::vector<std::pair<int, int>> pairs = {{0, 1}, {2, 3}};
    std::vector<int> ring;
    std::string err;
    EXPECT(qfn_ep_ring(pairs, 4, ring, err), "the ring (err: %s)", err.c_str());
    std::vector<std::vector<QfnEpCand>> per_card;
    std::vector<QfnEpCand> left = qfn_ep_partition(c, ring, {400, 400, 400, 400}, per_card);
    EXPECT(left.empty(), "the whole re-partition fits: nothing is left (left %zu)", left.size());
    EXPECT(per_card.size() == 4, "every card has its share");
    int total = 0;
    for (const auto& v : per_card) total += (int) v.size();
    EXPECT(total == 16, "every expert lands on exactly one card (got %d)", total);
    EXPECT(per_card[0].size() == 4 && per_card[0][0].e == 0 && per_card[0][1].e == 1,
           "the ring's first card takes the hottest first (got %zu, first e %d)", per_card[0].size(),
           per_card[0].empty() ? -1 : per_card[0][0].e);
    // a tie in share keeps the candidate order, stable - the same rule ep_select_pool follows
    std::vector<QfnEpCand> tie = {{0, 3, 0.5, 100}, {0, 1, 0.5, 100}, {0, 2, 0.5, 100}};
    std::vector<QfnEpCand> got = qfn_ep_select_pool(tie, 250);
    EXPECT(got.size() == 2 && got[0].e == 3 && got[1].e == 1,
           "equal shares keep the candidate order (got %zu)", got.size());
    // a too-big expert does not stop the scan: a smaller, still-hot one takes its room
    std::vector<QfnEpCand> mixed = {{0, 0, 0.9, 400}, {0, 1, 0.5, 100}};
    got = qfn_ep_select_pool(mixed, 150);
    EXPECT(got.size() == 1 && got[0].e == 1, "the too-big one is skipped, the smaller hot one fills");
    // the leftovers: what no card's cap takes, in heat order - the caller's refusal (share 1.0) or the hot set
    left = qfn_ep_partition(c, ring, {150, 150, 150, 150}, per_card);
    EXPECT(!left.empty(), "caps under the whole leave the rest over");
    EXPECT(left[0].share >= left.back().share, "the leftovers are the coldest: the hottest took the rooms");
    int taken = 0;
    for (const auto& v : per_card) taken += (int) v.size();
    EXPECT(taken + (int) left.size() == 16, "every expert is either taken or left (got %d + %zu)", taken, left.size());
    // a card whose cap is zero takes nothing, and the others cover for it (600 + 500 + 500 = the whole 1600)
    per_card.clear();
    left = qfn_ep_partition(c, ring, {0, 600, 500, 500}, per_card);
    EXPECT(per_card[0].empty() && left.empty(), "an empty cap takes nothing; the rest hold the whole");
    EXPECT(qfn_ep_partition({}, ring, {100, 100}, per_card).empty() && per_card[0].empty() && per_card[1].empty(),
           "no candidates, no shares");
}

static void test_residency() {
    std::vector<std::vector<QfnEpCand>> per_card = {{{0, 1, 0.5, 100}, {1, 0, 0.4, 100}},
                                                    {{0, 0, 0.6, 100}, {2, 1, 0.3, 100}}};
    std::vector<int32_t> res;
    qfn_ep_write_residency(per_card, 3, 2, res);
    EXPECT(res.size() == 6, "the table is n_layers x n_expert (got %zu)", res.size());
    EXPECT(res[0 * 2 + 1] == 0 && res[1 * 2 + 0] == 0, "card 0's experts read as 0");
    EXPECT(res[0 * 2 + 0] == 1 && res[2 * 2 + 1] == 1, "card 1's experts read as 1");
    EXPECT(res[1 * 2 + 1] == -1 && res[2 * 2 + 0] == -1, "an expert no card took reads as -1");
    std::vector<std::vector<QfnEpCand>> odd = {{{9, 0, 0.5, 100}, {0, 5, 0.5, 100}}};
    qfn_ep_write_residency(odd, 3, 2, res);
    bool odd_ok = res.size() == 6;
    for (const int32_t v : res) odd_ok = odd_ok && v == -1;
    EXPECT(odd_ok, "an out-of-range candidate writes nothing off the table (every entry stays -1)");
    std::vector<std::vector<QfnEpCand>> ok = {{{0, 1, 0.5, 100}}};
    qfn_ep_write_residency(ok, 3, 2, res);
    EXPECT(res[1] == 0 && res[0] == -1 && res[2] == -1, "a fresh table zeroes the rest (the assign clears it)");
}

// The exchange's routing (DESIGN-qwen4-ep 4.5 step 3): the dispatch resolves each pick through the residency table
// the re-partition wrote, and qfn_ep_holder is that resolution - the card that computes the pick when the running
// card does not hold it, or -1 (the running card holds it, or no card does and the CPU lane takes it).
static void test_holder() {
    // card 0 holds (0,1) and (1,0); card 1 holds (0,0) and (2,1); (1,1) and (2,0) are no card's
    std::vector<std::vector<QfnEpCand>> per_card = {{{0, 1, 0.5, 100}, {1, 0, 0.4, 100}},
                                                    {{0, 0, 0.6, 100}, {2, 1, 0.3, 100}}};
    std::vector<int32_t> res;
    qfn_ep_write_residency(per_card, 3, 2, res);
    const int32_t* own = res.data();
    // another card's expert: that card computes it (kind 2)
    EXPECT(qfn_ep_holder(own, 3, 2, 2, 0, 1, 1) == 0, "card 0's expert, run on card 1: card 0 computes it");
    EXPECT(qfn_ep_holder(own, 3, 2, 2, 1, 0, 1) == 0, "card 0's other expert, run on card 1: card 0 computes it");
    EXPECT(qfn_ep_holder(own, 3, 2, 2, 0, 0, 0) == 1, "card 1's expert, run on card 0: card 1 computes it");
    EXPECT(qfn_ep_holder(own, 3, 2, 2, 2, 1, 0) == 1, "card 1's other expert, run on card 0: card 1 computes it");
    // the running card's own expert: it computes it through its own cache (a kind-0 hit), never routed away
    EXPECT(qfn_ep_holder(own, 3, 2, 2, 0, 1, 0) == -1, "an expert the running card holds is not routed away");
    EXPECT(qfn_ep_holder(own, 3, 2, 2, 0, 0, 1) == -1, "the same from the other side");
    // no card's expert: the CPU lane
    EXPECT(qfn_ep_holder(own, 3, 2, 2, 1, 1, 0) == -1, "an expert no card took is the CPU lane's");
    EXPECT(qfn_ep_holder(own, 3, 2, 2, 2, 0, 1) == -1, "the same from the other side");
    // a table never written, and a holder outside the group: both read as no holder
    EXPECT(qfn_ep_holder(nullptr, 3, 2, 2, 0, 0, 0) == -1, "a null table routes nothing");
    std::vector<std::vector<QfnEpCand>> wide = {{{0, 0, 0.5, 100}}, {}, {{1, 1, 0.5, 100}}};
    std::vector<int32_t> res2;
    qfn_ep_write_residency(wide, 2, 2, res2);   // card 2 holds (1,1), but the group is two cards
    EXPECT(qfn_ep_holder(res2.data(), 2, 2, 2, 1, 1, 0) == -1, "a holder outside the group reads as no holder");
    // bounds, exactly as ExpertCache::slot_of checks them
    EXPECT(qfn_ep_holder(own, 3, 2, 2, -1, 0, 0) == -1, "a negative layer routes nothing");
    EXPECT(qfn_ep_holder(own, 3, 2, 2, 3, 0, 0) == -1, "a layer past the table routes nothing");
    EXPECT(qfn_ep_holder(own, 3, 2, 2, 0, -1, 0) == -1, "a negative expert routes nothing");
    EXPECT(qfn_ep_holder(own, 3, 2, 2, 0, 2, 0) == -1, "an expert past the row routes nothing");
    EXPECT(qfn_ep_holder(own, 0, 2, 2, 0, 0, 0) == -1 && qfn_ep_holder(own, 3, 0, 2, 0, 0, 0) == -1,
           "a zero dimension routes nothing");
    // the routing agrees with the re-partition it reads: every expert a card took is that card's when another runs
    std::vector<QfnEpCand> c;
    for (int l = 0; l < 4; ++l)
        for (int e = 0; e < 4; ++e) c.push_back({l, e, (double) (16 - (l * 4 + e)), 100});
    std::vector<int> ring;
    std::string err;
    EXPECT(qfn_ep_ring({{0, 1}, {2, 3}}, 4, ring, err), "the ring (err: %s)", err.c_str());
    std::vector<std::vector<QfnEpCand>> parts;
    EXPECT(qfn_ep_partition(c, ring, {400, 400, 400, 400}, parts).empty(), "the whole re-partition fits");
    std::vector<int32_t> res3;
    qfn_ep_write_residency(parts, 4, 4, res3);
    bool agree = true;
    for (int l = 0; l < 4; ++l)
        for (int e = 0; e < 4; ++e) {
            const int32_t holder = res3[(size_t) (l * 4 + e)];
            for (int self = 0; self < 4; ++self) {
                const int got = qfn_ep_holder(res3.data(), 4, 4, 4, l, e, self);
                const int want = (holder >= 0 && holder != self) ? holder : -1;
                if (got != want) agree = false;
            }
        }
    EXPECT(agree, "the routing returns exactly the card the re-partition placed each expert on (unless it is the "
                  "running card's)");
}

int main() {
    test_share();
    test_pairs();
    test_ring();
    test_pool();
    test_partition();
    test_residency();
    test_holder();
    if (g_fail != 0) {
        std::fprintf(stderr, "qfn_ep_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("qfn_ep_test: all checks passed\n");
    return 0;
}