// include/strata/core/qfn_ep.hpp - SAGUARO_QFN_EP's arithmetic (expert-parallel decode beside a layer split,
// DESIGN-qwen4-ep 3.1/4.2/4.5): the pairs' parsing, the share's limit, the ring the pairs give, the heat-ordered
// greedy pick (src/ds4/ds4_ep.hpp's ep_select_pool shape) and the group's static re-partition with the residency
// table it writes - pure functions, CPU only, shared by generate.cpp and tests/core/qfn_ep_test.cpp (ds4_ep.hpp's
// shape).  No CUDA, no device: the exchange's card behaviour is the manager's A/B.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

// SAGUARO_QFN_EP_SHARE: a number, 0.05 .. 1.0.  1.0 is the static re-partition of DESIGN-qwen4-ep 3.1 (every
// expert of every layer finds a card; the default for the mode); less when a card must keep a hot set of its own
// layers' experts and only the rest of its room is re-divided.  (DS4's bar refuses 1 - there the share hands a
// card's experts to its PARTNER; here the group re-divides its own room, so the whole room may be re-divided.)
inline bool qfn_ep_share_ok(const char* sv) {
    char* e = nullptr;
    const double s = std::strtod(sv, &e);
    return e != sv && *e == 0 && s >= 0.05 && s <= 1.0;
}
inline double qfn_ep_share(const char* sv) { return std::strtod(sv, nullptr); }

// SAGUARO_QFN_EP_PAIRS "a:b[,c:d]" (CUDA ids, both of a pair cards of the split): the pairs as group indices
// through gi_of (-1: no such card).  The shape is src/ds4/ds4_ep.hpp's ep_parse_pairs: false + why on a malformed
// pair, a card not in the engine, a pair of one card twice, or a card in two pairs.
inline bool qfn_ep_parse_pairs(const std::string& ps, const std::function<int(int)>& gi_of,
                               std::vector<std::pair<int, int>>& out, std::string& err) {
    out.clear();
    for (size_t p = 0; p < ps.size();) {
        const size_t c = ps.find(':', p), n = ps.find(',', p);
        if (c == std::string::npos || (n != std::string::npos && c > n)) {
            err = "a:b[,c:d] (CUDA ids)";
            return false;
        }
        const int a = gi_of(std::atoi(ps.c_str() + p)), b = gi_of(std::atoi(ps.c_str() + c + 1));
        if (a < 0 || b < 0 || a == b) {
            err = "each pair two different cards of the split, each in one pair";
            return false;
        }
        for (const auto& q : out)
            if (q.first == a || q.first == b || q.second == a || q.second == b) {
                err = "each pair two different cards of the split, each in one pair";
                return false;
            }
        out.push_back({a, b});
        p = n == std::string::npos ? ps.size() : n + 1;
    }
    if (out.empty()) {
        err = "a:b[,c:d] (CUDA ids)";
        return false;
    }
    return true;
}

// The ring the pairs give: the re-partition fills the cards in this order and the exchange's hops ride it (inside
// a pair P2P where the cards reach each other, across pairs host memory - DESIGN-qwen4-ep 3.1).  Each pair's two
// cards adjacent, first then second, pairs in the order given.  false + why when the pairs do not cover the
// group exactly once - unlike DS4 (whose pairs need not cover every card: an unpaired card simply has no
// partner), the re-partition needs every card of the split in the ring, or a card's quarter has no order to
// take it in.
inline bool qfn_ep_ring(const std::vector<std::pair<int, int>>& pairs, int n_cards, std::vector<int>& order,
                        std::string& err) {
    order.clear();
    if (n_cards < 2) {
        err = "the split needs two or more cards";
        return false;
    }
    std::vector<uint8_t> seen((size_t) n_cards, 0);
    for (const auto& pr : pairs)
        for (int gi : {pr.first, pr.second}) {
            if (gi < 0 || gi >= n_cards || seen[(size_t) gi]) {
                err = "each card of the split in exactly one pair";
                return false;
            }
            seen[(size_t) gi] = 1;
            order.push_back(gi);
        }
    for (int i = 0; i < n_cards; ++i)
        if (!seen[(size_t) i]) {
            err = "SAGUARO_QFN_EP_PAIRS must pair every card of the split exactly once";
            return false;
        }
    return true;
}

// one re-partition candidate: an expert of the group - its layer, its expert, the share of a token's picks the
// routing profile gives it (0: the profile does not name it), and the bytes it takes (256-byte aligned, as the
// expert caches account theirs)
struct QfnEpCand {
    int layer = 0, e = 0;
    double share = 0.0;
    size_t bytes = 0;
};

// the caches' accounting: a blob's room, 256-byte aligned up (ds4_ep.hpp's side's align256)
inline size_t qfn_ep_align256(size_t b) { return (b + 255) / 256 * 256; }

// the pool's greedy pick (src/ds4/ds4_ep.hpp's ep_select_pool, the same shape): the most-routed first (ties: the
// candidate order, stable), every one that fits in what is left takes its room; one too big for the cap does not
// stop the scan (a smaller, still-hot one may fit)
inline std::vector<QfnEpCand> qfn_ep_select_pool(std::vector<QfnEpCand> c, size_t cap) {
    std::stable_sort(c.begin(), c.end(),
                     [](const QfnEpCand& a, const QfnEpCand& b) { return a.share > b.share; });
    std::vector<QfnEpCand> got;
    size_t used = 0;
    for (const QfnEpCand& x : c)
        if (used + x.bytes <= cap) {
            got.push_back(x);
            used += x.bytes;
        }
    return got;
}

// The group's static re-partition (DESIGN-qwen4-ep 3.1/4.5 step 2): the cards in ring order, each taking
// greedily from what is left - the hottest first, ties in candidate order, stable - up to its cap (qfn_ep_select_pool
// applied card after card, the taken ones out of the pool).  per_card[c] is card c's share.  Returns what no
// card's cap could take: at share 1.0 that is the refusal (a card cannot hold its share - the caller names the
// leftovers); below 1.0 they are the hot set the cards keep (their layer's owner holds them, or the CPU lane
// takes the pick, exactly as an expert no cache holds today).
inline std::vector<QfnEpCand> qfn_ep_partition(const std::vector<QfnEpCand>& cands, const std::vector<int>& ring,
                                               const std::vector<size_t>& caps,
                                               std::vector<std::vector<QfnEpCand>>& per_card) {
    per_card.assign(caps.size(), {});
    std::vector<QfnEpCand> c = cands;
    std::stable_sort(c.begin(), c.end(),
                     [](const QfnEpCand& a, const QfnEpCand& b) { return a.share > b.share; });
    for (const int card : ring) {
        if (card < 0 || (size_t) card >= caps.size()) continue;
        std::vector<QfnEpCand> rest;
        size_t used = 0;
        for (const QfnEpCand& x : c)
            if (used + x.bytes <= caps[(size_t) card]) {
                per_card[(size_t) card].push_back(x);
                used += x.bytes;
            } else {
                rest.push_back(x);   // too big for this card's room left: a later card (or the owner) may take it
            }
        c.swap(rest);
    }
    return c;
}

// The residency table the plan resolves each pick through (DESIGN-qwen4-ep 4.5 step 2): (layer * n_expert +
// expert) -> the group card that holds it, or -1 when no card took it (the layer's owner keeps it, or the CPU
// lane computes the pick).  Written once at load; the dispatch reads it per pick.
inline void qfn_ep_write_residency(const std::vector<std::vector<QfnEpCand>>& per_card, int64_t n_layers,
                                   int64_t n_expert, std::vector<int32_t>& res) {
    res.assign((size_t) (n_layers * n_expert), (int32_t) -1);
    for (size_t c = 0; c < per_card.size(); ++c)
        for (const QfnEpCand& x : per_card[c]) {
            if (x.layer < 0 || x.layer >= n_layers || x.e < 0 || x.e >= n_expert) continue;
            res[(size_t) x.layer * (size_t) n_expert + (size_t) x.e] = (int32_t) c;
        }
}

// The exchange's routing (DESIGN-qwen4-ep 4.5 step 3): the card that computes (layer, expert) when `self` does not
// hold it, or -1 - self holds it (the layer's owner computes it through its own cache, a kind-0 hit), no card took
// it (the CPU lane does), or the table was never written.  The dispatch reads the residency table the re-partition
// wrote (qfn_ep_write_residency) per pick: an entry whose holder is another card is the kind-2 entry that card
// computes, its row landing in the owner's parts buffer before the combine (rows, not partial sums).  Bounds-checked
// exactly like ExpertCache::slot_of (layer and expert in range, or -1 rather than reading whatever is adjacent).
inline int qfn_ep_holder(const int32_t* own, int64_t n_layers, int64_t n_expert, int n_cards, int64_t layer,
                         int64_t expert, int self) {
    if (own == nullptr || n_layers <= 0 || n_expert <= 0 || layer < 0 || layer >= n_layers || expert < 0 ||
        expert >= n_expert)
        return -1;
    const int32_t c = own[(size_t) (layer * (size_t) n_expert + (size_t) expert)];
    if (c < 0 || c == self || c >= n_cards) return -1;
    return (int) c;
}

}  // namespace strata::core