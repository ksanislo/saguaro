// models/qfn/qfn_lookup.hpp - drafts copied from the conversation's own text (--suffix-draft), as saguaro-qfn's batch loop
// has them (generate.cpp plan_slot / plan_round / learn_round, window_plan.hpp): for a chat that decodes alone, where the
// draft policy expects more of them than of the MTP's.
//
// qfn-drafts-145 (S6): the index and the policy are the runtime's shared ones (saguaro/spec/suffix_drafter.hpp,
// saguaro/spec/draft_policy.hpp - the ik2_lookup.hpp shape), not the engine's copies: one copied-text drafter for
// all families, and the engine's spec/* stays compiled for the old program only until S10.  The pick/learn logic and
// the follow logic are the engine's (window_plan.hpp's SlotText over strata::spec::SuffixDrafter), unchanged; what
// changed is the drafter under them - the shared index's LONG_ORDER table may find an older source of a quoted
// stretch the engine's trigram-only index misses (suffix_drafter_test + qfn_draft_parity_test measure what it offers;
// verification keeps the greedy output either way, so it moves speed only).
#pragma once

#include "saguaro/spec/draft_policy.hpp"
#include "saguaro/spec/suffix_drafter.hpp"
#include "saguaro_qfn/kernels/verify_kernels.hpp"   // strata::kernels::kVerifyMaxT (the header-only constant, as before)

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace saguaro::model::qfn {

class TextDrafts {
public:
    // `widest`: the tokens a window may hold.  `capacity`: the tokens one conversation's index may hold - the load's
    // max context (the conversation's text cannot pass it; the engine's SlotText ran the index at capacity 0 with
    // append() reserving as it went, the shared index grows to this ceiling instead, PLAN-ds4-elastic's shape).
    TextDrafts(int seats, int min_match, int widest, size_t capacity)
        : policy_(widest), copy_(widest - 1), text_((size_t) seats, SlotText(min_match, std::max<size_t>(capacity, 1u << 10))) {}

    int most() const { return copy_; }

    // The window's drafts: `n` MTP ones of which `sure` are to be verified, or a copy written over them.  How many there are.
    int pick(int seat, std::span<const int32_t> text, int32_t next, uint64_t request, int room, int32_t* drafts, float* prob, int n, int sure) {
        now_ = {};
        int w = std::min(sure, room);
        if (n > 0) {
            SlotText& t = text_[(size_t) seat];
            t.follow(text, next, (int64_t) request);
            int32_t copied[strata::kernels::kVerifyMaxT] = {};
            const int k = t.drafter().propose(copy_, copied);
            now_.match = t.drafter().last_match();
            if (k > 0 && copied[0] == drafts[0])   // the MTP's own first guess has to agree
                if (const auto p = policy_.choose(1 + w, k, now_.match); p.lookup) {
                    now_.copy = true;
                    w = std::min(p.t - 1, room);
                    std::copy(copied, copied + w, drafts);
                    if (prob != nullptr) std::fill(prob, prob + w, (float) policy_.lookup_rate(now_.match));
                }
        }
        now_.rows = 1 + w;
        return w;
    }

    // The window of the last pick() kept `kept` of its rows and took `ms` with the drafts after it.
    void learn(int kept, double ms) {
        if (now_.rows > 0) policy_.observe(now_.copy, now_.rows, kept - 1, now_.match, ms);
        if (now_.copy) ++windows_, taken_ += kept - 1, offered_ += now_.rows - 1;
        now_ = {};
    }
    void forget() { now_ = {}; }   // (beside a read or another chat, or it captured a graph: nothing to learn from)

    int64_t windows() const { return windows_; }
    int64_t taken() const { return taken_; }
    int64_t offered() const { return offered_; }

private:
    // window_plan.hpp's SlotText over the runtime's drafter (the follow logic verbatim; the engine's copy stays for
    // the old program until S10).
    class SlotText {
    public:
        explicit SlotText(int min_match, size_t capacity) : drafter_(min_match, 64, capacity) {}

        /// Brought up to `ids` and `next`.  `request` names the answer: within one the text only grows; a new one keeps the
        /// index when it continues the text it was made from.
        void follow(std::span<const int32_t> ids, int32_t next, int64_t request) {
            const std::vector<int32_t>& h = drafter_.history();
            const bool grows = request == request_ ? h.size() <= ids.size() + 1
                                                   : h.size() <= ids.size() && std::equal(h.begin(), h.end(), ids.begin());
            if (!grows) drafter_.reset();
            request_ = request;
            const size_t have = drafter_.size();
            if (have > ids.size()) return;
            drafter_.append(ids.data() + have, ids.size() - have);
            drafter_.append(next);
        }
        maya::spec::SuffixDrafter& drafter() { return drafter_; }

    private:
        maya::spec::SuffixDrafter drafter_;
        int64_t request_ = -1;
    };

    struct Round { int rows = 0, match = 0; bool copy = false; } now_;
    maya::spec::DraftPolicy policy_;
    int copy_;
    std::vector<SlotText> text_;
    int64_t windows_ = 0, taken_ = 0, offered_ = 0;
};

}  // namespace saguaro::model::qfn