// models/ling/ling_draft.hpp - the family's MTP drafter behind the host's interface (ling-draft-144 step 3).
//
// The engine's mtp_draft() proposes (src/ling/ling_model.cu); this is the host's contract around it:
//
//   * one proposal per row of the step, the row's own state and its own drafter book bound first - the engine holds
//     one conversation at a time, as it does for the trunk's steps (the family's rows run one after another);
//   * the drafts and their probabilities go out as the host's DraftOut; the host verifies, picks and keeps, and the
//     width is its own (DraftWidth) - nothing of saguaro-ling's draft loop is here;
//   * a row that fails gets no drafts and the answer goes on without them (the host's own words: "the drafter
//     refused this step - decoding without drafts", runtime/sched/src/host_loop.cpp).  Only a drafter that cannot
//     run at all fails the call.
#pragma once

#include "saguaro/model/model.hpp"

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace saguaro::model::ling {

// What the drafter asks of the engine, one row at a time.  `row` is the host's request (its state's parts, the
// anchor and the most drafts); `max` the ceiling this drafter offers.  The answer: the drafts and each one's draft
// probability, or false with the reason (that row then drafts nothing).
using DraftRow = std::function<bool(const spec::DraftReq& row, int max, std::vector<int>& tokens, std::vector<float>& q,
                                    std::string& err)>;

class LingDrafter final : public spec::ModelDrafter {
public:
    // `most`: the ceiling the family's engine offers (kWindow - 1: a step of at most kWindow tokens a row).
    explicit LingDrafter(DraftRow row, int most) : row_(std::move(row)), most_(most < 0 ? 0 : most) {}

    DraftKind kind() const override { return DraftKind::mtp; }
    int max_drafts() const override { return most_; }
    int max_drafts_beside() const override { return most_; }
    // The host weighs the width itself (DraftWidth): the family's steps were not measured per width.
    bool sizes_alone() const override { return false; }
    bool width_by_cost() const override { return false; }

    Status propose(std::span<const spec::DraftReq> reqs, spec::DraftOut& out) override {
        if (!row_) return Status::fail("ling: the drafter is not bound");
        if (most_ <= 0) return Status::fail("ling: the drafter has no drafts to offer");
        const int stride = out.stride > 0 ? out.stride : most_;
        for (size_t i = 0; i < reqs.size(); ++i) {
            const spec::DraftReq& r = reqs[i];
            std::vector<int> tokens;
            std::vector<float> q;
            std::string err;
            const int max = std::min(r.max_drafts, most_);
            const bool ok = max > 0 && row_(r, max, tokens, q, err);
            if (!ok) {   // (this row goes on without drafts; the answer does not end)
                if (!err.empty())
                    std::fprintf(stderr, "[ling] the drafter refused a proposal (%s) - this chat goes on without drafts\n",
                                 err.c_str());
                out.n[(size_t) i] = 0;
                continue;
            }
            const int n = (int) std::min(tokens.size(), (size_t) std::min(max, stride));
            for (int k = 0; k < n; ++k) {
                out.tokens[(size_t) i * (size_t) stride + (size_t) k] = tokens[(size_t) k];
                out.q[(size_t) i * (size_t) stride + (size_t) k] = (size_t) k < q.size() ? q[(size_t) k] : 1.0f;
            }
            out.n[(size_t) i] = n;
        }
        return {};
    }

private:
    DraftRow row_;
    int most_ = 0;
};

}  // namespace saguaro::model::ling
