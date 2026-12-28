// models/ling/ling_draft.hpp - the family's MTP drafter behind the host's interface (ling-draft-144 step 3;
// ling-batch-144 step 2: the step's rows' drafts in one call).
//
// The engine's mtp_draft_rows() proposes (src/ling/ling_model.cu): a row's own MTP state and book bound for its
// turn within the call, the catch-up over the ring and the draft loop mtp_draft()'s own - the shared step's draft
// phase through the same path as its verify step (one engine call for the step's rows).  This is the host's
// contract around it:
//
//   * one proposal per row of the step, the whole step's rows asked at once - the engine holds every row's state
//     for the call, as the trunk's shared step does (the family's rows used to run one after another here);
//   * the drafts and their probabilities go out as the host's DraftOut; the host verifies, picks and keeps, and
//     the width is its own (DraftWidth) - nothing of saguaro-ling's draft loop is here;
//   * a call that cannot run at all refuses the step's drafts (every row goes on without them); a row that
//     drafts nothing (no room, a past position) gets n = 0 and the answer goes on without it (the engine's own
//     per-row rule).  Only a drafter that cannot run at all fails the call.
#pragma once

#include "saguaro/model/model.hpp"

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace saguaro::model::ling {

// What the drafter asks of the engine, the step's rows at once (ling-batch-144 step 2).  `reqs` the host's
// requests (each row's state's parts, the anchor and the most drafts); `max` the ceiling this drafter offers.
// The answer, per row in `reqs`' order: the drafts and each one's draft probability, or false with the reason
// for the whole call (that step's rows then go on without drafts; the answer does not end).
using DraftRows = std::function<bool(std::span<const spec::DraftReq> reqs, int max,
                                     std::vector<std::vector<int>>& tokens, std::vector<std::vector<float>>& q,
                                     std::string& err)>;

class LingDrafter final : public spec::ModelDrafter {
public:
    // `most`: the ceiling the family's engine offers (kWindow - 1: a step of at most kWindow tokens a row).
    explicit LingDrafter(DraftRows rows, int most) : rows_(std::move(rows)), most_(most < 0 ? 0 : most) {}

    DraftKind kind() const override { return DraftKind::mtp; }
    int max_drafts() const override { return most_; }
    int max_drafts_beside() const override { return most_; }
    // The host weighs the width itself (DraftWidth): the family's steps were not measured per width.
    bool sizes_alone() const override { return false; }
    bool width_by_cost() const override { return false; }

    Status propose(std::span<const spec::DraftReq> reqs, spec::DraftOut& out) override {
        if (!rows_) return Status::fail("ling: the drafter is not bound");
        if (most_ <= 0) return Status::fail("ling: the drafter has no drafts to offer");
        const int stride = out.stride > 0 ? out.stride : most_;
        std::vector<std::vector<int>> tokens(reqs.size());
        std::vector<std::vector<float>> q(reqs.size());
        std::string err;
        // (the whole step's rows at once - one engine call, as the verify step is one)
        const bool ok = !reqs.empty() && rows_(reqs, most_, tokens, q, err);
        if (!ok) {   // (this step's rows go on without drafts; the answer does not end)
            if (!err.empty())
                std::fprintf(stderr, "[ling] the drafter refused a proposal (%s) - these chats go on without drafts\n",
                             err.c_str());
            for (size_t i = 0; i < reqs.size(); ++i) out.n[(size_t) i] = 0;
            return {};
        }
        for (size_t i = 0; i < reqs.size(); ++i) {
            const int max = std::min(reqs[(size_t) i].max_drafts, most_);
            const int n = max > 0 ? (int) std::min(tokens[(size_t) i].size(), (size_t) std::min(max, stride)) : 0;
            for (int k = 0; k < n; ++k) {
                out.tokens[(size_t) i * (size_t) stride + (size_t) k] = tokens[(size_t) i][(size_t) k];
                out.q[(size_t) i * (size_t) stride + (size_t) k] =
                    (size_t) k < q[(size_t) i].size() ? q[(size_t) i][(size_t) k] : 1.0f;
            }
            out.n[(size_t) i] = n;
        }
        return {};
    }

private:
    DraftRows rows_;
    int most_ = 0;
};

}  // namespace saguaro::model::ling