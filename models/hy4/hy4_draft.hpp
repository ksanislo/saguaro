// models/hy4/hy4_draft.hpp - the family's MTP drafter behind the host's interface (hy4-draft-144 step 2).
//
// The engine's draft() proposes (src/hy4/hy4_model.cu: the MTP block over the conversation's bound state - hring and
// the block's rows, the conversation's parts); this is the host's contract around it:
//
//   * one proposal per row of the step, the row's own state bound first - the engine holds one conversation at a
//     time, as mm3's drafter does (models/mm3/mm3_runtime.cpp:41) and as the trunk's steps run here;
//   * the conversation's mark and tokens ride the view (StateView::mtp_done / ::text): the mark - the block's rows
//     valid up to it - from SeqView::mark (the Store keeps that through parks and saves; QFN's RoPE level rides the
//     same slot, models/qfn/qfn_host_engine.cpp), the tokens - the request's, for the catch-up rows the tail's 8 do
//     not reach;
//   * the drafts and their probabilities go out as the host's DraftOut; the host verifies, picks and keeps, and the
//     width is its own (DraftWidth) - nothing of saguaro-hy4's draft loop is here;
//   * a drafter error never ends an answer: one is said once, every request's count is zeroed and the step is made
//     without drafts, and the drafter stays off until the model is loaded again (the engine's own context-feed
//     failure - mtp_err - is sticky the same way, hy4_model.cu's draft(); mm3's drafter's shape, mm3_runtime.cpp:36).
//
// (Templates over the engine: the CPU test runs it with a made-up one.)
#pragma once

#include "hy4/hy4_run.hpp"

#include <atomic>
#include <cstdio>
#include <string>
#include <vector>

namespace saguaro::model::hy4fam {

template <class Engine>
class Hy4Drafter final : public spec::ModelDrafter {
public:
    // `most`: the drafts the engine's block is made for (draft_default(): 3, the MTP block's own count - the host
    // caps by --draft itself, host_main.cpp).  `book`: the family's drafter book (the tokens; the mark rides
    // SeqView::mark).  `dev`: the head card the drafts - and so the drafter's parts - live on.
    Hy4Drafter(Engine* engine, const ::hy4::StateShape& shape, int dev, int most, DraftBook& book)
        : engine_(engine), shape_(shape), dev_(dev), most_(most < 0 ? 0 : most), book_(book) {}

    DraftKind kind() const override { return DraftKind::mtp; }
    int max_drafts() const override { return most_; }
    int max_drafts_beside() const override { return most_; }
    // The host weighs the width itself (DraftWidth): the family's steps were not measured per width on a card.
    bool sizes_alone() const override { return false; }
    bool width_by_cost() const override { return false; }

    Status propose(std::span<const spec::DraftReq> reqs, spec::DraftOut& out) override {
        if (!engine_) return Status::fail("hy4: the drafter is not bound");
        const auto none = [&] { std::fill_n(out.n.begin(), reqs.size(), 0); };
        const auto stop = [&](const std::string& why) {
            turn_off(why);
            none();
            return Status{};
        };
        // (the engine's MTP pass failed on an earlier step: no drafts from here on, until the next load)
        if (off_.load()) return none(), Status{};
        for (size_t i = 0; i < reqs.size(); ++i) {
            out.n[i] = 0;
            const spec::DraftReq& r = reqs[i];
            const int w = std::min<int>(r.max_drafts, most_);
            if (w <= 0) continue;
            if ((size_t) w > (size_t) out.stride || (i + 1) * (size_t) out.stride > out.tokens.size() ||
                (!out.q.empty() && (i + 1) * (size_t) out.stride > out.q.size()))
                return stop("the draft output's buffers are smaller than the requests");
            if (r.row.kv.parts.size() < (size_t) parts_of(true))
                return stop("conversation " + std::to_string(r.row.conv) + " carries no drafter's parts");
            // (the drafter's parts on the head card, as the placement says)
            for (int p = kParts; p < parts_of(true); ++p)
                if (r.row.kv.parts[(size_t) p].vram.dev != dev_)
                    return stop("conversation " + std::to_string(r.row.conv) + "'s drafter's part is not on card " +
                                std::to_string(dev_));
            // (the conversation's state bound: its parts, its mark - the block's rows valid up to here - and the
            //  request's tokens, for the catch-up rows the tail's 8 do not reach)
            ::hy4::StateView v;
            std::string e;
            if (!seat_view(shape_, r.row, r.row.pos, book_.mark_of(r.row), r.text.data(), (int64_t) r.text.size(), v, e))
                return stop(e);
            if (!::hy4::state_holds(shape_, v, r.row.pos, e)) return stop("hy4: " + e);
            if (!engine_->bind_state(v, r.row.pos, e)) return stop("hy4: " + e);
            std::vector<int> drafts;
            std::vector<float> conf;
            if (!engine_->draft(r.anchor, r.row.pos, w, 0.0f, drafts, conf, e)) return stop(e);
            const int n = (int) std::min(drafts.size(), (size_t) w);
            for (int k = 0; k < n; ++k) {
                out.tokens[(size_t) i * (size_t) out.stride + (size_t) k] = drafts[(size_t) k];
                if (!out.q.empty())
                    out.q[(size_t) i * (size_t) out.stride + (size_t) k] =
                        (size_t) k < conf.size() ? conf[(size_t) k] : 1.0f;
            }
            out.n[i] = n;
            // (the mark follows the anchor: the block's rows stand valid up to pos + 1 - the Store carries it, and
            //  the book carries the request's tokens: the conversation's tokens [0, pos))
            book_.put_mark(r.row, r.row.pos + 1);
            book_.tokens_of(r.row.conv).assign(r.text.begin(), r.text.end());
        }
        return {};
    }

private:
    Status turn_off(const std::string& why) {
        if (!off_.exchange(true))
            std::fprintf(stderr, "[hy4] the drafter failed (%s): answers go on without drafts until the model is "
                                 "loaded again\n",
                         why.c_str());
        return {};
    }
    Engine* engine_;
    ::hy4::StateShape shape_;
    int dev_;
    int most_;
    DraftBook& book_;
    std::atomic<bool> off_{false};
};

}  // namespace saguaro::model::hy4fam