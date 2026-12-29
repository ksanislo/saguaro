// models/ik2/ik2_lookup.hpp - ik2's prompt-lookup drafter (docs/design/IK2-ON-HOST.md unit 2, step 2): the host's own
// suffix drafter (saguaro/spec/suffix_drafter.hpp - CPU, no weights, no card) behind spec::ModelDrafter, one index per
// conversation. The host's loop asks for every row of a step at once (runtime/sched's host_loop.cpp), and a row's
// DraftReq carries the conversation's tokens before its anchor (text), so each conversation's index syncs to its own
// row's text every propose() - the same shape QFN's TextDrafts has (models/qfn/qfn_lookup.hpp), over the runtime's
// SuffixDrafter rather than the engine's copy. Widths, sampling and acceptance are the host's: the proposals are
// points (the host's q of 1.0 stands), and the verify window checks every token, so a lookup can only change the
// speed, never the answer. The family never declares this kind (Caps::drafts stays free of it - model.hpp's
// DraftKind note): it wires the runtime's drafter, and kind() says lookup.
#pragma once

#include "saguaro/model/model.hpp"
#include "saguaro/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace saguaro::model::ik2 {

class LookupDrafter final : public spec::ModelDrafter {
public:
    // `most`: the most drafts one propose() offers a row - the family's verify window takes at most
    // ::ik2::host::kWindowMax tokens, so at most kWindowMax - 1 drafts (a wider step is refused by run_window).
    // `capacity`: the tokens one conversation's index may hold (the model's context, as GLM's lookup sizes its own).
    LookupDrafter(int most, size_t capacity) : most_(std::max(1, most)), cap_(std::max<size_t>(1 << 12, capacity)) {}

    DraftKind kind() const override { return DraftKind::lookup; }
    int max_drafts() const override { return most_; }

    // The host's loop thread only (the model's other calls are; ik2 keeps one lane).
    Status propose(std::span<const spec::DraftReq> reqs, spec::DraftOut& out) override {
        if (out.tokens.size() < reqs.size() * (size_t) out.stride || out.n.size() < reqs.size())
            return Status::fail("ik2: the draft output's buffers are smaller than the requests");
        for (size_t i = 0; i < reqs.size(); ++i) {
            out.n[i] = 0;
            const spec::DraftReq& q = reqs[i];
            if (q.max_drafts <= 0 || q.text.empty()) continue;   // (nothing to copy from: no match of at least min_match)
            Entry& e = entry(q.row.conv);
            // The conversation's text only grows within an answer and across its answers (the store's `fed`), so
            // sync() extends the index; a restored or rebuilt conversation that no longer matches resets it.
            e.sfx.sync(q.text.data(), q.text.size());
            e.sfx.append(q.anchor);   // (the text ends before it: the drafts are what follows the anchor)
            const int k = std::min<int>(q.max_drafts, most_);
            if (e.buf.size() < (size_t) k) e.buf.resize((size_t) k);
            const int n = e.sfx.propose(k, e.buf.data());
            for (int j = 0; j < n; ++j) out.tokens[i * (size_t) out.stride + (size_t) j] = e.buf[(size_t) j];
            out.n[i] = n;
        }
        return {};
    }

private:
    struct Entry {
        maya::spec::SuffixDrafter sfx{3, 32, 1 << 12};   // (rebuilt by entry()'s capacity below)
        std::vector<int32_t> buf;
        uint64_t seen = 0;
    };

    // The conversation's index, made at its capacity; past `kEntries` the least recently asked one goes (a rebuilt
    // index costs one sync's replay, and the answers never depend on it).
    Entry& entry(uint64_t conv) {
        auto it = entries_.find(conv);
        if (it != entries_.end()) {
            it->second.seen = ++tick_;
            return it->second;
        }
        if (entries_.size() >= kEntries) {
            auto oldest = entries_.begin();
            for (auto x = entries_.begin(); x != entries_.end(); ++x)
                if (x->second.seen < oldest->second.seen) oldest = x;
            entries_.erase(oldest);
        }
        Entry& e = entries_[conv];
        e.sfx = maya::spec::SuffixDrafter(3, 32, cap_);
        e.seen = ++tick_;
        return e;
    }

    static constexpr size_t kEntries = 64;
    int most_;
    size_t cap_ = 1 << 12;
    uint64_t tick_ = 0;
    std::unordered_map<uint64_t, Entry> entries_;
};

}  // namespace saguaro::model::ik2