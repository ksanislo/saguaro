// models/ling/ling_rows.hpp - the rules of a step's rows sharing one forward (ling-batch-144 step 1).
//
// The host sends one step over the decoding chats (runtime/sched's HostLoop: R rows x W cells, one lane).  The
// family runs it in one forward - the engine's host_bind_rows / step_rows (src/ling/ling_model.cu): every row's
// attention on its own state, every layer's expert work grouped over all the rows' tokens - when every row can
// share the call:
//
//   * one rope level: the engine's rope level is one a call (host_bind_rows refuses a turning row), so a row at
//     another level than the call's, a row the call would turn (crossing the trained context), or a row that
//     failed while its rows moved (kMixed) keeps the step to the single-row path - a row at a time, as before;
//   * the room: every row's positions inside the context its state holds, and the state standing where the host
//     says (bind_row's checks, per row - the family runs those where it gathers the rows' states).
//
// This header is those rules and the sentinels a shared step's rows carry while the call runs, where a card is
// not needed to read them - as ling_window.hpp is the window's.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace saguaro::model::ling {

// One row's place in a step, as the family reads it before the call.
struct StepRow {
    uint64_t conv = 0;
    int64_t pos = 0;     // the row's first position
    int64_t end = 0;     // pos + the call's cells
    int level = 0;       // its stored rows' rope level (0 plain, 1 YaRN)
    bool turns = false;  // the call would turn its stored rows (crossing the trained context)
    int64_t ctx = 0;     // the context the row's state holds (its room)
};

// A step shares one forward when every row's positions are inside its room, no row turns its stored rows and
// every row stands at the one level the call runs at.  False: the step runs a row at a time (the single-row
// path), each at its own level - the engine's rope level is one a call, and a turning row's stored rows move
// under it.
inline bool step_shares(std::span<const StepRow> rows) {
    if (rows.empty()) return false;
    const int level = rows.front().level;
    for (const StepRow& r : rows) {
        if (r.level != level || r.turns) return false;
        if (r.pos < 0 || r.end < r.pos || r.end > r.ctx) return false;
    }
    return true;
}

// The state's position unknown: what a row's meta.len stands at while a call over it runs (bind_row's sentinel,
// per row here).
inline constexpr int64_t kUnknownLen = -1;

// The sentinels a shared step's rows carry while the call runs: every row's state position unknown
// (meta.len = kUnknownLen) until the call is done, the old values remembered for the put-back.  `lens` the
// rows' state positions (the family's metas, by index).  The rules:
//
//   * mark(): every row's position goes unknown, the old remembered - a call that reads a row's position while
//     it runs reads the sentinel and refuses (bind_row's own words: only a call at 0 is taken);
//   * put_back(): a call that failed before anything ran - every row's old value goes back, and the rows stand
//     where they stood;
//   * done(): the call is done - a row's position moves on by what it did (the step's cells; a stopped call's
//     fewer, whose tokens stand);
//   * a call that ran and failed leaves the marks standing: the recurrent state is unusable past a half-run
//     call, and only a call at 0 is taken then - as a single row's failed call leaves it (ling_host.cu's run).
class SharedStepMarks {
public:
    explicit SharedStepMarks(int rows) : old_((size_t) std::max(0, rows), kUnknownLen) {}

    void mark(std::span<int64_t*> lens) {
        lens_.assign(lens.begin(), lens.end());
        // the old VALUE of each row's position, aligned with lens_ (a null row keeps no old value to put back)
        old_.clear();
        old_.reserve(lens_.size());
        for (int64_t* p : lens_)
            old_.push_back(p != nullptr ? *p : kUnknownLen);
        for (int64_t* p : lens_)
            if (p != nullptr) *p = kUnknownLen;
        marked_ = true;
    }

    void put_back() const {
        if (!marked_) return;
        for (size_t i = 0; i < lens_.size(); ++i)
            if (lens_[i] != nullptr) *lens_[i] = old_[i];
    }

    void done(std::span<const int64_t> pos, int64_t did) const {
        for (size_t i = 0; i < lens_.size() && i < pos.size(); ++i)
            if (lens_[i] != nullptr) *lens_[i] = pos[i] + did;
    }

    bool marked() const { return marked_; }

private:
    std::vector<int64_t*> lens_;
    std::vector<int64_t> old_;
    bool marked_ = false;
};

}  // namespace saguaro::model::ling