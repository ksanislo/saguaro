// models/hy4/hy4_run.hpp - the engine's calls over the conversations' parts: one row (run_row), the step's rows in
// one window (run_rows, unit 3), a verify window (run_window) and the host's choice committed (keep_window, unit 6).
// (Templates over the engine: the CPU test runs them with a made-up one.)
#pragma once

#include "hy4/hy4_spec.hpp"
#include "hy4_model.hpp"   // (::hy4::RowCall, forward_rows' shape)

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace saguaro::model::hy4fam {

// One conversation's StateView for a call: the conversation's parts (as units 1 and 3 fill them) and, where the
// shape carries the drafter's state (unit 6), hring and the MTP block's rows beside them.  `end`: the last position
// the call needs, plus one (the room check).  `mark`: the drafter's mark - the MTP block's rows valid up to it
// (negative: none known; bind_state clamps it to the position it binds).  `text`/`text_n`: the conversation's
// tokens [0, text_n), host memory - the engine's catch-up rows read them where the tail's 8 do not reach (null:
// the tail's 8, as before).  The room and the layout are state_holds()'s on top of this (run_row runs it).
inline bool seat_view(const ::hy4::StateShape& shape, const SeqView& row, int64_t end, int64_t mark,
                      const int32_t* text, int64_t text_n, ::hy4::StateView& v, std::string& err) {
    if ((int) row.kv.parts.size() != parts_of(shape.draft)) {
        err = "hy4: the call names no conversation memory";
        return false;
    }
    const PartRegion &lat = row.kv.parts[kLatent].vram, &pool = row.kv.parts[kPool].vram;
    const PartRegion &rings = row.kv.parts[kRings].vram, &tail = row.kv.parts[kTail].host;
    if (lat.cells != pool.cells || end > lat.cells || tail.base == nullptr ||
        tail.bytes < ::hy4::kStateTail * sizeof(int32_t)) {
        err = "hy4: positions up to " + std::to_string(end) + " do not fit the conversation's memory (" +
              std::to_string(lat.cells) + " positions)";
        return false;
    }
    v = ::hy4::StateView{};
    v.latent = (uint8_t*) lat.base;
    v.pool = (uint8_t*) pool.base;
    v.rings = (uint8_t*) rings.base;
    v.latent_bytes = lat.bytes;
    v.pool_bytes = pool.bytes;
    v.rings_bytes = rings.bytes;
    v.tail = (const int32_t*) tail.base;
    v.cells = lat.cells;
    v.mtp_done = mark;
    v.text = text;
    v.text_n = text_n;
    if (shape.draft) {
        const PartRegion &h = row.kv.parts[(size_t) kParts + kHring].vram;
        const PartRegion &ml = row.kv.parts[(size_t) kParts + kMtpLatent].vram;
        const PartRegion &mp = row.kv.parts[(size_t) kParts + kMtpPool].vram;
        const PartRegion &mr = row.kv.parts[(size_t) kParts + kMtpRing].vram;
        v.hring = (uint8_t*) h.base;
        v.hring_bytes = h.bytes;
        v.mtp_kv = (uint8_t*) ml.base;
        v.mtp_kv_bytes = ml.bytes;
        v.mtp_pool = (uint8_t*) mp.base;
        v.mtp_pool_bytes = mp.bytes;
        v.mtp_ivg = (uint8_t*) mr.base;
        v.mtp_ivg_bytes = mr.bytes;
    }
    return true;
}

// The family's drafter book, per conversation: the tokens [0, len) - the engine's catch-up rows read them where
// the tail's 8 do not reach (the request's text at a proposal, the read's chunks and the kept cells' tokens
// after) - and, through SeqView::mark, the drafter's mark (the MTP block's rows valid up to it; the Store keeps
// that slot through parks and saves - QFN's RoPE level rides the same one, models/qfn/qfn_host_engine.cpp).  The
// host calls every model method from one thread (reads_beside() is false on this family), so the book needs no
// lock.
struct DraftBook {
    std::unordered_map<uint64_t, std::vector<int32_t>> text;

    int64_t mark_of(const SeqView& row) const { return row.mark != nullptr ? std::max<int64_t>(0, *row.mark) : 0; }
    void put_mark(const SeqView& row, int64_t m) const {
        if (row.mark != nullptr) *row.mark = (int32_t) std::min<int64_t>(m, INT32_MAX);
    }
    std::vector<int32_t>& tokens_of(uint64_t conv) { return text[(size_t) conv]; }
    const std::vector<int32_t>* find(uint64_t conv) const {
        auto it = text.find((size_t) conv);
        return it == text.end() ? nullptr : &it->second;
    }
};

// What decode() ran for a step, for keep() to commit: the rows (their SeqViews - the Store's records' marks among
// them), the window's tokens row major (rows x width) and the width.
struct WindowLog {
    std::vector<SeqView> rows;
    std::vector<int32_t> tokens;
    int width = 1;
};

// Tokens of one conversation at row.pos, the last one's logits into `logits` (null: nobody samples them).
// `logits_dev`: the window is the head GPU's memory (SAGUARO_HY4_DEV_LOGITS) - the engine's copy stays on the card.
// `stop` (the host's stop flag, unit 2): looked at before the call - between the read's chunks - and a set flag ends
// the call with nothing of it run (Status::stopped, done 0); null: never looked at (a decode row).
// (unit 6) `text`/`text_n`: the conversation's tokens (the book's - the engine's catch-up rows read them where the
// tail's 8 do not reach); `mark`: the drafter's mark (the block's rows valid up to it).  Null/negative: the tail's
// 8 and none, as before.
// A failed call leaves the conversation at row.pos: the tail stays the one before row.pos, and the rows written from
// row.pos on are written again by the next call there.  So the tail is written only once the card has finished: a tail
// ahead of the position would give the same call, made again, another n-gram history.  (The host drops a chat whose call
// failed: host_loop.cpp's fail(..., true).)
template <class Engine>
Status run_row(Engine& engine, const ::hy4::StateShape& shape, const SeqView& row, std::span<const int32_t> ids,
               float* logits, bool logits_dev = false, const std::atomic<bool>* stop = nullptr,
               const int32_t* text = nullptr, int64_t text_n = 0, int64_t mark = -1) {
    if (stop != nullptr && stop->load()) return Status{true, "", true, 0};
    const int64_t end = row.pos + (int64_t) ids.size();
    ::hy4::StateView v;
    std::string e;
    if (!seat_view(shape, row, end, mark, text, text_n, v, e)) return Status::fail("hy4: " + e);
    if (!::hy4::state_holds(shape, v, row.pos, e)) return Status::fail("hy4: " + e);
    if (!engine.bind_state(v, row.pos, e)) return Status::fail("hy4: " + e);
    const bool ran = engine.forward(ids.data(), (int) ids.size(), row.pos, logits ? 1 : 0, logits, e, logits_dev);
    std::string se;   // (also after a failure: the host may free the memory)
    const bool settled = engine.settle(se);
    if (!ran || !settled) return Status::fail("hy4: " + (ran ? se : e));
    ::hy4::tail_put((int32_t*) row.kv.parts[kTail].host.base, row.pos, ids.data(), ids.size());
    return {};
}

// The step's rows in ONE call (unit 3, SAGUARO_HY4_ROWS=1): every conversation's token in the engine's one window
// over the conversations' memory each (forward_rows groups the rows, at most k::kMaxWin tokens a window).  `ids`
// are the rows' tokens back to back (one a row: row r's at ids[r]); `logits` the window's rows, vocab apart (row
// r's at logits + r * vocab), null: nobody samples them.  `logits_dev`: as run_row's.
// The no-drafter path (unit 6): the engine's forward_rows refuses where the drafter's hring is bound - the
// batched window's store would write several conversations' states into one ring - and the family runs the step's
// rows one after the other there (Hy4Family::decode).
// The failure rule is run_row's: a failed call leaves every conversation at its row.pos - the tails stay the ones
// before them, written only once the card has finished.
template <class Engine>
Status run_rows(Engine& engine, const ::hy4::StateShape& shape, std::span<const SeqView> rows,
                std::span<const int32_t> ids, float* logits, bool logits_dev = false) {
    if (rows.empty()) return Status::fail("hy4: a step without rows");
    if (ids.size() < rows.size()) return Status::fail("hy4: a step without tokens");
    std::vector<::hy4::StateView> states;
    std::vector<::hy4::RowCall> calls;
    states.reserve(rows.size());
    calls.reserve(rows.size());
    std::string e;
    for (size_t r = 0; r < rows.size(); ++r) {
        const SeqView& row = rows[r];
        ::hy4::StateView v;
        if (!seat_view(shape, row, row.pos + 1, -1, nullptr, 0, v, e)) return Status::fail("hy4: " + e);
        if (!::hy4::state_holds(shape, v, row.pos, e)) return Status::fail("hy4: " + e);
        states.push_back(v);
        ::hy4::RowCall rc;
        rc.state = &states.back();
        rc.pos = row.pos;
        rc.n = 1;
        calls.push_back(rc);
    }
    const bool ran = engine.forward_rows(calls, ids.data(), (int) rows.size(), logits, logits_dev, e);
    std::string se;   // (also after a failure: the host may free the memory)
    const bool settled = engine.settle(se);
    if (!ran || !settled) return Status::fail("hy4: " + (ran ? se : e));
    for (size_t r = 0; r < rows.size(); ++r)
        ::hy4::tail_put((int32_t*) rows[r].kv.parts[kTail].host.base, rows[r].pos, ids.data() + r, 1);
    return {};
}

// (unit 6) A verify window: the row's W tokens at row.pos (cell 0 the anchor, cells 1 .. the drafts), every cell's
// logits into `logits` (null: nobody samples them) - the host picks and keeps.  Nothing of the window is committed
// here: the tail and the drafter's mark follow the choice at keep() (keep_window), and the rows written from row.pos
// on are written again by the next call there (the engine's contract - the rejected cells' rows stay the drafts' own
// until then, hy4_model.cu's draft()).  `text`/`text_n` and `mark`: as run_row's.
template <class Engine>
Status run_window(Engine& engine, const ::hy4::StateShape& shape, const SeqView& row, std::span<const int32_t> ids,
                  float* logits, bool logits_dev = false, const int32_t* text = nullptr, int64_t text_n = 0,
                  int64_t mark = -1) {
    if (ids.empty()) return Status::fail("hy4: a step without tokens");
    const int64_t end = row.pos + (int64_t) ids.size();
    ::hy4::StateView v;
    std::string e;
    if (!seat_view(shape, row, end, mark, text, text_n, v, e)) return Status::fail("hy4: " + e);
    if (!::hy4::state_holds(shape, v, row.pos, e)) return Status::fail("hy4: " + e);
    if (!engine.bind_state(v, row.pos, e)) return Status::fail("hy4: " + e);
    const bool ran = engine.forward(ids.data(), (int) ids.size(), row.pos, logits ? (int) ids.size() : 0, logits, e,
                                    logits_dev);
    std::string se;   // (also after a failure: the host may free the memory)
    const bool settled = engine.settle(se);
    if (!ran || !settled) return Status::fail("hy4: " + (ran ? se : e));
    return {};
}

// (unit 6) The host has chosen: each row of the step keeps `cells` of its width (1 .. the width, in the step's
// order - log's rows).  The kept cells' tokens go into the conversation's tail (the Engram's n-gram history - the
// next call reads it) and into the book, and the MTP block's rows follow to the kept end: the conversation is bound
// at its new end (its tokens - the book's, complete to there - and its mark) and Model::mtp_catch_up re-derives the
// gap's rows from the trunk's states and the kept tokens, so the mark the Store carries says exactly what the block's
// rows hold (the rejected cells' rows stay past it - rewritten before any pass reads them, draft()'s contract).  The
// card is settled before returning: the host moves the memory after it.  A row whose commit fails ends the call there
// (the host drops that row; the rows before it stand).
template <class Engine>
Status keep_window(Engine& engine, const ::hy4::StateShape& shape, const WindowLog& log,
                   std::span<const int> cells, DraftBook& book, std::string& err) {
    if (cells.size() != log.rows.size()) {
        err = "hy4: keep() with fewer rows than the step ran";
        return Status::fail(err);
    }
    const int W = log.width;
    for (size_t r = 0; r < cells.size(); ++r) {
        const SeqView& row = log.rows[r];
        const int n = cells[r];
        if (n < 1 || n > W) {
            err = "hy4: keep() with a row of " + std::to_string(n) + " cells (the step ran width " +
                  std::to_string(W) + ")";
            return Status::fail(err);
        }
        const int64_t end = row.pos + n;
        const int32_t* const win = log.tokens.data() + r * (size_t) W;
        // (the kept cells' tokens into the book: the conversation's tokens stand complete to the kept end)
        std::vector<int32_t>& t = book.tokens_of(row.conv);
        t.insert(t.end(), win, win + n);
        // (the tail: the kept cells' tokens - the history the calls that follow read)
        ::hy4::tail_put((int32_t*) row.kv.parts[kTail].host.base, row.pos, win, (size_t) n);
        // (the block's rows to the kept end: bound at it, the gap re-derived from the trunk's states and these tokens)
        ::hy4::StateView v;
        if (!seat_view(shape, row, end, book.mark_of(row), t.data(), (int64_t) t.size(), v, err))
            return Status::fail("hy4: " + err);
        if (!engine.bind_state(v, end, err)) return Status::fail("hy4: " + err);
        if (!engine.mtp_catch_up(end, err)) return Status::fail("hy4: " + err);
        book.put_mark(row, end);
    }
    std::string se;
    if (!engine.settle(se)) {
        err = se;
        return Status::fail("hy4: " + err);
    }
    return {};
}

// (unit 4, design 6.4) the give-way's family half over the engine: a card's ask goes to the engine's expert blocks
// (give_way_to) - only for this family's one card, and only with the switch on (SAGUARO_HY4_GIVE_WAY; off: 0, the
// defaults as before).  take_back_to is the quiet point's regrown slots (the engine takes whole blocks back, at most
// the load's count).  quiet_to is the loop's idle point: answered counts the routes of the rows fed (the drafts'
// rejected rows are never fed, so every row fed is kept, with drafting on or off) and idle moves the experts in VRAM
// to what the scores call for - the only place it moves them, so an answer runs on one placement.  Templates over
// the engine: the CPU test runs them with a made-up one (FakeEngine).
template <class Engine>
uint64_t give_way_to(Engine& engine, int card, int dev, uint64_t bytes, bool on) {
    if (!on || dev != card) return 0;
    return engine.give_vram(dev, bytes);
}

template <class Engine>
uint64_t take_back_to(Engine& engine, int card, int dev, uint64_t bytes, bool on) {
    if (!on || dev != card) return 0;
    return engine.take_vram(dev, bytes);
}

template <class Engine>
void quiet_to(Engine& engine) {
    engine.answered(-1);
    engine.idle();
}

}  // namespace saguaro::model::hy4fam