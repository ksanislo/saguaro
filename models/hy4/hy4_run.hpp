// models/hy4/hy4_run.hpp - the engine's calls over the conversations' parts: one row (run_row) and the step's rows
// in one window (run_rows, unit 3).  (Templates over the engine: the CPU test runs them with a made-up one.)
#pragma once

#include "hy4/hy4_spec.hpp"
#include "hy4_model.hpp"   // (::hy4::RowCall, forward_rows' shape)

#include <span>
#include <string>
#include <vector>

namespace saguaro::model::hy4fam {

// Tokens of one conversation at row.pos, the last one's logits into `logits` (null: nobody samples them).
// `logits_dev`: the window is the head GPU's memory (SAGUARO_HY4_DEV_LOGITS) - the engine's copy stays on the card.
// `stop` (the host's stop flag, unit 2): looked at before the call - between the read's chunks - and a set flag ends
// the call with nothing of it run (Status::stopped, done 0); null: never looked at (a decode row).
// A failed call leaves the conversation at row.pos: the tail stays the one before row.pos, and the rows written from
// row.pos on are written again by the next call there.  So the tail is written only once the card has finished: a tail
// ahead of the position would give the same call, made again, another n-gram history.  (The host drops a chat whose call
// failed: host_loop.cpp's fail(..., true).)
template <class Engine>
Status run_row(Engine& engine, const ::hy4::StateShape& shape, const SeqView& row, std::span<const int32_t> ids,
               float* logits, bool logits_dev = false, const std::atomic<bool>* stop = nullptr) {
    if (stop != nullptr && stop->load()) return Status{true, "", true, 0};
    if (row.kv.parts.size() != (size_t) kParts) return Status::fail("hy4: the call names no conversation memory");
    const PartRegion &lat = row.kv.parts[kLatent].vram, &pool = row.kv.parts[kPool].vram;
    const PartRegion &rings = row.kv.parts[kRings].vram, &tail = row.kv.parts[kTail].host;
    const int64_t end = row.pos + (int64_t) ids.size();
    if (lat.cells != pool.cells || end > lat.cells || tail.base == nullptr || tail.bytes < ::hy4::kStateTail * sizeof(int32_t))
        return Status::fail("hy4: positions up to " + std::to_string(end) + " do not fit the conversation's memory (" +
                            std::to_string(lat.cells) + " positions)");
    int32_t* const t = (int32_t*) tail.base;
    ::hy4::StateView v;
    v.latent = (uint8_t*) lat.base;
    v.pool = (uint8_t*) pool.base;
    v.rings = (uint8_t*) rings.base;
    v.latent_bytes = lat.bytes;
    v.pool_bytes = pool.bytes;
    v.rings_bytes = rings.bytes;
    v.tail = t;
    v.cells = lat.cells;
    std::string e;
    if (!::hy4::state_holds(shape, v, row.pos, e) || !engine.bind_state(v, row.pos, e)) return Status::fail("hy4: " + e);
    const bool ran = engine.forward(ids.data(), (int) ids.size(), row.pos, logits ? 1 : 0, logits, e, logits_dev);
    std::string se;   // (also after a failure: the host may free the memory)
    const bool settled = engine.settle(se);
    if (!ran || !settled) return Status::fail("hy4: " + (ran ? se : e));
    ::hy4::tail_put(t, row.pos, ids.data(), ids.size());
    return {};
}

// The step's rows in ONE call (unit 3, SAGUARO_HY4_ROWS=1): every conversation's token in the engine's one window
// over the conversations' memory each (forward_rows groups the rows, at most k::kMaxWin tokens a window).  `ids`
// are the rows' tokens back to back (one a row: row r's at ids[r]); `logits` the window's rows, vocab apart (row
// r's at logits + r * vocab), null: nobody samples them.  `logits_dev`: as run_row's.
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
        if (row.kv.parts.size() != (size_t) kParts) return Status::fail("hy4: the call names no conversation memory");
        const PartRegion &lat = row.kv.parts[kLatent].vram, &pool = row.kv.parts[kPool].vram;
        const PartRegion &rings = row.kv.parts[kRings].vram, &tail = row.kv.parts[kTail].host;
        const int64_t end = row.pos + 1;
        if (lat.cells != pool.cells || end > lat.cells || tail.base == nullptr ||
            tail.bytes < ::hy4::kStateTail * sizeof(int32_t))
            return Status::fail("hy4: positions up to " + std::to_string(end) + " do not fit the conversation's memory (" +
                                std::to_string(lat.cells) + " positions)");
        ::hy4::StateView v;
        v.latent = (uint8_t*) lat.base;
        v.pool = (uint8_t*) pool.base;
        v.rings = (uint8_t*) rings.base;
        v.latent_bytes = lat.bytes;
        v.pool_bytes = pool.bytes;
        v.rings_bytes = rings.bytes;
        v.tail = (const int32_t*) tail.base;
        v.cells = lat.cells;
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

// (unit 4, design 6.4) the give-way's family half over the engine: a card's ask goes to the engine's expert blocks
// (give_way_to) - only for this family's one card, and only with the switch on (SAGUARO_HY4_GIVE_WAY; off: 0, the
// defaults as before).  take_back_to is the quiet point's regrown slots (the engine takes whole blocks back, at most
// the load's count).  quiet_to is the loop's idle point: answered counts the routes of the rows fed (no drafts on
// this path, so every row fed is kept) and idle moves the experts in VRAM to what the scores call for - the only
// place it moves them, so an answer runs on one placement.  Templates over the engine: the CPU test runs them with
// a made-up one (FakeEngine).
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
