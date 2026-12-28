// models/mm3/mm3_stages.hpp - (mm3-stages-144 unit 6) the host's lanes and a read beside the steps, over the engine's
// pipeline.  docs/design/MM3-ON-HOST.md's unit 6: lanes() / begin() / finish() over the engine's pipe_tick, and a read
// beside the steps (reads_beside, read_begin / read_landed / read_finish).
//
// The engine's pipeline (src/mm3's pipe_tick / pipe_take / pipe_busy / pipe_drop, mm3_model.cu) takes a GROUP of rows -
// one token each - into its first GPU, and every group in flight runs one stage per tick; a group takes pipe_stages()
// ticks and its logits [rows][vocab] come out through pipe_take, oldest first, with its tag.  The host's lanes
// (Model::lanes / begin / landed / finish) map onto that: a lane is a group, begin() ticks its rows in, landed() and
// finish() tick the pipe on until the group's logits are out.  A read beside the steps and a drafted step (width > 1 -
// the pipe takes one token a row, so it cannot carry a verify window) go through the engine's forward(), which the
// engine only serves with the pipe empty (mm3_model.cu's forward_rows refusal, "groups in the pipeline"): so each of
// them drains the pipe first.  A sequence is in one group at most (the engine's own check), so the drive hands out the
// engine's sequences as slots and gives them back when the group leaves the pipe.
//
// Plain data and std::function - no engine, no CUDA, no Model include: the CPU test (tests/mm3_stages_test.cpp) drives
// it over a fake pipe, and the seat (mm3_runtime.cpp) wires the engine's calls and keeps the step's and the read's own
// data.  The shape follows models/qfn/qfn_step.cpp's StepPipe (the plan's reference) and models/nemochonk's nc_lanes.hpp
// (a failure stays with the lane it happened in), cut to this engine's synchronous pipe_tick.
//
// ONE THREAD: the engine is driven by one thread today (mm3-joined-144's engine_threads_case) and the drafter's taps
// rely on it, so every call here runs on the host loop's thread - the drive holds no locks, and the seat's callbacks
// (which reach the engine) must stay on that thread too.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace saguaro::model::mm3 {

// One step's rows as the drive sees them (the seat fills it from the host's Step).  Row r's first token is
// tokens[r * width] at position pos[r] of the conversation conv[r]; width 1 is the pipe's shape (one token a row),
// width > 1 a drafted step's - the drive runs those through the seat's run_alone(), the engine's forward with the pipe
// empty, because the pipe takes one token a row and cannot carry a verify window.
struct StageStep {
    std::span<const int32_t> tokens;   // [rows x width], row major
    std::span<const int64_t> pos;      // [rows]: each row's first position
    std::span<const uint64_t> conv;    // [rows]: the conversations, for settle()
    int width = 1;
};

// What the drive asks of the engine and of the seat.  Every callback runs on the caller's thread, between the drive's
// own bookkeeping; false + a bare err (no "mm3: " prefix - the seat adds it) is a failure the drive carries to the
// lanes (or the read) it serves.  The seat keeps the step's and the read's own data, stashed before begin() /
// read_begin(), so the engine-facing callbacks reach it without the drive carrying the host's types.
struct StagesOps {
    // (the engine's pipe - src/mm3's Model)
    std::function<int()> stages;   // pipe_stages(): 1 - no pipeline here, every step runs alone
    std::function<int()> seqs;     // the engine's sequences: the slot pool's size
    std::function<int()> vocab;    // the vocabulary: a finished group's logits are [rows][vocab]
    std::function<int()> busy;     // pipe_busy(): the groups in flight
    std::function<bool(const int* ids, const int* seq, const int* pos, int rows, int tag, std::string& err)> tick;
    std::function<bool(int& tag, std::vector<float>& logits)> take;   // pipe_take: a finished group's logits
    std::function<void()> drop;                                       // pipe_drop: forget the groups (after a failure)
    // (the seat - the drive holds no state but the slots and the tags)
    std::function<bool(int slot, int row, std::string& err)> seat;    // the step's row `row`'s state into engine sequence `slot`
    std::function<bool(int lane, const float* logits, int rows, std::string& err)> store;   // a finished group's logits into its lane's window
    std::function<bool(int lane, const int* slots, std::string& err)> run_alone;            // the stashed step, synchronously, the pipe empty
    std::function<bool(std::string& err)> run_read;                   // the stashed read, synchronously, the pipe empty
};

// The steps under way, one a lane: a failure stays with the lane it happened in (nc_lanes.hpp's rule).  A lane is
// begun (its rows ticked in) until it lands - its group's logits stored, or the reason it did not - and finish() frees
// it again, whatever happened.  A read holds one slot beside the lanes; a drafted step or a read drains the pipe first.
class StagesDrive {
public:
    // Wire the engine's and the seat's calls; the lane count is the engine's stage count (at least 1).  Call once, at
    // the load, before any begin().
    void wire(StagesOps ops) {
        ops_ = std::move(ops);
        const int n = std::max(1, ops_.stages ? ops_.stages() : 1);
        lanes_.assign((size_t) n, Lane{});
        read_slot_ = -1;
        next_tag_ = 0;
    }

    int lanes() const { return (int) lanes_.size(); }
    bool piped() const { return ops_.stages != nullptr && ops_.stages() >= 2; }

    // Model::begin / landed / finish.  begin() ticks the step's rows in (the pipe's path, width 1) or runs it through
    // the seat's run_alone() (a drafted step, or no pipeline here) with the pipe drained; landed() ticks the pipe on
    // and says whether the lane is done; finish() ticks on until the lane is done and frees it, returning the reason
    // it failed (empty: it landed).  A lane begun while another is under way is fine - that is the pipeline.
    bool begin(int lane, const StageStep& s, std::string& err);
    bool landed(int lane);
    bool finish(int lane, std::string& why);

    // A read beside the steps: read_begin() takes a slot (the seat seats the row into it), read_landed() drains the
    // pipe and runs the read through the seat's run_read() - the read is a whole chunk, so one call lands it whatever
    // the status - and read_release() frees the slot.  The read's own status is the seat's (read_finish returns it).
    bool read_begin(int& slot, std::string& err);
    bool read_landed();
    void read_release() { read_slot_ = -1; }
    bool read_open() const { return read_slot_ >= 0; }
    int read_slot() const { return read_slot_; }

    // The pipe empty - every group's logits stored - so the engine's forward() (the seat's run_alone / run_read) is
    // served.  false: a tick failed, the pipe is dropped and every lane under way is done with the reason.
    bool drain();
    // Every lane holding `conv` is done (its K/V writes complete), so the host may move, copy or free the
    // conversation's state.  The pipe is ticked on until then; a failure ends the lanes, which is the host's to carry.
    bool settle_conv(uint64_t conv);

private:
    struct Lane {
        int tag = -1;
        bool in_use = false;   // begun, not finished
        bool done = true;      // its logits stored, or the reason it failed (why)
        bool alone = false;    // ran through run_alone (no group in the pipe)
        std::string why;
        std::vector<int> slots;        // the engine's sequences it holds (empty once landed or alone)
        std::vector<uint64_t> conv;    // the conversations it serves, for settle_conv()
    };

    bool pump();                                   // one tick: every group in flight runs a stage, finished ones store
    void wreck(const std::string& why);            // the pipe dropped, every lane under way done with the reason
    bool alloc(std::vector<int>& out, std::string& err);   // free sequences for `out.size()` rows
    int alloc_tag();                               // a tag no lane under way holds
    static void release(Lane& L) { L.slots.clear(), L.tag = -1; }
    static void idle(Lane& L) { release(L), L.in_use = false, L.done = true, L.alone = false, L.conv.clear(), L.why.clear(); }

    StagesOps ops_;
    std::vector<Lane> lanes_;
    int read_slot_ = -1;
    int next_tag_ = 0;
};

inline bool StagesDrive::begin(int lane, const StageStep& s, std::string& err) {
    if (lane < 0 || lane >= (int) lanes_.size()) {
        err = "no such lane (" + std::to_string(lane) + ")";
        return false;
    }
    Lane& L = lanes_[(size_t) lane];
    if (L.in_use) {
        err = "lane " + std::to_string(lane) + " is still at work";
        return false;
    }
    const int rows = (int) s.pos.size();
    if (rows < 1) {
        err = "a step of no rows";
        return false;
    }
    if (s.width < 1) {
        err = "a step of width " + std::to_string(s.width);
        return false;
    }
    if (s.tokens.size() != (size_t) rows * (size_t) s.width) {
        err = "a step's tokens do not match its rows and width";
        return false;
    }
    if (s.conv.size() != (size_t) rows) {
        err = "a step's conversations do not match its rows";
        return false;
    }
    // (a drafted step - width > 1 - or no pipeline here: the alone path, the engine's forward with the pipe empty.  The
    //  groups under way land first - their logits are the host's to pick - and a failure drops the pipe, which the
    //  alone path's own call then says whether the engine serves.)
    if (s.width > 1 || !piped()) {
        std::vector<int> slots((size_t) rows);
        if (!alloc(slots, err)) return false;
        (void) drain();
        if (!ops_.run_alone(lane, slots.data(), err)) return false;   // (the lane was never begun: clean as it stood)
        // (the alone step ran already: the lane is done at once, holding no sequence - the slots are given back)
        L.in_use = true, L.done = true, L.alone = true, L.why.clear();
        L.conv.assign(s.conv.begin(), s.conv.end());
        return true;
    }
    // (the pipeline's path: width 1, one token a row.  The row's state seated before the tick, so a refusal leaves
    //  nothing under way; a tick failure mid-pipe leaves the group in the engine's pipe, so it wrecks them all.)
    std::vector<int> ids((size_t) rows), pos((size_t) rows);
    for (int r = 0; r < rows; ++r) {
        ids[(size_t) r] = s.tokens[(size_t) r];   // (width 1: row r's token is tokens[r])
        pos[(size_t) r] = (int) s.pos[(size_t) r];
    }
    std::vector<int> slots((size_t) rows);
    if (!alloc(slots, err)) return false;
    L.in_use = true, L.done = false, L.alone = false, L.why.clear();
    L.tag = alloc_tag(), L.slots = slots, L.conv.assign(s.conv.begin(), s.conv.end());
    for (int r = 0; r < rows; ++r) {
        std::string serr;
        if (!ops_.seat(slots[(size_t) r], r, serr)) {
            err = serr;
            idle(L);
            return false;
        }
    }
    std::string terr;
    if (!ops_.tick(ids.data(), slots.data(), pos.data(), rows, L.tag, terr)) {
        err = terr;
        wreck(terr);   // (the group may be in the engine's pipe: drop it, and every lane under way is done with why)
        idle(L);
        return false;
    }
    return true;
}

inline bool StagesDrive::landed(int lane) {
    if (lane < 0 || lane >= (int) lanes_.size()) return true;
    Lane& L = lanes_[(size_t) lane];
    if (!L.in_use) return L.done;   // (nothing under way: nothing to wait for)
    (void) pump();   // (one tick: every group in flight runs a stage; a failure wrecks them, done with the reason)
    return L.done;
}

inline bool StagesDrive::finish(int lane, std::string& why) {
    if (lane < 0 || lane >= (int) lanes_.size()) {
        why = "no such lane (" + std::to_string(lane) + ")";
        return false;
    }
    Lane& L = lanes_[(size_t) lane];
    if (!L.in_use) {
        why = "lane " + std::to_string(lane) + " has nothing under way";
        return false;
    }
    while (!L.done && !pump()) { }   // (pump false: wrecked - every lane under way is done with the reason)
    why = L.why;
    idle(L);
    return why.empty();
}

inline bool StagesDrive::read_begin(int& slot, std::string& err) {
    if (read_slot_ >= 0) {
        err = "a read is already under way";
        return false;
    }
    std::vector<int> one(1);
    if (!alloc(one, err)) return false;
    read_slot_ = one[0];
    slot = read_slot_;
    return true;
}

inline bool StagesDrive::read_landed() {
    if (read_slot_ < 0) return true;   // (nothing to land)
    (void) drain();   // (the read's forward takes the pipe empty; a failure drops it - the read's own call says whether the engine serves)
    std::string err;
    (void) ops_.run_read(err);   // (the seat runs the chunk and keeps the status for read_finish)
    return true;   // (the read is a whole chunk: one call lands it, whatever the status)
}

inline bool StagesDrive::drain() {
    while (ops_.busy() > 0) {
        if (!pump()) return false;   // (a tick failed: the pipe dropped, every lane under way done with the reason)
    }
    return true;
}

inline bool StagesDrive::settle_conv(uint64_t conv) {
    for (;;) {
        bool any = false;
        for (const Lane& L : lanes_)
            if (L.in_use && !L.done && std::find(L.conv.begin(), L.conv.end(), conv) != L.conv.end()) {
                any = true;
                break;
            }
        if (!any) return true;
        if (!pump()) return true;   // (wrecked: every lane under way is done with the reason - the host ends them)
    }
}

inline bool StagesDrive::pump() {
    if (!piped()) return true;
    std::string err;
    if (!ops_.tick(nullptr, nullptr, nullptr, 0, 0, err)) {
        wreck(err);
        return false;
    }
    int tag = -1;
    std::vector<float> lg;
    while (ops_.take(tag, lg)) {
        int at = -1;
        for (size_t i = 0; i < lanes_.size(); ++i)
            if (lanes_[i].in_use && !lanes_[i].done && lanes_[i].tag == tag) {
                at = (int) i;
                break;
            }
        if (at < 0) {
            wreck("a finished group has no lane waiting");
            return false;
        }
        Lane& L = lanes_[(size_t) at];
        std::string serr;
        const int v = ops_.vocab();
        const int rows = v > 0 ? (int) (lg.size() / (size_t) v) : (int) lg.size();
        if (!ops_.store(at, lg.data(), rows, serr)) {
            wreck(serr);
            return false;
        }
        L.done = true;
        release(L);   // (the group left the pipe: its K/V writes are done, its sequences are free)
    }
    return true;
}

inline void StagesDrive::wreck(const std::string& why) {
    ops_.drop();
    for (Lane& L : lanes_)
        if (L.in_use && !L.done) {
            L.done = true, L.why = why;
            release(L);
        }
}

inline bool StagesDrive::alloc(std::vector<int>& out, std::string& err) {
    const int n = (int) out.size();
    const int seqs = std::max(0, ops_.seqs());
    std::vector<char> used((size_t) seqs, 0);
    for (const Lane& L : lanes_)
        if (L.in_use)
            for (int s : L.slots)
                if (s >= 0 && s < seqs) used[(size_t) s] = 1;
    if (read_slot_ >= 0 && read_slot_ < seqs) used[(size_t) read_slot_] = 1;
    int taken = 0;
    for (int s = 0; s < seqs && taken < n; ++s)
        if (!used[(size_t) s]) out[(size_t) taken++] = s;
    if (taken < n) {
        err = "no free sequence slot for " + std::to_string(n) + " rows (the engine has " + std::to_string(seqs) + ")";
        return false;
    }
    return true;
}

inline int StagesDrive::alloc_tag() {
    for (;;) {
        const int t = next_tag_++;
        bool used = false;
        for (const Lane& L : lanes_)
            if (L.in_use && L.tag == t) {
                used = true;
                break;
            }
        if (!used) return t;
    }
}

}  // namespace saguaro::model::mm3