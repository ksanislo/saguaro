// models/mm3/tests/mm3_stages_test.cpp - (mm3-stages-144 unit 6) StagesDrive over a fake pipe, on CPU: the engine's
// pipe_tick as the seat drives it.  No engine, no card - the fake pipe answers the drive's ops (a tick runs every group
// in flight one stage, a finished group's logits come out through take, busy counts them) and records every call's
// thread, so the single-thread premise (mm3-joined-144's engine_threads_case) is checked too.  The shape follows
// models/nemochonk/tests/lanes_test.cpp: a failure stays with the lane it happened in, the others go on.
#include "mm3/mm3_stages.hpp"

#include <cstdio>
#include <deque>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace saguaro::model::mm3;

static int fails = 0;
#define CHECK(x) \
    do { \
        if (!(x)) ++fails, std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); \
    } while (0)

// The engine's pipe as the drive sees it: a group of R rows (one token each) enters the first GPU, every group in
// flight runs one stage per tick, a group past the last stage hands its logits [R][vocab] to take (oldest first, with
// its tag), drop forgets them.  Every op notes its thread and a log line, so the order and the single thread are checked.
struct Fake {
    int stages = 3, seqs = 4, vocab = 8;
    struct FG {
        int tag, rows, stage;
        std::vector<int> seq, pos;
    };
    std::deque<FG> pipe_;
    std::deque<std::pair<int, std::vector<float>>> out_;
    std::vector<std::thread::id> threads;
    std::vector<std::string> log;
    std::map<int, std::vector<float>> stored;   // lane -> the logits it last received
    int drops = 0, ticks = 0, seats = 0, run_alones = 0, run_reads = 0;
    bool fail_next = false, seat_fail = false, store_fail = false, run_alone_fail = false;
    std::string fail_why = "the card failed", seat_why = "the context is full";

    void note(const std::string& s) {
        threads.push_back(std::this_thread::get_id());
        log.push_back(s);
    }
    int busy() { return (int) pipe_.size(); }
    std::vector<float> mk(const FG& g) {
        std::vector<float> v((size_t) g.rows * (size_t) vocab);
        for (int r = 0; r < g.rows; ++r)
            for (int c = 0; c < vocab; ++c) v[(size_t) r * (size_t) vocab + (size_t) c] = (float) (g.tag * 1000 + r * 10 + c);
        return v;
    }
    bool tick(const int* ids, const int* seq, const int* pos, int R, int tag, std::string& err) {
        (void) ids;
        note("tick:" + std::to_string(R));
        ++ticks;
        if (fail_next) { fail_next = false, err = fail_why; return false; }
        if (R > 0) {   // (the engine's enter check: a sequence free, in range, and not in a group under way)
            std::vector<int> sq(seq, seq + R), ps(pos, pos + R);
            for (int r = 0; r < R; ++r) {
                if (sq[r] < 0 || sq[r] >= seqs) { err = "sequence out of range"; return false; }
                for (int q = 0; q < r; ++q)
                    if (sq[q] == sq[r]) { err = "sequence clash"; return false; }
                for (const FG& g : pipe_)
                    for (int s : g.seq)
                        if (s == sq[r]) { err = "sequence busy"; return false; }
            }
            pipe_.push_back({tag, R, 0, sq, ps});
        }
        for (auto it = pipe_.begin(); it != pipe_.end();) {   // (each group runs its stage, then moves one on)
            ++it->stage;
            if (it->stage >= stages) { out_.push_back({it->tag, mk(*it)}), it = pipe_.erase(it); }
            else ++it;
        }
        return true;
    }
    bool take(int& tag, std::vector<float>& lg) {
        if (out_.empty()) return false;
        note("take");
        tag = out_.front().first, lg = out_.front().second, out_.pop_front();
        return true;
    }
    void drop() { note("drop"), ++drops, pipe_.clear(), out_.clear(); }
    bool seat(int slot, int row, std::string& err) {
        (void) row;
        note("seat:" + std::to_string(slot)), ++seats;
        if (seat_fail) { err = seat_why; return false; }
        return true;
    }
    bool store(int lane, const float* lg, int rows, std::string& err) {
        note("store:" + std::to_string(lane));
        if (store_fail) { err = "the window did not take it"; return false; }
        stored[lane].assign(lg, lg + (size_t) rows * (size_t) vocab);
        return true;
    }
    bool run_alone(int lane, const int* slots, std::string& err) {
        (void) slots;
        note("run_alone:" + std::to_string(lane)), ++run_alones;
        if (run_alone_fail) { err = "the step failed alone"; return false; }
        return true;
    }
    bool run_read(std::string& err) { (void) err; note("run_read"), ++run_reads; return true; }

    StagesOps ops() {
        StagesOps o;
        o.stages = [this] { return stages; };
        o.seqs = [this] { return seqs; };
        o.vocab = [this] { return vocab; };
        o.busy = [this] { return busy(); };
        o.tick = [this](const int* i, const int* s, const int* p, int R, int t, std::string& e) { return tick(i, s, p, R, t, e); };
        o.take = [this](int& t, std::vector<float>& l) { return take(t, l); };
        o.drop = [this] { drop(); };
        o.seat = [this](int sl, int r, std::string& e) { return seat(sl, r, e); };
        o.store = [this](int l, const float* lg, int rows, std::string& e) { return store(l, lg, rows, e); };
        o.run_alone = [this](int l, const int* sl, std::string& e) { return run_alone(l, sl, e); };
        o.run_read = [this](std::string& e) { return run_read(e); };
        return o;
    }
    // the index of the first log line starting with `s`, or -1
    int at(const std::string& s) const {
        for (size_t i = 0; i < log.size(); ++i)
            if (log[i].rfind(s, 0) == 0) return (int) i;
        return -1;
    }
};

// One step's rows for the drive: `rows` rows of `width`, conversation `conv0`+, position `pos0`+r.
struct Step {
    std::vector<int32_t> tokens;
    std::vector<int64_t> pos;
    std::vector<uint64_t> conv;
    StageStep as() { return StageStep{tokens, pos, conv, width}; }
    int width = 1;
};
static Step mk_step(int rows, int width, uint64_t conv0 = 100, int64_t pos0 = 5) {
    Step s;
    s.width = width;
    s.tokens.assign((size_t) rows * (size_t) width, 7);
    for (int r = 0; r < rows; ++r) {
        s.pos.push_back(pos0 + r);
        s.conv.push_back(conv0 + (uint64_t) r);
    }
    return s;
}

int main() {
    // (1) the wiring: the lane count is the engine's stage count
    {
        Fake f;
        f.stages = 3, f.seqs = 4;
        StagesDrive d;
        d.wire(f.ops());
        CHECK(d.lanes() == 3);
        CHECK(d.piped());
    }
    // (2) begin / landed / finish over the pipe: the rows ticked in, the logits stored, the slot given back
    {
        Fake f;
        f.stages = 3, f.seqs = 4;
        StagesDrive d;
        d.wire(f.ops());
        Step s = mk_step(1, 1);
        std::string err;
        CHECK(d.begin(0, s.as(), err));
        CHECK(f.seats == 1);                       // (the row's state seated into engine sequence 0)
        CHECK(f.at("tick:1") >= 0);                // (the group ticked in: one row)
        CHECK(!d.landed(0));                       // (pump 1 of the pipe_stages()-1 after the enter: a stage in)
        CHECK(d.landed(0));                        // (pump 2: the last stage - the group's logits out, stored)
        CHECK(f.at("store:0") >= 0);
        CHECK(f.stored[0].size() == (size_t) f.vocab && f.stored[0][0] == 0.0f && f.stored[0][1] == 1.0f);   // (tag 0's pattern: 0*1000 + 0*10 + c)
        std::string why;
        CHECK(d.finish(0, why) && why.empty());
        // (the slot is free again: a new step takes sequence 0)
        f.log.clear();
        CHECK(d.begin(0, s.as(), err));
        CHECK(f.at("seat:0") >= 0);
        d.finish(0, why);
    }
    // (3) a lane begun while it is still at work is refused, by name
    {
        Fake f;
        StagesDrive d;
        d.wire(f.ops());
        Step s = mk_step(1, 1);
        std::string err, why;
        CHECK(d.begin(0, s.as(), err));
        CHECK(!d.begin(0, s.as(), err));
        CHECK(err.find("still at work") != std::string::npos);
        d.finish(0, why);
    }
    // (4) two lanes at once: the pipe carries both, the logits store in the order the groups began
    {
        Fake f;
        f.stages = 3, f.seqs = 4;
        StagesDrive d;
        d.wire(f.ops());
        Step a = mk_step(1, 1, 100), b = mk_step(1, 1, 200);
        std::string err;
        CHECK(d.begin(0, a.as(), err));
        CHECK(d.begin(1, b.as(), err));
        for (int i = 0; i < 6 && !(d.landed(0) && d.landed(1)); ++i) { }
        CHECK(d.landed(0) && d.landed(1));
        CHECK(f.at("store:0") >= 0 && f.at("store:1") >= 0);
        CHECK(f.at("store:0") < f.at("store:1"));   // (lane 0's group began first: its logits come out first)
        CHECK(f.stored[0].size() == (size_t) f.vocab && f.stored[1].size() == (size_t) f.vocab &&
              f.stored[0][0] == 0.0f && f.stored[1][0] == 1000.0f);   // (tag 0 then tag 1's patterns)
        std::string why;
        CHECK(d.finish(0, why) && d.finish(1, why));
    }
    // (5) a drafted step (width > 1) drains the pipe first, then runs alone
    {
        Fake f;
        f.stages = 3, f.seqs = 4;
        StagesDrive d;
        d.wire(f.ops());
        Step a = mk_step(1, 1, 100), b = mk_step(2, 3, 200);   // lane 1: two rows of width 3
        std::string err;
        CHECK(d.begin(0, a.as(), err));                        // (lane 0's group under way)
        CHECK(d.begin(1, b.as(), err));                        // (lane 1's drafted step: drains, then runs alone)
        CHECK(f.run_alones == 1);
        CHECK(f.at("store:0") >= 0 && f.at("store:0") < f.at("run_alone:1"));   // (lane 0's group landed before the alone step)
        CHECK(d.landed(1));                                    // (the alone step ran already: done at once)
        std::string why;
        CHECK(d.finish(0, why) && d.finish(1, why));
    }
    // (6) the slot pool: a step needing more sequences than are free is refused, by name
    {
        Fake f;
        f.stages = 3, f.seqs = 2;
        StagesDrive d;
        d.wire(f.ops());
        Step big = mk_step(2, 1), little = mk_step(1, 1, 200);
        std::string err;
        CHECK(d.begin(0, big.as(), err));                      // (sequences 0 and 1)
        CHECK(!d.begin(1, little.as(), err));                   // (none free)
        CHECK(err.find("no free sequence slot") != std::string::npos);
        std::string why;
        d.finish(0, why);
    }
    // (7) a read beside the steps: it takes a slot, drains the pipe, then runs - the group under way lands first
    {
        Fake f;
        f.stages = 3, f.seqs = 4;
        StagesDrive d;
        d.wire(f.ops());
        Step a = mk_step(1, 1, 100);
        std::string err;
        CHECK(d.begin(0, a.as(), err));                        // (lane 0's group under way, holding sequence 0)
        int slot = -1;
        CHECK(d.read_begin(slot, err));
        CHECK(slot == 1);                                      // (sequence 0 is the lane's: the read takes the next)
        CHECK(d.read_open());
        CHECK(d.read_landed());                                // (drains lane 0's group, then runs the read)
        CHECK(f.run_reads == 1);
        CHECK(f.at("store:0") >= 0 && f.at("store:0") < f.at("run_read"));
        d.read_release();
        CHECK(!d.read_open());
        std::string why;
        d.finish(0, why);
    }
    // (8) a tick that fails wrecks every lane under way: each lands with the reason, the pipe is dropped once
    {
        Fake f;
        f.stages = 3, f.seqs = 4;
        StagesDrive d;
        d.wire(f.ops());
        Step a = mk_step(1, 1, 100), b = mk_step(1, 1, 200);
        std::string err;
        CHECK(d.begin(0, a.as(), err));
        CHECK(d.begin(1, b.as(), err));
        f.fail_next = true;
        CHECK(d.landed(0));                                    // (the tick fails: wreck - the lane is done, with the reason)
        CHECK(d.landed(1));                                    // (the other lane, wrecked with it)
        CHECK(f.drops == 1);
        std::string why;
        CHECK(!d.finish(0, why) && why == f.fail_why);
        CHECK(!d.finish(1, why) && why == f.fail_why);
    }
    // (9) a begin whose tick fails wrecks the lane under way too, and leaves the failing lane free
    {
        Fake f;
        f.stages = 3, f.seqs = 4;
        StagesDrive d;
        d.wire(f.ops());
        Step a = mk_step(1, 1, 100), b = mk_step(1, 1, 200);
        std::string err;
        CHECK(d.begin(0, a.as(), err));
        f.fail_next = true;
        CHECK(!d.begin(1, b.as(), err));                       // (the tick fails as the group enters)
        CHECK(f.drops == 1);
        CHECK(d.landed(0));                                    // (lane 0 was wrecked with it)
        std::string why;
        CHECK(!d.finish(0, why) && why == f.fail_why);
        CHECK(d.begin(1, mk_step(1, 1, 300).as(), err));       // (the failing lane is free again)
        std::string why2;
        d.finish(1, why2);
    }
    // (10) no pipeline (one stage): every step runs alone, the lane is done at begin
    {
        Fake f;
        f.stages = 1, f.seqs = 4;
        StagesDrive d;
        d.wire(f.ops());
        CHECK(d.lanes() == 1);
        CHECK(!d.piped());
        Step a = mk_step(1, 1);
        std::string err;
        CHECK(d.begin(0, a.as(), err));
        CHECK(f.run_alones == 1);                              // (the alone path, not the pipe)
        CHECK(f.at("tick:1") < 0);                             // (nothing ticked in)
        CHECK(d.landed(0));
        std::string why;
        CHECK(d.finish(0, why) && why.empty());
    }
    // (11) settle: a conversation's lane lands before the host moves it
    {
        Fake f;
        f.stages = 3, f.seqs = 4;
        StagesDrive d;
        d.wire(f.ops());
        Step a = mk_step(1, 1, 100), b = mk_step(1, 1, 200);
        std::string err;
        CHECK(d.begin(0, a.as(), err));                        // (conversation 100)
        CHECK(d.begin(1, b.as(), err));                        // (conversation 200)
        CHECK(d.settle_conv(100));                             // (lane 0's group lands)
        CHECK(f.at("store:0") >= 0);
        CHECK(d.settle_conv(999));                             // (no lane holds it: true at once)
        CHECK(d.settle_conv(200));                             // (lane 1's group lands)
        CHECK(f.at("store:1") >= 0);
        std::string why;
        d.finish(0, why), d.finish(1, why);
    }
    // (12) every engine call on one thread (the engine is driven by one thread today)
    {
        Fake f;
        f.stages = 3, f.seqs = 4;
        StagesDrive d;
        d.wire(f.ops());
        Step a = mk_step(2, 1, 100), b = mk_step(1, 3, 200);
        std::string err;
        CHECK(d.begin(0, a.as(), err));
        CHECK(d.begin(1, b.as(), err));                        // (b is drafted: it drains lane 0's group, then runs alone)
        CHECK(d.landed(0));
        CHECK(d.landed(1));
        int slot = -1;
        CHECK(d.read_begin(slot, err));
        CHECK(d.read_landed());
        d.read_release();
        std::string why;
        d.finish(0, why), d.finish(1, why);
        CHECK(!f.threads.empty());
        for (std::thread::id t : f.threads) CHECK(t == f.threads.front());
    }
    std::printf("%d failed\n", fails);
    return fails != 0;
}