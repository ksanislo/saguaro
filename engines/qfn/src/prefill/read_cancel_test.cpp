#include "saguaro_qfn/prefill/read_cancel.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// qfn-read-stop-144: a CANCELLED long prompt read on the model host stops inside a chunk - between two layers -
// and its state stands at the last chunk every stage finished, nothing of the cut chunk counting.
//
// The fake below walks Prefill::run_impl's contract for the cancel stop by hand, as read_stop_test.cpp and
// layer_pause_test.cpp walk theirs: read_cancel.hpp's at_layer rule decides where the stop can be taken; the
// chunk's top saves the GDN state and the layer pass's end puts it back (the one part of a chunk that is not
// position-addressed); the PLE history goes back to where the chunk's start saw it; stopped_at_ is the cut
// chunk's first token; the chunk loop breaks before the hand-off.  ReadPath's settle is walked too: a read the
// stop flag ended gives its loan back, a read that only gave way keeps it.
//
// The session keeps the two kinds of state apart the way the real one does.  The K/V cells are position-
// addressed: a re-read of the chunk rewrites them with the same values (layer_pause.hpp's rule).  The GDN
// recurrence state is a running chain per layer, written in place - only the chunk's top save and the stop's
// put-back keep a re-read clean.  The answer is the state's hash where the state stands: the disturbed chat's
// next answer equals an undisturbed one exactly when their states do.

namespace {

constexpr int64_t kC = 4;   // the fake's chunk: 4 tokens, so a 12-token prompt is three chunks

uint64_t mix(uint64_t h, int64_t x) {
    h = (h ^ (uint64_t) x) * 0x9E3779B97F4A7C15ull;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return h;
}

bool is_qsa(int64_t l) { return l % 4 == 3; }   // Qwen4's shape: every 4th layer is full attention

// One stage's session: the cells per (layer, position), the GDN chain per GDN layer, the PLE history's two
// tokens, and the position the state stands at.
struct Session {
    int64_t LB = 0, LE = 0;
    std::vector<std::vector<uint64_t>> cells;   // [layer][position] for a QSA layer's
    std::vector<uint64_t> gdn;                  // per GDN layer of the stage, in layer order: the running state
    std::vector<int64_t> gdn_of;                // [layer] -> the gdn index, -1 for a QSA layer
    int32_t ple_prev[2] = {0, 0};
    int64_t pos = 0;                            // where the state stands

    void init(int64_t lb, int64_t le) {
        LB = lb;
        LE = le;
        cells.assign((size_t) le, {});
        gdn.clear();
        gdn_of.assign((size_t) le, -1);
        for (int64_t l = lb; l < le; ++l)
            if (!is_qsa(l)) {
                gdn_of[(size_t) l] = (int64_t) gdn.size();
                gdn.push_back(0x1234567ull + (uint64_t) l);
            }
        pos = 0;
        ple_prev[0] = ple_prev[1] = 0;
    }
    // what the next token reads, at the position the state stands at
    uint64_t hash() const {
        uint64_t h = 0xcbf29ce484222325ull;
        h = mix(h, pos);
        h = mix(h, ple_prev[0]);
        h = mix(h, ple_prev[1]);
        for (uint64_t g : gdn) h = mix(h, (int64_t) g);
        for (int64_t l = LB; l < LE; ++l)
            if (is_qsa(l) && (int64_t) cells[(size_t) l].size() >= pos)
                for (int64_t p = 0; p < pos; ++p) h = mix(h, (int64_t) cells[(size_t) l][(size_t) p]);
        return h;
    }
};

// One stage's chunk loop, as far as the cancel stop goes.  `stop_flag` is the halted latch ReadPath's
// ends_here and the cancel hook both read (a cancel of the one read under way, or a quit); `yield_flag` is the
// give-way (ctx.yield), which the between-chunk stop reads but the between-layers hook does NOT (a give-way
// keeps its chunk).  `armed` is cancel_between_layers being set at all (SAGUARO_READ_STOP_LAYER on).  The
// cancel's timing is `cancel_at_chunk`/`cancel_at_layer`: the latch rises before that layer pass's end, so
// that pass's end is the first consultation that sees it.  `next` is a layer split's later stage, fed one whole
// chunk at a time; a cancel breaks the chunk loop BEFORE the hand-off, so the later stage stands at the last
// chunk the head handed on (the fake's stage is synchronous at the hand-off, so it is already there).
struct FakePrefill {
    int64_t LB = 0, LE = 4;
    Session* ss = nullptr;
    FakePrefill* next = nullptr;
    bool armed = false;
    bool stop_flag = false;
    bool yield_flag = false;
    int64_t cancel_at_chunk = -1, cancel_at_layer = -1;
    int64_t stopped = -1;                 // stopped_at_: the run-relative token the run stands at (-1: it read all)
    int64_t saves = 0, restores = 0, chunk_stops = 0;
    std::vector<uint64_t> saved_gdn;      // the chunk's top save (cancel_gdn_)

    // one chunk's layers on this stage (the head's, or a handed-off chunk's on a later one)
    void run_chunk(const std::vector<int32_t>& tokens, int64_t pos0, int64_t c0, int64_t T, bool save) {
        const int64_t k = c0 / kC;
        const int32_t prev_chunk[2] = {ss->ple_prev[0], ss->ple_prev[1]};
        bool cx_save = false;
        if (save && armed) {                 // the chunk's top: save the GDN state the chunk before it left
            saved_gdn = ss->gdn;
            cx_save = true;
            ++saves;
        }
        int32_t prev[2] = {ss->ple_prev[0], ss->ple_prev[1]};
        for (int64_t t = 0; t < T; ++t) {
            prev[0] = prev[1];
            prev[1] = tokens[(size_t) (pos0 + c0 + t)];
        }
        bool cx_break = false;
        for (int64_t l = LB; l < LE; ++l) {
            if (k == cancel_at_chunk && l == cancel_at_layer) stop_flag = true;   // the cancel arrives
            for (int64_t t = 0; t < T; ++t) {
                const int64_t p = pos0 + c0 + t;
                if (is_qsa(l)) {
                    auto& row = ss->cells[(size_t) l];
                    if ((int64_t) row.size() < pos0 + c0 + T) row.resize((size_t) (pos0 + c0 + T), 0);
                    row[(size_t) p] = mix(0xabcdefull, p * 31 + l);   // position-addressed: the re-read rewrites it
                } else {
                    uint64_t& g = ss->gdn[(size_t) ss->gdn_of[(size_t) l]];
                    g = mix(g, (uint64_t) tokens[(size_t) (pos0 + c0 + t)]);   // the running chain: not idempotent
                }
            }
            // the layer pass's end: the cancel stop (read_cancel.hpp - not after the stage's LAST layer, the
            // chunk ends there and the between-chunk stop's job takes it).  The stop flag alone: a give-way
            // does not fire it.
            if (cx_save && strata::prefill::read_cancel::at_layer(l, LB, LE) && stop_flag) {
                ss->gdn = saved_gdn;         // the put-back: the cut chunk counts for nothing
                ++restores;
                cx_break = true;
                break;
            }
        }
        if (cx_break) {
            // the run's end keeps the PLE history where the chunk's start saw it (the advance above went over the
            // whole chunk) and stands at the cut chunk's first token; the chunk loop breaks before the hand-off
            ss->ple_prev[0] = prev_chunk[0];
            ss->ple_prev[1] = prev_chunk[1];
            stopped = c0;
            return;
        }
        // the chunk's end: the PLE history over the whole chunk, the state standing at its end, the hand-off
        ss->ple_prev[0] = prev[0];
        ss->ple_prev[1] = prev[1];
        ss->pos = pos0 + c0 + T;
        if (next != nullptr) next->run_chunk(tokens, pos0, c0, T, false);   // the handed-off chunk, whole
    }

    bool run(const std::vector<int32_t>& tokens, int64_t pos0, int64_t n) {
        stopped = -1;
        for (int64_t c0 = 0; c0 < n; c0 += kC) {
            // the between-chunk stop (ReadPath's stop_at_chunk = ends_here: the stop flag or a give-way), checked
            // before every chunk but the first: a cancel that rose at a chunk's last layer pass's end is taken
            // here, the chunk having ended whole
            if (c0 > 0 && (stop_flag || yield_flag)) {
                stopped = c0;
                ++chunk_stops;
                break;
            }
            run_chunk(tokens, pos0, c0, std::min(kC, n - c0), true);
            if (stopped >= 0) break;   // the cancel was taken between two layers: the run ends here
        }
        return true;   // (Prefill::run drains the later stages here: every chunk before `stopped` is complete)
    }
};

// One read of a prompt piece: the conversation's state across the read's calls, and the loan ReadPath::start
// takes and ReadPath::settle gives back or keeps.
struct FakeRead {
    Session ss;        // the head's session
    Session ss2;       // a layer split's later stage's session (empty for one stage)
    FakePrefill fp;    // the head
    FakePrefill fp2;   // the later stage
    bool lent = false;
    int64_t done = 0;      // the tokens booked so far (ReadPath::read_n_ across the calls)
    int64_t stopped = -1;  // the last call's stopped_at_

    void bind(int64_t lb, int64_t mid, int64_t le) {
        ss.init(lb, mid);
        fp.LB = lb;
        fp.LE = mid;
        fp.ss = &ss;
        if (le > mid) {
            ss2.init(mid, le);
            fp2.LB = mid;
            fp2.LE = le;
            fp2.ss = &ss2;
            fp.next = &fp2;
        } else {
            fp.next = nullptr;
        }
    }
    // one read call of [from, to): the loan taken, the run, the settle
    void call(const std::vector<int32_t>& tokens, int64_t from, int64_t to) {
        lent = true;   // ReadPath::start's lend
        fp.run(tokens, from, to - from);
        done = fp.stopped >= 0 ? from + fp.stopped : to;
        stopped = fp.stopped;
        // ReadPath::settle: a read the stop flag ended (or one that finished) gives its loan back; a read that
        // only gave way keeps it and goes on from `done`
        lent = fp.stopped >= 0 && fp.yield_flag && !fp.stop_flag;
    }
    // the disturbed chat's next answer: both stages' states, combined (ss2 is empty for one stage)
    uint64_t state_hash() const { return mix(ss.hash(), mix(ss2.hash(), 0x5555ull)); }
};

struct Checks {
    int n = 0, bad = 0;
    void eq(long long got, long long want, const char* what) {
        ++n;
        if (got != want) {
            ++bad;
            std::printf("FAIL %s: got %lld, want %lld\n", what, got, want);
        }
    }
    void on(bool got, const char* what) { eq(got ? 1 : 0, 1, what); }
    void off(bool got, const char* what) { eq(got ? 1 : 0, 0, what); }
};

// The undisturbed chat: the whole prompt read in one call, no cancel.  Filled in place (FakeRead holds
// self-referential stage pointers, so it is never moved or copied).
void undisturbed(FakeRead& r, int64_t mid, const std::vector<int32_t>& prompt) {
    r.bind(0, mid, 8);
    r.call(prompt, 0, (int64_t) prompt.size());
}

}  // namespace

int main() {
    Checks c;
    namespace rc = strata::prefill::read_cancel;

    const std::vector<int32_t> prompt = {11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132};
    const int64_t n = (int64_t) prompt.size();

    // ---- the pure rule: where a cancelled run's stop can be taken ----------------------------------------
    {
        c.off(rc::at_layer(-1, 0, 4), "before the stage's first layer: nothing of the chunk is done");
        c.on(rc::at_layer(0, 0, 4), "after the FIRST layer pass there is already a between");
        c.on(rc::at_layer(2, 0, 4), "mid stage: a between");
        c.off(rc::at_layer(3, 0, 4), "the LAST layer pass: the chunk ends, the between-chunk stop's job");
        c.off(rc::at_layer(4, 0, 4), "a layer past the stage: no between");
        c.off(rc::at_layer(0, 2, 2), "a one-layer stage has no between, whatever the pass");
        c.off(rc::at_layer(1, 2, 2), "a one-layer stage, its only pass");
        c.on(rc::at_layer(20, 20, 41), "a stage [20,41): after its first pass");
        c.off(rc::at_layer(40, 20, 41), "a stage [20,41): its last pass");
        c.off(rc::at_layer(19, 20, 41), "a stage [20,41): a pass below the stage");
    }

    // ---- a cancel in EVERY layer of the first, a middle and the last chunk, one and two stages ------------
    for (int64_t stages = 1; stages <= 2; ++stages) {
        const int64_t mid = stages == 1 ? 8 : 4;   // the head's layers are [0, mid)
        const int64_t head_le = mid;
        FakeRead ref;
        undisturbed(ref, mid, prompt);
        const uint64_t want = ref.state_hash();
        const uint64_t want2 = ref.ss2.hash();
        for (int64_t chunk = 0; chunk < 3; ++chunk) {
            for (int64_t layer = 0; layer < head_le; ++layer) {
                const int64_t last_layer = head_le - 1;
                // the last layer's pass ends with the chunk whole, so the stop is the next chunk head's (or, on
                // the last chunk, the read simply finishes); any earlier layer takes the stop between layers
                const bool completes = chunk == 2 && layer == last_layer;
                const int64_t expect_done =
                    completes ? n : (layer == last_layer ? (chunk + 1) * kC : chunk * kC);

                FakeRead r;
                r.bind(0, mid, 8);
                r.fp.armed = true;
                r.fp.stop_flag = false;
                r.fp.yield_flag = false;
                r.fp.cancel_at_chunk = chunk;
                r.fp.cancel_at_layer = layer;
                r.call(prompt, 0, n);

                c.eq(r.done, expect_done, "the read stands at the last chunk every stage finished");
                c.eq(r.stopped, completes ? -1 : expect_done, "stopped_at_ is the cut chunk's first token");
                c.off(r.lent, "a cancelled read gives its loan back");
                if (stages == 2)
                    c.eq(r.fp2.ss->pos, expect_done, "the later stage finished every chunk the head handed on");

                // the chat goes on from the last whole chunk: the next call reads the rest, no cancel
                if (r.done < n) {
                    r.fp.stop_flag = false;
                    r.fp.yield_flag = false;
                    r.fp.cancel_at_chunk = -1;
                    r.fp.cancel_at_layer = -1;
                    r.call(prompt, r.done, n);
                }
                c.on(r.state_hash() == want, "the chat's next answer equals an undisturbed one");
                if (stages == 2) c.on(r.ss2.hash() == want2, "... and the later stage's state equals its own");
            }
        }
    }

    // ---- a read that only gives way keeps its chunk -------------------------------------------------------
    {
        // the give-way flag is up for the whole run: the between-layers hook does not read it (a cancel's stop
        // alone is armed from the stop flag), so the chunk in flight ends whole and the between-chunk stop ends
        // the call at the next chunk's head, the loan KEPT (the read goes on from there)
        FakeRead r;
        r.bind(0, 8, 8);
        r.fp.armed = true;
        r.fp.stop_flag = false;
        r.fp.yield_flag = true;
        r.call(prompt, 0, n);
        c.eq(r.stopped, 4, "the give-way ends the call at the next chunk's head: the chunk it was on stands");
        c.eq(r.ss.pos, 4, "... and the state stands at the chunk's end it kept");
        c.eq(r.fp.restores, 0, "no put-back ran: a give-way never stops between layers");
        c.on(r.lent, "a read that only gives way keeps its loan");
    }

    // ---- nothing changes for a read that is not cancelled --------------------------------------------------
    {
        FakeRead ref;
        undisturbed(ref, 8, prompt);
        FakeRead r;
        r.bind(0, 8, 8);
        r.fp.armed = true;
        r.fp.stop_flag = false;
        r.call(prompt, 0, n);
        c.eq(r.stopped, -1, "an undisturbed read runs to its end");
        c.eq(r.fp.restores, 0, "no put-back ran");
        c.eq(r.fp.saves, 3, "the switch on: one GDN save a chunk, no sync");
        c.on(r.state_hash() == ref.state_hash(), "... and its answer is the undisturbed one");
        c.off(r.lent, "the finished read's loan is given back");
    }
    {
        // the switch off (the hook unset): no save, no check - the plain between-chunk stop only, as before
        FakeRead r;
        r.bind(0, 8, 8);
        r.fp.armed = false;
        r.fp.stop_flag = true;   // a cancel that arrived before the read began
        r.call(prompt, 0, n);
        c.eq(r.fp.saves, 0, "the switch off: no save");
        c.eq(r.fp.restores, 0, "the switch off: no between-layers check");
        c.eq(r.stopped, 4, "the switch off: the plain between-chunk stop stands (the first chunk runs)");
        c.off(r.lent, "the cancelled read gives its loan back");
    }

    // ---- another chat's read beside it is untouched --------------------------------------------------------
    {
        // the other chat's read runs on the SAME prefill (its save buffer is the prefill's): after a cancelled
        // read of another chat, it reads to its end over its own state, unharmed - and the same the other way
        // round (its save re-taken at its own chunks' tops, never the cancelled read's)
        FakeRead bref;
        undisturbed(bref, 8, prompt);
        const uint64_t b_want = bref.ss.hash();
        for (int order = 0; order < 2; ++order) {
            Session sa, sb;
            sa.init(0, 8);
            sb.init(0, 8);
            FakePrefill fp;
            fp.LB = 0;
            fp.LE = 8;
            fp.armed = true;
            Session* first = order == 0 ? &sa : &sb;   // the chat whose read is cancelled
            Session* second = order == 0 ? &sb : &sa;  // the other chat's read, run beside it
            fp.ss = first;
            fp.stop_flag = false;
            fp.cancel_at_chunk = 1;
            fp.cancel_at_layer = 2;
            fp.run(prompt, 0, n);
            c.eq(fp.stopped, 4, "the cancelled chat's read stops between two layers of its middle chunk");
            c.eq(first->pos, 4, "... and its state stands at the last whole chunk");
            fp.ss = second;
            fp.stop_flag = false;
            fp.cancel_at_chunk = -1;
            fp.cancel_at_layer = -1;
            fp.run(prompt, 0, n);
            c.eq(fp.stopped, -1, "the other chat's read runs to its end beside the cancelled one");
            c.on(second->hash() == b_want, "the other chat's answer equals its undisturbed one");
        }
    }

    std::printf("read_cancel_test: %d checks, %d bad\n", c.n, c.bad);
    return c.bad == 0 ? 0 : 1;
}