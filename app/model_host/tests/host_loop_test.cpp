// app/model_host/tests/host_loop_test.cpp - the model host's loop on the toy family, on CPU: every case on the host
// seat and again on the device seat over gpu::fake (runtime/mem/src/part_memory_device.cpp + backend_cuda.cpp
// against src/gpu/fake/compat).
//
// The cases: greedy equals the reference; drafting changes no token and accepts some drafts; two rows decode in
// one step; a third request waits for a row; a cancel ends one row and not the other; a continuation reuses the
// whole history; an edited reply reuses the reply-start checkpoint; park + restore over the resident limit; a
// save to the session dir, a new store (a restart) and a continuation from the file; a seeded sampled request
// repeats; stop / length; a bad prompt fails alone; logprobs (host-logprobs-142): every written token's row -
// the known logits' own log-softmax, penalties over the cell's window, drafted tokens, the k's clamp, a stop
// token, and none at all when the request does not ask; the wire's sampling table's defaults as QFN's request
// path reads them (an absent top_p is 1.0, not the Params struct's 0.95; min_p clamps to 0..1; penalty_last_n
// caps at 4096).
#include "../host_plan.hpp"
#include "saguaro/conv/root.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/sched/host_loop.hpp"
#include "saguaro/sched/watchdog.hpp"
#include "saguaro/serve/engine_server.hpp"
#include "toy_family.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>   // _getpid: the unique temp-file names (the CRT's own)
#define TEST_GETPID() _getpid()
#else
#include <unistd.h>   // the temp names' getpid; the draft-line case's stderr capture (pipe / dup2) is
                      // POSIX-only and guarded below - the Windows build does not compile the tests
#include <csignal>    // kill: the stale-folder sweep's pid answer
#include <fcntl.h>    // O_NONBLOCK: chat-restore-direct-145 step 5's D-060 line is read between steps
#include <cctype>     // isdigit: the sweep's pid parse
#define TEST_GETPID() ::getpid()
#endif

namespace sm = saguaro::model;
using namespace saguaro;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s [%s]\n", __FILE__, __LINE__, #c, g_seat); \
            ++g_fail;                                                                \
        }                                                                            \
    } while (0)
const char* g_seat = "";

struct Rec : sched::Events {
    struct S {
        std::vector<int32_t> toks;
        std::vector<saguaro::sample::LogprobRow> lps;   // host-logprobs-142: each written token's row, in write order
        std::string finish, mode, error;
        std::vector<int64_t> read;   // where each read call ended
        int64_t reused = -1, accepted = 0, offered = 0;
        bool waited = false, held = false;
    };
    std::map<int, S> s;
    void placed(int slot, const char* mode, const char*, int64_t) override { s[slot].mode = mode; }
    void queued(int slot, bool admitted) override {
        if (!admitted) s[slot].waited = true;
    }
    void waiting(int slot, const char*) override { s[slot].held = true; }
    std::vector<conv::Sent> moved;
    void sent(const conv::Sent& m) override { moved.push_back(m); }
    std::vector<int> reads;         // the slots' read calls and steps in order (a token: -1)
    // (PLAN-read-company-144) (slot, at): a read chunk ended at `at`, a done at -1 - the done-before-chunk
    // ordering of the log's cancel in one sequence (a chunk's position is never negative; a done is -1)
    std::vector<std::pair<int, int64_t>> order;
    void read_progress(int slot, int64_t pos, int64_t, double, int64_t) override {
        s[slot].read.push_back(pos);
        reads.push_back(slot);
        order.push_back({slot, pos});
    }
    void read_done(int slot, int64_t, int64_t reused, double, double) override { s[slot].reused = reused; }
    void token(int slot, int32_t tok) override {
        s[slot].toks.push_back(tok);
        reads.push_back(-1);
    }
    void token_lp(int slot, int32_t tok, const saguaro::sample::LogprobRow& lp) override {
        s[slot].lps.push_back(lp);
        token(slot, tok);   // (as the default does: the token still lands in toks and reads)
    }
    void done(int slot, int64_t, const char* finish, double, int64_t a, int64_t o) override {
        s[slot].finish = finish;
        s[slot].accepted = a;
        s[slot].offered = o;
        order.push_back({slot, -1});   // (PLAN-read-company-144)
    }
    void failed(int slot, const std::string& m) override { s[slot].error = m; }
    std::string lost_msg;
    void lost(const std::string& m) override { lost_msg = m; }
};

// The seat's memory with switches: `short_` refuses every allocation (a transient shortage), `bad_copies` fails
// that many of the next copies, `cap` bounds the card's bytes.
struct Gate final : mem::PartMemory {
    std::unique_ptr<mem::PartMemory> m;
    bool short_ = false;
    int bad_copies = 0, copy_faults = 0;
    std::function<void()> at_copy_fault;
    explicit Gate(std::unique_ptr<mem::PartMemory> x) : m(std::move(x)) {}
    size_t cap = SIZE_MAX, card = 0;
    std::map<void*, size_t> sizes;
    int alloc_budget = -1;   // >= 0: this many allocations pass, then every one refuses (until reset)
    void* alloc(int dev, size_t bytes) override {
        if (alloc_budget >= 0) {
            if (alloc_budget == 0) return nullptr;
            --alloc_budget;
        }
        if (short_ || (dev >= 0 && (bytes > cap || card > cap - bytes))) return nullptr;
        void* p = m->alloc(dev, bytes);
        if (p && dev >= 0) card += sizes[p] = bytes, most = std::max(most, card);
        return p;
    }
    std::function<bool()> waits;   // a graph under way on the card needs this thread: a free here would never return
    int hangs = 0, frees = 0;
    void release(void* p, int dev) override {
        if (dev >= 0) ++frees, hangs += waits && waits();
        if (auto it = sizes.find(p); it != sizes.end()) card -= it->second, sizes.erase(it);
        m->release(p, dev);
    }
    bool copy(void* d, int dd, const void* s, int sd, size_t n) override {
        if (bad_copies > 0) return --bad_copies, false;
        if (dd < 0 && sd >= 0 && n == toy::kVocab * sizeof(float) && toy::faults().copy_at > 0 && --toy::faults().copy_at == 0) {
            ++copy_faults;
            if (at_copy_fault) at_copy_fault();
            toy::faults().lost = toy::faults().lose;
            return false;
        }
        if (toy::faults().lost) return false;   // (a sticky device error: nothing answers)
        return m->copy(d, dd, s, sd, n);
    }
    bool device_backed() const override { return m->device_backed(); }
    int recoveries = 0;
    bool recovers() const override { return toy::faults().recovers; }
    bool recover() override { return ++recoveries, toy::faults().lost = false, true; }
    size_t total = 0, most = 0;   // total: what mem_info says the card has; most: the highest use
    void mem_info(int dev, size_t* f, size_t* t) override {
        if (total) *t = total, *f = total > card ? total - card : 0;
        else m->mem_info(dev, f, t);
    }
    const char* name() const override { return m->name(); }
};

// The card's side played by the host reference; every third row is refused, so a step mixes both sides.
struct TestPicker final : saguaro::sample::WindowPicker {
    saguaro::sample::Sampler s;
    int reserved = 0, calls = 0, seen = 0;
    bool broken = false;
    void reserve(const float*, int, int, int) override { ++reserved; }
    bool pick(std::span<saguaro::sample::PickRow> rows, int vocab) override {
        ++calls;
        if (broken) return false;
        for (saguaro::sample::PickRow& r : rows) {
            if (++seen % 3 == 0 || !r.card_can()) continue;
            saguaro::sample::LogitsWindow w;
            w.rows = r.logits, w.n_rows = r.n, w.vocab = vocab;
            // the card's pick as the host reference runs it (repeat-seed-144): every cell the plain draw at
            // (seed, its position) - as device_picker.cpp launches the engine's sample_tokens
            s.sample(w, std::span<const saguaro::sample::Params>(&r.p, 1), r.hist, r.hist_len,
                     std::span<int32_t>(r.out, (size_t) r.n), r.mask);
            r.done = true;
        }
        return true;
    }
};

// A model of several stages, played on the toy: a step begun is worked only at its finish(), so its rows, tokens and
// window have to stand until then.  Steps land in order; `slow` ones only after some questions.
struct LanedModel final : sm::Model {
    std::unique_ptr<sm::Model> m;
    int n;
    bool slow = false;
    int step_asks = 0;
    struct Under { const sm::SeqView* rows; const int32_t* tokens; sm::StepShape shape; sm::StepOut* out; std::vector<uint64_t> convs; };
    std::map<int, Under> under;
    std::deque<int> order;
    sm::StepShape largest{0, 0};
    int most = 0, finished = 0, fail_at = -1, wrong = 0;
    bool refuse_lost = false;               // ... and its state is unknown
    int refuse_at = -1, refused_rows = 0;   // from this begin() on the first step of several rows finds no memory for its last one
    std::atomic<bool> gate_begin{false}, gate_begin_open{false}, begin_entered{false};
    int begin_calls = 0;
    // a read under way: worked only at its read_finish(), so what it was given has to stand; it lands after `asks` questions
    bool beside = false, reading = false;
    int lands = 0;
    bool down = false;   // land(): what is under way needs the host's thread no more
    bool waits() const { return !down && (!under.empty() || reading); }
    bool land() override { return ++lands, down = true; }
    int asks = 0, asked = 0, reads = 0, fail_read = -1, steps_beside = 0;
    int64_t longest = 0;
    const sm::SeqView* read_row = nullptr;
    std::span<const int32_t> read_chunk_;
    sm::ReadCtx* read_ctx = nullptr;
    bool reads_beside() const override { return beside; }
    bool yields = false;
    bool reads_yield() const override { return yields; }
    int64_t short_most = 0;
    int64_t short_read() const override { return short_most; }
    // no memory for a chat's read or step while `no_room` says so; several reads in one call, the refused ones left out
    std::function<bool(const sm::SeqView&)> no_room;
    inline static int next_together = 1;   // (the loop asks once, at its start)
    int together = next_together, refused_reads = 0, shared_reads = 0;
    std::span<ReadPart> parts;
    int reads_together() const override { return together; }
    sm::Status refused(const sm::SeqView& r) {
        return no_room && no_room(r) ? (++refused_reads, sm::Status::wait("no VRAM for the rows (out of memory)")) : sm::Status{};
    }
    sm::Status read_begin(std::span<ReadPart> ps) override {
        wrong += reading;
        size_t in = 0;
        for (ReadPart& p : ps) wrong += busy(p.row.conv), p.st = refused(p.row), in += p.st.ok;
        if (in == 0) return ps[0].st;
        reading = true, down = false, parts = ps, over.clear(), asked = 0, ++shared_reads;
        return {};
    }
    sm::Status read_begin(const sm::SeqView& r, std::span<const int32_t> c, sm::ReadCtx& x) override {
        wrong += reading || busy(r.conv) || x.decode_share <= 0;
        if (sm::Status s = refused(r); !s.ok) return s;
        reading = true, down = false, read_row = &r, read_chunk_ = c, read_ctx = &x, asked = 0;
        longest = std::max(longest, (int64_t) c.size());
        return {};
    }
    // the watchdog's cases: a step or a read that does not land until *stand
    const std::atomic<bool>* stand = nullptr;
    int stand_step = -1;
    bool stand_read = false;
    bool stands(bool here) const { return here && stand && !stand->load(); }
    bool read_landed() override { return wrong += !reading, ++asked > asks && !stands(stand_read); }
    sm::Status read_finish() override {
        wrong += !reading;
        reading = false;
        if (++reads == fail_read) return sm::Status::fail("this read fails");
        if (!parts.empty()) {
            for (ReadPart& p : std::exchange(parts, {}))
                if (p.st.ok && !over.count(&p)) p.st = m->prefill(p.row, p.chunk, *p.ctx);
            return {};
        }
        return m->prefill(*read_row, read_chunk_, *read_ctx);
    }
    int early = 0;                      // so many parts of a shared read are through one after the other, 20 questions apart
    std::set<const ReadPart*> over;
    bool read_part_over(ReadPart& p) override {
        wrong += !reading || &p < parts.data() || &p >= parts.data() + parts.size();
        if (over.count(&p)) return true;
        if (!p.st.ok || (int) over.size() >= early || asked < 20 * (int) (over.size() + 1)) return false;
        over.insert(&p);
        p.st = m->prefill(p.row, p.chunk, *p.ctx);
        return true;
    }
    // `behind`: what a step leaves in the fixed parts stands there only after settle(), or at the chat's next call
    bool behind = false;
    int settled_late = 0;
    struct Late { void* at; std::vector<uint8_t> bytes; };
    std::map<uint64_t, std::vector<Late>> late;
    void hold_back(const sm::SeqView& r) {
        std::vector<Late>& v = late[r.conv];
        for (const size_t i : {(size_t) 1, (size_t) 2}) {   // ("acc", "win")
            const sm::PartRegion& p = r.kv.parts[i].vram.base ? r.kv.parts[i].vram : r.kv.parts[i].host;
            v.push_back({p.base, {(const uint8_t*) p.base, (const uint8_t*) p.base + p.bytes}});
            std::memset(p.base, 0xA5, p.bytes);
        }
    }
    void settle(uint64_t conv) override {
        const auto it = late.find(conv);
        if (it == late.end()) return;
        for (const Late& x : it->second) std::memcpy(x.at, x.bytes.data(), x.bytes.size());
        late.erase(it), ++settled_late;
    }
    std::function<double(const IdleChats&)> on_turn;
    double turn(const IdleChats& c) override { return on_turn ? on_turn(c) : -1; }
    LanedModel(std::unique_ptr<sm::Model> inner, int lanes) : m(std::move(inner)), n(lanes) {}
    bool busy(uint64_t conv) const {
        for (const auto& [l, u] : under)
            if (std::find(u.convs.begin(), u.convs.end(), conv) != u.convs.end()) return true;
        return false;
    }
    sm::Status bind(const BindInput& in) override { return m->bind(in); }
    // a lone call in pieces, every card's copy on a thread of its own; at `cut` card 1 has not made its copy yet
    int piece = 0, cut = 0;
    bool cut_fails = false;
    sm::Status pieces(sm::SeqView r, std::span<const int32_t> c, sm::ReadCtx& x) {
        for (int64_t at = 0, n = (int64_t) c.size(); at < n;) {
            const int64_t k = std::min<int64_t>(piece, n - at);
            sm::ReadCtx y = x;
            if (at + k < n) y.logits = nullptr;
            if (sm::Status s = m->prefill(r, c.subspan((size_t) at, (size_t) k), y); !s.ok) return s;
            at += k, r.pos += k;
            const bool now = cut > 0 && at >= cut;
            const sm::PartRegion& h = r.kv.parts[3].host;
            std::thread a([&] { x.card_at(0, at, {}); }), b([&] { if (!now) x.card_at(1, at, {}); });
            x.card_at(-1, at, {(const uint8_t*) h.base, h.bytes});
            a.join(), b.join();
            if (!now) continue;
            cut = 0;
            if (cut_fails) return sm::Status::fail("this read fails");
            sm::Status s;
            s.stopped = true, s.done = at;
            return s;
        }
        return {};
    }
    sm::Status prefill(const sm::SeqView& r, std::span<const int32_t> c, sm::ReadCtx& x) override {
        wrong += busy(r.conv) || reading;
        if (sm::Status s = refused(r); !s.ok) return s;
        settle(r.conv);
        if (piece > 0 && x.card_at) return pieces(r, c, x);
        return m->prefill(r, c, x);
    }
    sm::Status decode(const sm::Step& s, sm::StepOut& o) override { return ++wrong, m->decode(s, o); }
    bool recovers() const override { return m->recovers(); }
    sm::Status after_fault(const std::function<bool()>& recover) override {
        for (const auto& [l, u] : under)
            for (int i = 0; i < u.shape.rows; ++i) toy::garble(u.rows[i]);
        if (reading && parts.empty()) toy::garble(*read_row);
        if (reading)
            for (const ReadPart& p : parts) toy::garble(p.row);
        under.clear(), order.clear(), over.clear(), parts = {}, reading = false;
        return m->after_fault(recover);
    }
    sm::spec::ModelDrafter* drafter() override { return m->drafter(); }
    int lanes() const override { return n; }
    sm::Status reserve(const sm::StepShape& s) override { return largest = s, sm::Status{}; }
    sm::Status begin(int lane, const sm::Step& s, sm::StepOut& o) override {
        if (++begin_calls == 1 && gate_begin.load()) {
            begin_entered.store(true);
            for (int i = 0; i < 5000 && !gate_begin_open.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (refuse_at >= 0 && begin_calls >= refuse_at && refused_rows == 0 && s.shape.rows > 1) {
            ++refused_rows, o.refused = s.shape.rows - 1, o.lost = refuse_lost;
            return sm::Status::fail("no VRAM is left on card 0 for the conversation's window (out of memory)");
        }
        for (int i = 0; i < s.shape.rows; ++i)
            if (sm::Status st = refused(s.rows[(size_t) i]); !st.ok) return o.refused = i, st;
        wrong += lane < 0 || lane >= n || under.count(lane) || s.shape.rows > largest.rows || s.shape.width > largest.width;
        Under u{s.rows.data(), s.tokens.data(), s.shape, &o, {}};
        for (const sm::SeqView& r : s.rows) wrong += busy(r.conv) || (reading && parts.empty() && read_row->conv == r.conv), u.convs.push_back(r.conv);
        steps_beside += reading;
        under[lane] = u, down = false;
        order.push_back(lane);
        most = std::max(most, (int) under.size());
        return {};
    }
    bool landed(int lane) override { return wrong += !under.count(lane), !slow || ++step_asks % 4 == 0; }
    sm::Status finish(int lane) override {
        while (stands(finished + 1 == stand_step)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (order.empty() || order.front() != lane) return ++wrong, sm::Status::fail("a step finished out of order");
        const Under u = under[lane];
        under.erase(lane);
        order.pop_front();
        if (++finished == fail_at) return sm::Status::fail("this step fails");
        sm::HandleSet hs;
        for (int i = 0; i < u.shape.rows; ++i) settle(u.rows[i].conv);
        const sm::Status s = m->decode({{u.rows, (size_t) u.shape.rows}, {u.tokens, (size_t) (u.shape.rows * u.shape.width)}, u.shape, {}, hs}, *u.out);
        for (int i = 0; behind && s.ok && i < u.shape.rows; ++i) hold_back(u.rows[i]);
        return s;
    }
};

struct Rig {
    std::unique_ptr<Gate> mem;
    sm::ModelSpec spec;
    std::unique_ptr<sm::Model> model;
    std::unique_ptr<conv::Store> store;
    Rec ev;
    std::unique_ptr<sched::HostLoop> loop;
    Rig(bool device, int rows, int draft, int resident = 4, int keep = 64, std::string dir = "", int chunk = 7,
        int32_t turn = -1, int64_t max_cells = toy::kContext, saguaro::sample::WindowPicker* picker = nullptr,
        int64_t root_min = 2048, std::function<void(conv::StoreConfig&, sched::HostConfig&)> set = {}, int lanes = 1,
        int group_min = 1, std::string pack = "") {
        mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        sm::ModelConfig cfg;
        cfg.pack = pack;
        spec = toy::describe(cfg);
        model = toy::make(cfg);
        if (lanes > 1) model = std::make_unique<LanedModel>(std::move(model), lanes);
        model->bind({});
        conv::StoreConfig sc;
        sc.initial_cells = 16;   // small: the conversations grow
        sc.max_cells = max_cells;
        sc.resident = resident;
        sc.keep = keep;
        sc.dir = dir;
        sc.dir_keep_free = 0;
        sc.identity = conv::spec_identity(spec, "toy");
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        sched::HostConfig hc;
        hc.rows = rows;
        hc.max_draft = draft;
        hc.chunk = chunk;
        hc.turn_token = turn;
        hc.root_min = root_min;
        hc.head_dev = mem->device_backed() ? 0 : -1;
        hc.picker = picker;
        hc.group_min = group_min;
        hc.check_picks = picker != nullptr;
        hc.stuck_ms = 60, hc.retry_ms = 5;
        // (PLAN-adopt-room2-144) the start check's hand-over window: the production host waits 60 s (host_main leaves
        // the default); a test's first turn must not outlast it, so the Rig shortens it.  Only read when start_room.)
        hc.start_room_wait_s = 0.5;
        if (set) set(sc, hc);
        store = std::make_unique<conv::Store>(spec, *mem, sc);
        store->load_dir();
        loop = std::make_unique<sched::HostLoop>(*model, spec, *store, *mem, hc, ev);
    }
    void submit(int slot, std::vector<int32_t> prompt, int max_new, int32_t stop = -1, double temp = 0, uint64_t seed = 0,
                int lp_top = -1, int last_n = 0, float rep = 1.0f, float freq = 0.0f, float pres = 0.0f,
                int64_t root_doc = -1, float top_p = 0.95f, int rank = 5, std::vector<uint64_t> tags = {}, int64_t hint = 0) {
        sched::Submit s;
        s.slot = slot;
        s.prompt = std::move(prompt);
        s.max_new = max_new;
        s.rank = rank;   // (PLAN-first-word-rank-145) the wire's rank=<n> as the server parses it
        s.params.greedy = temp <= 0;
        s.params.temperature = (float) temp;
        s.params.seed = seed;
        s.params.top_p = top_p;
        s.lp_top = lp_top;   // host-logprobs-142: the request's logprobs=<n> (-1: it asked none)
        s.params.penalty_last_n = last_n;
        s.params.penalty_repeat = rep;
        s.params.penalty_freq = freq;
        s.params.penalty_present = pres;
        s.root_doc = root_doc;
        s.tags = std::move(tags);   // chat-tags-145: the request's chat tags (display only, beside the hint)
        s.hint = hint;
        if (stop >= 0) s.stop = {stop};
        loop->submit(std::move(s));
    }
    void run(int max_steps = 100000) {
        for (int i = 0; i < max_steps && !loop->idle(); ++i)
            if (!loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));   // (a file, or memory)
    }
};

std::vector<int32_t> prompt_of(int seed, int n) {
    std::vector<int32_t> p;
    for (int i = 0; i < n; ++i) p.push_back((seed * 31 + i * 7) % toy::kVocab);
    return p;
}

std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// A read beside a decoding row: at least 512 tokens a call however slow, one reading row a turn, decode steps between;
// the whole chunk when nothing decodes.
void beside_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), beside" : "host seat, beside";
    using V = std::vector<int64_t>;
    {
        Rig r(device, 3, 0, 4, 64, "", 800);
        r.submit(0, prompt_of(3, 900), 4);
        r.run();
        CHECK((r.ev.s[0].read == V{800, 899, 900}));   // (a call ends at the reply-start checkpoint)
    }
    for (const double starve : {20.0, 0.0}) {   // the read with the least left first; every one starved: in turns
        Rig r(device, 3, 0, 4, 64, "", 800, -1, toy::kContext, nullptr, 2048,
              [=](conv::StoreConfig&, sched::HostConfig& hc) { hc.beside_ms = 0, hc.read_starve_s = starve; });
        r.submit(0, prompt_of(4, 20), 400);
        for (int i = 0; i < 4; ++i) r.loop->step();
        CHECK(r.ev.s[0].toks.size() >= 2);
        r.ev.reads.clear();
        r.submit(1, prompt_of(5, 980), 3);
        while (r.ev.s[1].read.empty() && r.ev.s[1].error.empty()) r.loop->step();
        r.submit(2, prompt_of(6, 300), 3);
        r.run();
        CHECK(r.ev.s[1].read.size() == 3 && r.ev.s[2].read.size() == 2 && r.ev.s[1].read[0] == 512);
        std::vector<int> order;
        for (size_t i = 0; i < r.ev.reads.size(); ++i) {
            if (r.ev.reads[i] < 0) continue;
            CHECK(i == 0 || r.ev.reads[i - 1] < 0);   // never two calls in a row
            order.push_back(r.ev.reads[i]);
        }
        CHECK(order == (starve > 0 ? std::vector<int>{1, 2, 2, 1, 1} : std::vector<int>{1, 1, 2, 1, 2}));
        CHECK(r.ev.s[0].toks.size() == 400);
    }
    for (const double share : {0.0, 1e9}) {   // one step a call, or the share of its time first (here: the whole answer)
        Rig r(device, 2, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048,
              [=](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = share; });
        r.submit(0, prompt_of(1, 5), 60);
        while (r.ev.s[0].toks.empty()) r.loop->step();
        r.submit(1, prompt_of(2, 140), 4);
        while (r.ev.s[0].finish.empty()) r.loop->step();
        CHECK(share > 0 ? r.ev.s[1].read.size() == 1 : r.ev.s[1].read.size() >= 20);
        r.run();
        CHECK(r.ev.s[0].toks == toy::toy_greedy(prompt_of(1, 5), 60) && r.ev.s[1].toks == toy::toy_greedy(prompt_of(2, 140), 4));
    }
}

// A read under way beside the steps (Model::read_begin): the answers go on through it and every token is as alone.
void beside_read_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), a read beside steps" : "host seat, a read beside steps";
    const auto p1 = prompt_of(1, 5), p2 = prompt_of(2, 140), p3 = prompt_of(3, 90);
    auto rig = [&](int lanes, int asks) {
        auto r = std::make_unique<Rig>(device, 4, 3, 8, 64, "", 40, -1, toy::kContext, nullptr, 2048,
                                       [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1; }, lanes);
        LanedModel& m = static_cast<LanedModel&>(*r->model);
        m.beside = true, m.asks = asks;
        return r;
    };
    auto of = [](Rig& r) -> LanedModel& { return static_cast<LanedModel&>(*r.model); };
    for (const int lanes : {2, 3})
        for (const int asks : {0, 5}) {
            auto r = rig(lanes, asks);
            r->submit(0, p1, 200);
            while (r->ev.s[0].toks.empty()) r->loop->step();
            r->submit(1, p2, 30);
            r->submit(2, p3, 30, -1, 0.9, 7);
            r->run();
            Rig one(device, 1, 0);
            one.submit(0, p3, 30, -1, 0.9, 7);
            one.run();
            CHECK(r->ev.s[0].toks == toy::toy_greedy(p1, 200) && r->ev.s[1].toks == toy::toy_greedy(p2, 30));
            CHECK(r->ev.s[2].toks == one.ev.s[0].toks);
            CHECK(of(*r).wrong == 0 && of(*r).reads >= 7 && of(*r).longest == 40 && of(*r).steps_beside >= of(*r).reads * asks / 2);
        }
    {   // the answer ends first: the read lands by itself; then a stop in a read, which ends at the call's end
        auto r = rig(2, 30);
        r->submit(0, p1, 3);
        while (r->ev.s[0].toks.empty()) r->loop->step();
        r->submit(1, p2, 8);
        r->run();
        CHECK(r->ev.s[1].toks == toy::toy_greedy(p2, 8) && of(*r).wrong == 0);
        r->submit(2, p1, 60);
        while (r->ev.s[2].toks.empty()) r->loop->step();
        r->submit(3, p3, 8);
        while (!of(*r).reading) r->loop->step();
        r->loop->cancel(3);
        r->loop->step();
        CHECK(r->ev.s[3].finish.empty());
        r->run();
        CHECK(r->ev.s[3].finish == "cancel" && r->ev.s[3].toks.empty() && r->ev.s[2].toks == toy::toy_greedy(p1, 60));
        r->submit(4, p3, 8);   // its conversation holds what was read
        r->run();
        CHECK(r->ev.s[4].reused >= 40 && r->ev.s[4].toks == toy::toy_greedy(p3, 8) && of(*r).wrong == 0);
    }
    {   // a read that fails ends its own request only; a loop that goes away ends its read
        auto r = rig(2, 2);
        of(*r).fail_read = 2;
        r->submit(0, p1, 80);
        while (r->ev.s[0].toks.empty()) r->loop->step();
        r->submit(1, p2, 8);
        r->run();
        CHECK(r->ev.s[1].finish == "error" && r->ev.s[0].toks == toy::toy_greedy(p1, 80) && of(*r).wrong == 0);
        r->submit(2, p1, 80);
        while (r->ev.s[2].toks.empty()) r->loop->step();
        r->submit(3, p3, 8);
        while (!of(*r).reading) r->loop->step();
        r->loop.reset();
        CHECK(!of(*r).reading);
    }
}

// The device fails under a call and takes work again (Model::after_fault): every answer comes out as if nothing had been,
// whatever the call had touched; the same place again, or a third time, ends the session as before.
void recover_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), a fault got over" : "host seat, a fault got over";
    const auto p1 = prompt_of(1, 40), p2 = prompt_of(2, 90), p3 = prompt_of(3, 60);
    struct Clean { ~Clean() { toy::faults() = toy::Faults{}; } } const clean;
    const auto rig = [&](int lanes, int draft, bool beside, int together = 1) {
        LanedModel::next_together = together;
        auto r = std::make_unique<Rig>(device, 4, draft, 8, 64, "", 8, 5, toy::kContext, nullptr, 2048,
                                       [&](conv::StoreConfig&, sched::HostConfig& hc) { hc.undo_every = 24, hc.decode_share = beside ? 1 : 0, hc.stuck_ms = 20000; }, lanes);
        LanedModel::next_together = 1;
        if (lanes > 1) static_cast<LanedModel&>(*r->model).beside = beside;
        return r;
    };
    const auto three = [&](Rig& r) {
        r.submit(0, p1, 40);
        r.submit(1, p2, 30, -1, 0.9, 7);
        r.submit(2, p3, 35, -1, 0, 0, 3);
        r.run();
    };
    toy::faults() = toy::Faults{};
    auto ref = rig(1, 0, false);
    three(*ref);
    int got_over = 0;
    for (const int lanes : {1, 2, 3})
        for (const int draft : {0, 3})
            for (const int mode : {0, 1, 2})   // steps and reads in turn; beside each other; several reads in one call
                for (const bool read : {false, true})
                    for (int at = 1; at < 30; at += 1 + at / 6) {
                        if (mode > 0 && lanes == 1) continue;
                        toy::faults() = toy::Faults{};
                        auto r = rig(lanes, draft, mode > 0, mode == 2 ? 3 : 1);
                        (read ? toy::faults().read_at : toy::faults().fail_at) = at;
                        toy::faults().lose = toy::faults().recovers = true;
                        three(*r);
                        bool same = r->ev.lost_msg.empty();
                        for (const int s : {0, 1, 2})
                            same &= r->ev.s[s].toks == ref->ev.s[s].toks && r->ev.s[s].finish == "length" && r->ev.s[s].error.empty();
                        CHECK(same);
                        if (!same) std::fprintf(stderr, "  lanes %d draft %d mode %d %s %d\n", lanes, draft, mode, read ? "read" : "step", at);
                        CHECK(lanes == 1 || static_cast<LanedModel&>(*r->model).wrong == 0);
                        CHECK(r->mem->recoveries <= 1);
                        got_over += r->mem->recoveries;
                        toy::faults().fail_at = toy::faults().read_at = 0;
                        const auto next = cat(cat(p1, r->ev.s[0].toks), prompt_of(9, 12));   // the chat's next turn stands on a sound state
                        r->submit(5, next, 6);
                        r->run();
                        CHECK(r->ev.s[5].toks == toy::toy_greedy(next, 6) && r->ev.s[5].reused > 0);
                    }
    CHECK(got_over > 150);
    {   // a long read goes back to its own kept state, not to the start; it is gone with the read
        toy::faults() = toy::Faults{};
        auto r = rig(1, 0, false);
        toy::faults().lose = toy::faults().recovers = true, toy::faults().read_at = 11;   // (80 of 90 tokens are read)
        r->submit(0, p2, 10);
        r->run();
        CHECK(r->ev.s[0].toks == toy::toy_greedy(p2, 10) && r->mem->recoveries == 1);
        CHECK(r->loop->stats().prefill_tokens <= 90 + 8 + 24);
        for (const conv::Record* x : r->store->records()) CHECK(x->undo.fixed.empty());
    }
    {   // no room in RAM for it: the read starts anew and still ends
        toy::faults() = toy::Faults{};
        auto r = rig(1, 0, false);
        r->store->give_undo();
        toy::faults().lose = toy::faults().recovers = true, toy::faults().read_at = 11;
        r->submit(0, p2, 10);
        while (r->loop->stats().prefill_calls < 10) r->loop->step();
        CHECK(r->store->give_undo() > 0);
        r->run();
        CHECK(r->ev.s[0].toks == toy::toy_greedy(p2, 10) && r->mem->recoveries == 1);
    }
    {   // twice, the answer further meanwhile: got over; the third time ends it
        toy::faults() = toy::Faults{};
        auto r = rig(2, 0, false);
        toy::faults().lose = toy::faults().recovers = true, toy::faults().fail_at = 5;
        r->submit(0, p1, 60);
        while (r->mem->recoveries < 1) r->loop->step();
        toy::faults().fail_at = 12;
        while (r->mem->recoveries < 2) r->loop->step();
        CHECK(r->ev.s[0].finish.empty() && r->ev.lost_msg.empty());
        toy::faults().fail_at = 20;
        r->run();
        CHECK(r->ev.s[0].finish == "error" && !r->ev.lost_msg.empty() && r->mem->recoveries == 2);
    }
    for (const int lanes : {1, 2}) {   // the same step again: the end, as before
        toy::faults() = toy::Faults{};
        auto r = rig(lanes, 0, false);
        toy::faults().lose = toy::faults().recovers = toy::faults().always = true, toy::faults().fail_at = 5;
        r->submit(0, p1, 60);
        r->submit(1, p2, 60);
        r->run();
        CHECK(r->ev.s[0].finish == "error" && r->ev.s[1].finish == "error" && !r->ev.lost_msg.empty() && r->mem->recoveries == 1);
    }
    {   // ... and where nothing recovers (CUDA, HIP) it is the end, not a wait for ever
        toy::faults() = toy::Faults{};
        auto r = rig(2, 0, false);
        r->submit(0, p1, 20);
        r->run();
        toy::faults().lost = true;
        r->submit(1, p2, 20);
        for (int i = 0; i < 2000 && !r->loop->idle(); ++i) r->loop->step();
        CHECK(r->ev.s[1].finish == "error" && !r->ev.lost_msg.empty() && r->mem->recoveries == 0 && r->loop->stats().held == 0);
    }
    {   // the device fails while a chat gets its memory, or comes back from RAM: no wait for memory that is there
        toy::faults() = toy::Faults{};
        auto r = rig(2, 0, false);
        r->submit(0, p1, 20);
        r->run();
        toy::faults().recovers = toy::faults().lost = true;
        r->submit(1, p2, 20);
        for (int i = 0; i < 2000 && !r->loop->idle(); ++i) r->loop->step();
        CHECK(r->ev.s[1].toks == toy::toy_greedy(p2, 20) && r->mem->recoveries == 1 && r->loop->stats().held == 0);
        std::string err;
        for (conv::Record* x : r->store->records()) CHECK(r->store->rest(*x, err));
        toy::faults().lost = true;
        const auto next = cat(cat(p1, r->ev.s[0].toks), prompt_of(9, 12));
        r->submit(2, next, 20);
        for (int i = 0; i < 2000 && !r->loop->idle(); ++i) r->loop->step();
        CHECK(r->ev.s[2].toks == toy::toy_greedy(next, 20) && r->mem->recoveries == 2 && r->ev.s[2].reused > 0);
    }
    {   // a stop that comes with the fault still stops its chat, the other goes on
        toy::faults() = toy::Faults{};
        auto r = rig(2, 3, false);
        toy::faults().lose = toy::faults().recovers = true, toy::faults().fail_at = 6;
        r->submit(0, p1, 60);
        r->submit(1, p2, 40);
        while (r->mem->recoveries < 1) r->loop->step();
        r->loop->cancel(0);
        r->run();
        CHECK(r->ev.s[0].finish == "cancel" && r->ev.s[1].toks == toy::toy_greedy(p2, 40) && r->ev.lost_msg.empty());
    }
    // the copy of a row of logits to the host fails: a read's last one, its logprobs', a step's; `again`: the prompt ends
    // where the chat's kept state stands (a part of an earlier prompt asked anew)
    int copied = 0;
    for (const int lp : {-1, 3})
        for (const bool again : {false, true})
            for (const int lanes : {1, 2})
                for (int at = 1; at <= 12 && device; ++at) {
                    const auto go = [&](bool fault) {
                        toy::faults() = toy::Faults{};
                        auto r = rig(lanes, 0, false);
                        if (again) r->submit(0, cat(p1, {5}), 4), r->run(), r->ev.s[0] = {};
                        if (fault) toy::faults().lose = toy::faults().recovers = true, toy::faults().copy_at = at;
                        r->submit(0, p1, 12, -1, 0, 0, lp);
                        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                        while (!r->loop->idle() && std::chrono::steady_clock::now() < until) r->loop->step();
                        return r;
                    };
                    auto want = go(false), r = go(true);
                    copied += r->mem->copy_faults;
                    bool same = r->loop->idle() && r->ev.lost_msg.empty() && r->ev.s[0].error.empty() &&
                                r->ev.s[0].toks == want->ev.s[0].toks && r->ev.s[0].lps.size() == want->ev.s[0].lps.size();
                    for (size_t i = 0; same && i < r->ev.s[0].lps.size(); ++i) same = r->ev.s[0].lps[i].id == want->ev.s[0].lps[i].id && r->ev.s[0].lps[i].lp == want->ev.s[0].lps[i].lp;
                    CHECK(same && r->mem->recoveries == r->mem->copy_faults);
                    if (!same) std::fprintf(stderr, "  copy %d, logprobs %d, again %d, lanes %d: over %d, %zu of %zu tokens, '%s'\n", at, lp, again, lanes, r->loop->idle(),
                                            r->ev.s[0].toks.size(), want->ev.s[0].toks.size(), r->ev.s[0].error.c_str());
                }
    CHECK(!device || copied > 80);
    // ... and with the kept state at the prompt's very end, which leaves nothing to read for the first token
    for (int at = 1; at <= 2 && device; ++at) {
        toy::faults() = toy::Faults{};
        auto r = rig(1, 0, false);
        r->mem->at_copy_fault = [&] {
            conv::Record& rec = *r->store->records().back();
            std::string e;
            CHECK(rec.fed == p1 && r->store->checkpoint(rec, rec.fed, e));
        };
        toy::faults().lose = toy::faults().recovers = true, toy::faults().copy_at = at;
        r->submit(0, p1, 12, -1, 0, 0, 3);
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while (!r->loop->idle() && std::chrono::steady_clock::now() < until) r->loop->step();
        CHECK(r->loop->idle() && r->ev.s[0].toks == toy::toy_greedy(p1, 12) && r->ev.s[0].lps.size() == 12);
        CHECK(r->mem->copy_faults == 1 && r->mem->recoveries == 1);
        if (r->ev.s[0].toks != toy::toy_greedy(p1, 12)) std::fprintf(stderr, "  forced, copy %d: over %d, %zu tokens, first %d, right %d\n", at, r->loop->idle(), r->ev.s[0].toks.size(),
                                                                       r->ev.s[0].toks.empty() ? -1 : r->ev.s[0].toks[0], toy::toy_greedy(p1, 1)[0]);
    }
    toy::faults() = toy::Faults{};
    // faults and refusals for card memory in the same reads and steps, with and without an idle chat to park: every part
    // is answered, and none waits on after the room is back
    int both = 0;
    for (const bool idle : {false, true})
        for (const int lanes : {2, 3})
            for (const bool read : {false, true})
                for (const int every : {1, 2, 3})
                    for (int at = 1; at < 24; at += 1 + at / 6) {
                        toy::faults() = toy::Faults{};
                        auto r = rig(lanes, 0, true, 3);
                        LanedModel& m = static_cast<LanedModel&>(*r->model);
                        if (idle) r->submit(4, prompt_of(8, 30), 4), r->run();
                        int asked = 0;
                        m.no_room = [&](const sm::SeqView&) { return ++asked < 40 && asked % every == 0; };
                        (read ? toy::faults().read_at : toy::faults().fail_at) = at;
                        toy::faults().lose = toy::faults().recovers = true;
                        r->submit(0, p1, 40);
                        r->submit(1, p2, 30, -1, 0.9, 7);
                        r->submit(2, p3, 35, -1, 0, 0, 3);
                        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                        while (!r->loop->idle() && std::chrono::steady_clock::now() < until)
                            if (!r->loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
                        bool same = r->loop->idle() && r->ev.lost_msg.empty() && m.wrong == 0;
                        for (const int s : {0, 1, 2})
                            same &= r->ev.s[s].toks == ref->ev.s[s].toks && r->ev.s[s].finish == "length" && r->ev.s[s].error.empty();
                        CHECK(same);
                        if (!same) std::fprintf(stderr, "  idle %d lanes %d %s %d every %d, over %d, lost '%s', refused %d\n", idle, lanes, read ? "read" : "step", at, every,
                                                r->loop->idle(), r->ev.lost_msg.c_str(), m.refused_reads);
                        both += r->mem->recoveries > 0 && m.refused_reads > 0;
                        toy::faults() = toy::Faults{};
                        m.no_room = {};
                        if (!r->loop->idle()) r->run();
                    }
    CHECK(both > 60);
}

// qwen-after-fault-144 on the toy seat: a fault in a read, a draft or a verify step, beside 1 and beside 4 other
// chats.  Where the family recovers (Model::after_fault - what Qwen lacked before this change), every chat goes on
// with its right text, as the no-fault reference gives them, and the recoveries below say the fault was met and got
// over.  (Where nothing recovers - CUDA, HIP, or a family without after_fault - the session ends instead: the
// "where nothing recovers" case in recover_cases.)
void recover_beside_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), a fault beside others" : "host seat, a fault beside others";
    struct Clean { ~Clean() { toy::faults() = toy::Faults{}; } } const clean;
    const auto rig = [&](int draft) {
        return std::make_unique<Rig>(device, 4, draft, 8, 64, "", 8, 5, toy::kContext, nullptr, 2048,
                                     [&](conv::StoreConfig&, sched::HostConfig& hc) { hc.undo_every = 24, hc.stuck_ms = 20000; }, 1);
    };
    int got_over = 0;
    for (const int others : {1, 4}) {
        const int n = 1 + others;
        std::vector<std::vector<int32_t>> prompts;
        for (int i = 0; i < n; ++i) prompts.push_back(prompt_of(101 + i, 50 + 13 * i));
        auto ref = rig(0);
        for (int i = 0; i < n; ++i) ref->submit(i, prompts[(size_t) i], 30);
        ref->run();
        for (const int draft : {0, 3})            // a verify step (no drafts) and a draft step
            for (const bool read : {false, true})   // a fault in the step, or in a read
                for (const int at : {5, 11}) {
                    toy::faults() = toy::Faults{};
                    auto r = rig(draft);
                    (read ? toy::faults().read_at : toy::faults().fail_at) = at;
                    toy::faults().lose = toy::faults().recovers = true;
                    for (int i = 0; i < n; ++i) r->submit(i, prompts[(size_t) i], 30);
                    r->run();
                    bool same = r->ev.lost_msg.empty();
                    for (int i = 0; i < n; ++i)
                        same &= r->ev.s.count(i) != 0 && r->ev.s[i].toks == ref->ev.s[i].toks &&
                                r->ev.s[i].finish == "length" && r->ev.s[i].error.empty();
                    CHECK(same);
                    if (!same)
                        std::fprintf(stderr, "  beside %d, a %s fault at %d, %s\n", others, read ? "read" : "step", at,
                                     draft ? "draft" : "verify");
                    got_over += r->mem->recoveries;
                }
    }
    CHECK(got_over > 0);   // the faults were met and got over
}

std::string temp_dir(const char* what, bool device) {
    const auto d = std::filesystem::temp_directory_path() /
                   (std::string("host_loop_test-") + what + "-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"));
    std::filesystem::remove_all(d);
    return d.string();
}

#ifndef _WIN32
// A run killed before it removed its own folders (kill -9, a power cut): the next run removes this test's old
// ones - the same prefix, the pid in the name gone (kill(pid, 0)'s answer, as engines/qfn/metal's window.cpp
// asks) - and never another's (a running twin's pid is alive).  The pid sits at a different field in each of
// the test's name shapes (host_loop_test-<what>-<pid>-d, host_loop_test-<pid>-h, host_loop_test-pack-<pid>.gguf,
// host_loop_move_<pid>d), so the sweep takes the first digit run after the prefix: every <what> is letters, and
// no other program's names carry this prefix.  Files too (the pack's .gguf), not only folders.
void sweep_stale_temp_dirs() {
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(std::filesystem::temp_directory_path(), ec)) {
        const std::string name = e.path().filename().string();
        if (name.rfind("host_loop_", 0) != 0) continue;
        size_t i = strlen("host_loop_");
        while (i < name.size() && !std::isdigit(static_cast<unsigned char>(name[i]))) ++i;
        if (i == name.size()) continue;                         // no pid in the name: not this test's - leave it
        size_t j = i;
        while (j < name.size() && std::isdigit(static_cast<unsigned char>(name[j]))) ++j;
        const long pid = std::strtol(name.substr(i, j - i).c_str(), nullptr, 10);
        if (pid <= 0) continue;
        if (pid != (long) TEST_GETPID() && (kill((pid_t) pid, 0) == 0 || errno == EPERM)) continue;
        std::filesystem::remove_all(e.path(), ec);
    }
}
#else
inline void sweep_stale_temp_dirs() {}   // (no cheap pid answer here: a killed run's folders stay)
#endif

// The card too small for what runs: the chats wait for each other, every answer comes out whole.
void memory_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), memory" : "host seat, memory";
    const auto p1 = prompt_of(31, 20), p2 = prompt_of(32, 24), p3 = prompt_of(33, 22);
    size_t one = 0, window = 0;   // the card bytes of one grown chat, and of the loop alone
    {
        Rig r(device, 3, 3);
        window = r.mem->card;
        r.submit(0, p1, 300);
        r.run();
        one = r.mem->card - window;
        CHECK(r.loop->stats().held == 0);
    }
    // room for one grown chat and a little: two, then three that all want to grow; also with steps under way at once
    for (const int how : {0, 1, 2, 3}) {
        for (const int n : {2, 3}) {
            const int draft = how & 1 ? 3 : 0, lanes = how & 2 ? 2 : 1;
            Rig r(device, 3, draft, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048,
                  [](conv::StoreConfig&, sched::HostConfig& hc) { hc.stuck_ms = 20000; }, lanes);
            if (lanes > 1) static_cast<LanedModel&>(*r.model).slow = static_cast<LanedModel&>(*r.model).behind = true;
            r.mem->cap = r.mem->card + one + one / 2;
            const std::vector<int32_t> p[3] = {p1, p2, p3};
            for (int s = 0; s < n; ++s) r.submit(s, p[s], 300);
            r.run();
            for (int s = 0; s < n; ++s)
                CHECK(r.ev.s[s].finish == "length" && r.ev.s[s].error.empty() && r.ev.s[s].toks == toy::toy_greedy(p[s], 300));
            CHECK(r.loop->stats().held > 0 && r.loop->stats().paused > 0 && r.loop->stats().memory_ends == 0);
            CHECK(r.ev.s[n - 1].held);
            if (lanes > 1) CHECK(static_cast<LanedModel&>(*r.model).wrong == 0 && static_cast<LanedModel&>(*r.model).most == 2 &&
                                 static_cast<LanedModel&>(*r.model).settled_late > 0);
        }
    }
    for (const int n : {2, 3}) {   // the model finds no room for any step (no chat's cells move): the newest pauses, and what its last step left goes with it
        Rig r(device, 3, 3, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.stuck_ms = 20000; }, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.behind = true;
        const std::vector<int32_t> p[3] = {p1, p2, p3};
        for (int s = 0; s < n; ++s) r.submit(s, p[s], 300);
        const auto out = [&] { bool all = true; for (int s = 0; s < n; ++s) all &= r.ev.s[s].toks.size() >= 40; return all; };
        for (int i = 0; i < 4000 && !out(); ++i) r.loop->step();
        m.no_room = [&](const sm::SeqView&) { return r.loop->stats().paused == 0; };
        r.run();
        for (int s = 0; s < n; ++s) CHECK(r.ev.s[s].finish == "length" && r.ev.s[s].error.empty() && r.ev.s[s].toks == toy::toy_greedy(p[s], 300));
        CHECK(r.loop->stats().paused > 0 && r.loop->stats().memory_ends == 0 && m.wrong == 0);
    }
    {   // a new chat finds no room beside a running one: it waits for it, never an error
        Rig r(device, 2, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.stuck_ms = 20000; });
        r.submit(0, p1, 300);
        for (int i = 0; i < 100; ++i) r.loop->step();
        r.mem->cap = r.mem->card;
        r.submit(1, p2, 5);
        for (int i = 0; i < 20; ++i) r.loop->step();
        CHECK(r.ev.s[1].held && r.ev.s[1].toks.empty() && r.ev.s[1].finish.empty());
        r.mem->cap = SIZE_MAX;
        r.run();
        CHECK(r.ev.s[0].toks == toy::toy_greedy(p1, 300) && r.ev.s[1].toks == toy::toy_greedy(p2, 5));
    }
    {   // alone and nothing can give: the answer ends with what it has, its conversation goes on later
        Rig r(device, 2, 3);
        r.submit(0, p1, 300);
        while (r.ev.s[0].toks.size() < 40) r.loop->step();
        r.mem->cap = r.mem->card;
        const auto t0 = std::chrono::steady_clock::now();
        r.run();
        CHECK(std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(50));   // (stuck_ms 60, from its first wait)
        const auto got = r.ev.s[0].toks, ref = toy::toy_greedy(p1, 300);
        CHECK(r.ev.s[0].finish == "memory" && r.ev.s[0].error.empty() && got.size() >= 40 && got.size() < 300);
        CHECK(std::equal(got.begin(), got.end(), ref.begin()) && r.loop->stats().memory_ends == 1);
        r.mem->cap = SIZE_MAX;
        const auto next = cat(cat(p1, got), prompt_of(34, 3));
        r.submit(1, next, 10);
        r.run();
        CHECK(r.ev.s[1].reused == (int64_t) (p1.size() + got.size()) - 1 && r.ev.s[1].toks == toy::toy_greedy(next, 10));
    }
    {   // the card runs full though the allocations would pass: they stop at the floor, the chats take turns
        const size_t floor = one / 4;
        Rig r(device, 3, 3, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, [=](conv::StoreConfig& sc, sched::HostConfig& hc) {
            hc.stuck_ms = 20000;
            sc.card_floor = floor;
        });
        r.mem->total = r.mem->card + one + one / 2 + floor;
        r.submit(0, p1, 300);
        r.submit(1, p2, 300);
        r.run();
        CHECK(r.ev.s[0].toks == toy::toy_greedy(p1, 300) && r.ev.s[1].toks == toy::toy_greedy(p2, 300));
        CHECK(r.loop->stats().held > 0 && r.mem->most + floor <= r.mem->total);
    }
    {   // cancelled while it waits
        Rig r(device, 2, 0);
        r.submit(0, p1, 300);
        while (r.ev.s[0].toks.size() < 40) r.loop->step();
        r.mem->cap = r.mem->card;
        while (!r.ev.s[0].held) r.loop->step();
        r.loop->cancel(0);
        r.loop->step();
        CHECK(r.ev.s[0].finish == "cancel" && r.loop->idle());
    }
}

// SAGUARO_HOST_WAIT_ON_SHORTFALL: past the floor a chat holds its row and retries, past the old stuck_ms too;
// only length at max_context, a cancel, or a need that is not a memory shortage (a prompt past the context)
// ends it.  The Rig's stuck_ms is 60 ms, so every capped wait below runs longer than it: without the switch
// these answers end "memory" and the checks fail.
void wait_shortfall_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), wait on shortfall" : "host seat, wait on shortfall";
    const auto p1 = prompt_of(31, 20), p2 = prompt_of(32, 24), p3 = prompt_of(33, 22);
    auto set = [](conv::StoreConfig&, sched::HostConfig& hc) { hc.wait_on_shortfall = true; };
    auto drive = [](Rig& r, int ms) {   // step, sleeping, for about ms - past stuck_ms (60) and retry_ms (5)
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < ms)
            r.loop->step(), std::this_thread::sleep_for(std::chrono::milliseconds(1));
    };
    auto until_held = [&](Rig& r, int slot) {
        for (int i = 0; i < 2000 && !r.ev.s[slot].held; ++i)
            r.loop->step(), std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(r.ev.s[slot].held);
    };
    {   // waits, gets room, goes on: a new chat holds beside a running one, past stuck_ms, then both finish
        Rig r(device, 2, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, set);
        r.submit(0, p1, 300);
        for (int i = 0; i < 100; ++i) r.loop->step();
        r.mem->cap = r.mem->card;
        r.submit(1, p2, 5);
        until_held(r, 1);
        drive(r, 120);
        CHECK(r.ev.s[1].held && r.ev.s[1].toks.empty() && r.ev.s[1].finish.empty() && r.ev.s[1].error.empty());
        CHECK(r.loop->stats().memory_ends == 0);
        r.mem->cap = SIZE_MAX;
        r.run();
        CHECK(r.ev.s[0].toks == toy::toy_greedy(p1, 300) && r.ev.s[1].toks == toy::toy_greedy(p2, 5));
        CHECK(r.ev.s[0].finish == "length" && r.ev.s[1].finish == "length" && r.loop->stats().memory_ends == 0);
    }
    {   // never gets room: alone, capped, it still waits after stuck_ms - no "memory" end, no idle loop
        Rig r(device, 2, 3, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, set);
        r.submit(0, p1, 300);
        while (r.ev.s[0].toks.size() < 40) r.loop->step();
        r.mem->cap = r.mem->card;
        until_held(r, 0);
        drive(r, 150);
        CHECK(r.ev.s[0].finish.empty() && r.ev.s[0].error.empty() && r.ev.s[0].held && !r.loop->idle());
        CHECK(r.loop->stats().memory_ends == 0);
        r.mem->cap = SIZE_MAX;
        r.run();
        CHECK(r.ev.s[0].finish == "length" && r.ev.s[0].toks == toy::toy_greedy(p1, 300) &&
              r.loop->stats().memory_ends == 0);
    }
    {   // cancelled while waiting: the cancel, not the shortfall, ends it
        Rig r(device, 2, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, set);
        r.submit(0, p1, 300);
        while (r.ev.s[0].toks.size() < 40) r.loop->step();
        r.mem->cap = r.mem->card;
        until_held(r, 0);
        drive(r, 80);
        CHECK(r.ev.s[0].finish.empty());
        r.loop->cancel(0);
        r.loop->step();
        CHECK(r.ev.s[0].finish == "cancel" && r.loop->idle() && r.loop->stats().memory_ends == 0);
    }
    {   // two (three) chats waiting: the card refuses every allocation, so pausing one frees nothing
        // usable - all hold, past stuck_ms, and all go on whole once it answers again
        Rig r(device, 3, 3, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, set);
        const std::vector<int32_t> p[3] = {p1, p2, p3};
        for (int s = 0; s < 3; ++s) r.submit(s, p[s], 300);
        for (int i = 0; i < 2000 && (r.ev.s[0].toks.size() < 40 || r.ev.s[1].toks.size() < 40 || r.ev.s[2].toks.size() < 40); ++i)
            r.loop->step();
        r.mem->short_ = true;
        for (int s = 0; s < 3; ++s) until_held(r, s);
        drive(r, 120);
        for (int s = 0; s < 3; ++s) CHECK(r.ev.s[s].finish.empty() && r.ev.s[s].error.empty() && r.ev.s[s].held);
        CHECK(r.loop->stats().memory_ends == 0 && r.loop->stats().paused > 0);
        r.mem->short_ = false;
        r.run();
        for (int s = 0; s < 3; ++s)
            CHECK(r.ev.s[s].finish == "length" && r.ev.s[s].toks == toy::toy_greedy(p[s], 300));
        CHECK(r.loop->stats().memory_ends == 0);
    }
    {   // nothing can ever make room: a prompt past max_cells is refused at admission, never held, never waited
        Rig r(device, 1, 0, 4, 64, "", 7, -1, /*max_cells=*/32, nullptr, 2048, set);
        r.submit(0, prompt_of(51, 32), 5);
        r.run();
        CHECK(r.ev.s[0].finish == "error" && !r.ev.s[0].error.empty() && !r.ev.s[0].held && r.loop->idle());
    }
}

// The model finds no memory for a read or a step before anything of it runs: that chat waits, keeps its conversation and
// goes on when there is room; the others of a shared read are read.
void refused_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), refused" : "host seat, refused";
    const auto p0 = prompt_of(70, 60);
    for (const bool shared : {false, true})
        for (const bool beside : {false, true}) {
            LanedModel::next_together = shared ? 4 : 1;
            Rig r(device, 4, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048,
                  [](conv::StoreConfig&, sched::HostConfig& hc) { hc.stuck_ms = 5000, hc.decode_share = 1; }, 2);
            LanedModel::next_together = 1;
            LanedModel& m = static_cast<LanedModel&>(*r.model);
            m.beside = beside || shared;
            r.submit(0, p0, 8);
            r.run();
            const auto next = cat(cat(p0, toy::toy_greedy(p0, 8)), prompt_of(71, 30));   // a second turn: the state to lose
            uint64_t conv = r.store->records().at(0)->id;
            bool full = true;
            m.no_room = [&](const sm::SeqView& v) { return full && v.conv == conv; };
            if (beside) {
                r.submit(3, prompt_of(74, 12), 400);
                while (r.ev.s[3].toks.empty()) r.loop->step();
            }
            r.ev.s[0] = {};
            r.submit(0, next, 6);
            r.submit(1, prompt_of(72, 50), 6);
            r.submit(2, prompt_of(73, 45), 6);
            for (int i = 0; i < 20000 && (r.ev.s[1].finish.empty() || r.ev.s[2].finish.empty()); ++i)
                if (!r.loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
            for (int i = 1; i < 3; ++i) CHECK(r.ev.s[i].toks == toy::toy_greedy(prompt_of(71 + i, i == 1 ? 50 : 45), 6));
            CHECK(r.ev.s[0].held && r.ev.s[0].finish != "error" && m.refused_reads > 0 && (m.shared_reads > 0) == shared);
            full = false;
            r.run();
            CHECK(r.ev.s[0].error.empty() && r.ev.s[0].reused == (int64_t) p0.size() + 7 && r.ev.s[0].toks == toy::toy_greedy(next, 6));
            CHECK(m.wrong == 0 && r.loop->stats().memory_ends == 0);
        }
    {   // a step's row that is refused: the others step meanwhile
        Rig r(device, 3, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.stuck_ms = 5000; }, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        for (int i = 0; i < 3; ++i) r.submit(i, prompt_of(80 + i, 12), 60);
        while (r.ev.s[2].toks.size() < 10) r.loop->step();
        bool full = true;
        uint64_t conv = r.store->records().at(1)->id;
        m.no_room = [&](const sm::SeqView& v) { return full && v.conv == conv; };
        int ended = 0;
        for (int i = 0; i < 20000 && ended < 2; ++i) {
            r.loop->step();
            ended = 0;
            for (int s = 0; s < 3; ++s) ended += !r.ev.s[s].finish.empty();
        }
        full = false;
        r.run();
        for (int i = 0; i < 3; ++i) CHECK(r.ev.s[i].error.empty() && r.ev.s[i].toks == toy::toy_greedy(prompt_of(80 + i, 12), 60));
        CHECK(ended == 2 && m.refused_reads > 0 && m.wrong == 0 && r.loop->stats().memory_ends == 0);
    }
    for (int k = 0; k < 6; ++k) {   // never any room for several that are tried in one call: they do not wait for each other for ever
        const int chats = 2 + k / 2;
        const bool steps = k % 2;
        LanedModel::next_together = 4;
        Rig r(device, chats, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig& sc, sched::HostConfig& hc) { hc.decode_share = 1, sc.keep_bytes = 0; }, 2, 2);
        LanedModel::next_together = 1;
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.beside = true;
        if (!steps) m.no_room = [](const sm::SeqView&) { return true; };
        for (int i = 0; i < chats; ++i) r.submit(i, prompt_of(90 + i, 40), 60);
        if (steps) {
            while (r.ev.s[0].toks.size() < 5 || r.ev.s[chats - 1].toks.size() < 5) r.loop->step();
            m.no_room = [](const sm::SeqView&) { return true; };
        }
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);   // (stuck_ms is 60)
        while (!r.loop->idle() && std::chrono::steady_clock::now() < until)
            if (!r.loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
        CHECK(r.loop->idle() && m.refused_reads > 0 && r.loop->stats().memory_ends == (uint64_t) chats);
        m.no_room = {};
        r.run();
    }
    {   // short prompts read in one call: each answers once its own tokens are through, and one that is cancelled then leaves the others alone
        LanedModel::next_together = 4;
        Rig r(device, 4, 0, 8, 64, "", 40, -1, toy::kContext, nullptr, 2048, [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1; }, 2);
        LanedModel::next_together = 1;
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.beside = true, m.early = 2, m.asks = 400, m.short_most = 32;   // (no stop for the checkpoint: one call)
        for (int i = 0; i < 4; ++i) r.submit(i, prompt_of(110 + i, 20), 30);
        while (r.ev.s[1].toks.size() < 5) r.loop->step();
        CHECK(m.reading && m.shared_reads == 1 && !r.ev.s[0].toks.empty() && r.ev.s[2].toks.empty() && r.ev.s[3].toks.empty());
        r.loop->cancel(0);
        while (r.ev.s[0].finish.empty() && m.reading) r.loop->step();
        CHECK(m.reading && !r.ev.s[0].finish.empty());
        r.run();
        for (int i = 1; i < 4; ++i) CHECK(r.ev.s[i].error.empty() && r.ev.s[i].toks == toy::toy_greedy(prompt_of(110 + i, 20), 30));
        CHECK(m.wrong == 0 && m.steps_beside > 0);
    }
    for (const bool lost : {false, true}) {   // refused for good before anything ran: the chat ends, its conversation stays unless its state is unknown
        Rig r(device, 4, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048, {}, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        for (int i = 0; i < 4; ++i) r.submit(i, prompt_of(94 + i, 20), 30);
        while (r.ev.s[3].toks.size() < 5) r.loop->step();
        m.refuse_lost = lost, m.refuse_at = m.begin_calls + 1;
        r.run();
        int ended = 0;
        for (int i = 0; i < 4; ++i) {
            ended += !r.ev.s[i].error.empty();
            CHECK(!r.ev.s[i].error.empty() || r.ev.s[i].toks == toy::toy_greedy(prompt_of(94 + i, 20), 30));
        }
        CHECK(ended == 1 && m.refused_rows == 1 && r.store->records().size() == (lost ? 3u : 4u));
    }
    for (const bool steps : {false, true}) {   // no room while idle chats sit on the card: the longest idle ones leave it, one a refusal, and nobody waits
        Rig r(device, 1, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048, {}, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        std::vector<conv::Record*> idle;
        for (int i = 0; i < 5; ++i) {
            r.ev.s[0] = {};
            r.submit(0, prompt_of(60 + i, 30), 6);
            r.run();
            idle.push_back(r.store->records().back());
        }
        idle[1]->root = true;   // (a shared opening is not an idle chat)
        const auto on_card = [&] {
            int n = 0;
            for (const conv::Record* x : idle) n += x->tier == conv::Tier::device;
            return n;
        };
        CHECK(on_card() == 5);
        if (!steps) m.no_room = [&](const sm::SeqView&) { return on_card() > 3; };
        r.ev.s[0] = {};
        r.submit(0, prompt_of(69, 30), 40);
        while (r.ev.s[0].toks.size() < 5 && !r.loop->idle()) r.loop->step();
        if (steps) m.no_room = [&](const sm::SeqView&) { return on_card() > 3; };
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(prompt_of(69, 30), 40));
        CHECK(m.refused_reads == 2 && r.loop->stats().held == 0 && r.loop->stats().memory_ends == 0 && m.wrong == 0);
        CHECK(idle[0]->tier == conv::Tier::host && idle[1]->tier == conv::Tier::device && idle[2]->tier == conv::Tier::host && on_card() == 3);
        m.no_room = {}, idle[1]->root = false;
        r.ev.s[0] = {};
        r.submit(0, cat(cat(prompt_of(60, 30), toy::toy_greedy(prompt_of(60, 30), 6)), prompt_of(68, 9)), 6);
        r.run();
        CHECK(r.ev.s[0].reused >= 30 && r.ev.s[0].toks == toy::toy_greedy(cat(cat(prompt_of(60, 30), toy::toy_greedy(prompt_of(60, 30), 6)), prompt_of(68, 9)), 6));
    }
    {   // (host-small-144 item 4) two parts of one read refused for card memory while idle chats sit on it: the one park that makes the room is the only one, the other part tries again
        LanedModel::next_together = 4;
        Rig r(device, 2, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1; }, 2);
        LanedModel::next_together = 1;
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.beside = true;
        std::vector<conv::Record*> idle;
        for (int i = 0; i < 4; ++i) {
            r.ev.s[0] = {};
            r.submit(0, prompt_of(60 + i, 30), 6);
            r.run();
            idle.push_back(r.store->records().back());
        }
        const auto on_card = [&] {
            int n = 0;
            for (const conv::Record* x : idle) n += x->tier == conv::Tier::device;
            return n;
        };
        CHECK(on_card() == 4);
        m.no_room = [&](const sm::SeqView&) { return on_card() > 3; };   // (one idle chat leaving the card makes the room for both parts)
        r.ev.s[1] = {}, r.ev.s[2] = {};
        r.submit(1, prompt_of(70, 30), 6);
        r.submit(2, prompt_of(71, 30), 6);
        r.run();
        CHECK(r.ev.s[1].error.empty() && r.ev.s[1].toks == toy::toy_greedy(prompt_of(70, 30), 6));
        CHECK(r.ev.s[2].error.empty() && r.ev.s[2].toks == toy::toy_greedy(prompt_of(71, 30), 6));
        CHECK(on_card() == 3);   // (one chat left the card, not one per refused part)
        CHECK(m.wrong == 0 && r.loop->stats().memory_ends == 0);
        m.no_room = {};
        r.run();
    }
    {   // never any room, alone: it ends with the reason after stuck_ms, its conversation kept
        Rig r(device, 1, 0, 8, 64, "", 20, -1, toy::kContext, nullptr, 2048, {}, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        r.submit(0, p0, 8);
        r.run();
        m.no_room = [](const sm::SeqView&) { return true; };
        const auto next = cat(cat(p0, toy::toy_greedy(p0, 8)), prompt_of(71, 30));
        r.ev.s[0] = {};
        r.submit(0, next, 6);
        r.run();
        CHECK(r.ev.s[0].error.find("out of memory") != std::string::npos && r.loop->stats().memory_ends == 1 && r.loop->stats().held == 1);
        m.no_room = {};
        r.ev.s[0] = {};
        r.submit(0, next, 6);
        r.run();
        CHECK(r.ev.s[0].reused == (int64_t) p0.size() + 7 && r.ev.s[0].toks == toy::toy_greedy(next, 6));
    }
}

// A chat at rest gives its card memory back after idle_give_s, never earlier, and goes on from its RAM copy.
void rest_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), rest" : "host seat, rest";
    using namespace std::chrono;
    const auto p1 = prompt_of(61, 60), p2 = prompt_of(62, 30);
    for (const double give : {300.0, 0.0}) {
        auto now = steady_clock::now();
        Rig r(device, 2, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
            sc.clock = [&now] { return now; };
            hc.idle_give_s = give;
        });
        const auto on_card = [&] {
            int n = 0;
            for (const conv::Record* x : r.store->records()) n += x->tier == conv::Tier::device;
            return n;
        };
        r.submit(0, p1, 8);
        r.run();
        now += seconds(200);
        r.submit(0, p2, 8);
        r.run();
        CHECK(!r.loop->step() && on_card() == 2);
        now += seconds(99);   // 299 s and 99 s
        CHECK(!r.loop->step() && on_card() == 2);
        now += seconds(1);
        CHECK(r.loop->step() == (give > 0) && on_card() == (give > 0 ? 1 : 2) && r.store->stats().parks == (give > 0 ? 1u : 0u));
        CHECK(!r.loop->step());
        now += seconds(200);
        CHECK(r.loop->step() == (give > 0) && on_card() == (give > 0 ? 0 : 2));
        const auto next = cat(cat(p1, toy::toy_greedy(p1, 8)), prompt_of(63, 4));
        r.submit(1, next, 6);   // its next turn: from the RAM copy, nothing read again
        r.run();
        CHECK(r.ev.s[1].reused == (int64_t) next.size() - 5 && r.ev.s[1].toks == toy::toy_greedy(next, 6));
        CHECK(r.store->stats().restores == (give > 0 ? 1u : 0u));
        if (give > 0) {   // the loop's own thread wakes for it, and its quiet point follows (the experts take the room)
            std::atomic<int> at{0};
            Rig q(device, 1, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig&, sched::HostConfig& hc) {
                hc.idle_give_s = 0.05;
                hc.on_quiet = [&at] { ++at; };
            });
            std::thread t([&] { q.loop->run(); });
            q.submit(0, p1, 5);
            for (int i = 0; i < 20000 && at < 2; ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
            q.loop->quit();
            t.join();
            CHECK(at == 2 && q.store->stats().parks == 1);
        }
    }
    {   // the cache misses what the chats took: 15 s after the last answer the idle ones rest, one a turn, the newest stays
        auto now = steady_clock::now();
        bool missing = false;
        Rig r(device, 4, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
            sc.clock = [&now] { return now; };
            hc.idle_give_s = 300;
            hc.cache_short = [&] { return missing; };
        });
        const auto rested = [&](int seed) {
            for (const conv::Record* x : r.store->records())
                if (x->fed.size() >= 20 && std::equal(x->fed.begin(), x->fed.begin() + 20, prompt_of(seed, 20).begin())) return x->tier == conv::Tier::host;
            return false;
        };
        for (const int seed : {71, 72, 73}) {
            now += seconds(14);
            r.submit(0, prompt_of(seed, 20 + seed), 4);
            r.run();
        }
        now += seconds(20);
        CHECK(!r.loop->step());   // (nothing is missing)
        missing = true;
        now -= seconds(6);
        CHECK(!r.loop->step());
        now += seconds(1);
        r.submit(1, prompt_of(74, 20), 30);   // not while a row runs
        while (r.ev.s[1].toks.size() < 3) r.loop->step();
        now += seconds(16);
        r.loop->step();
        CHECK(r.store->stats().parks == 0);
        r.run();
        CHECK(!r.loop->step());
        now += seconds(15);
        CHECK(r.loop->step() && rested(71) && !rested(72) && !rested(73));
        CHECK(r.loop->step() && rested(72) && !rested(73));
        CHECK(r.loop->step() && rested(73) && !rested(74) && !r.loop->step());
    }
    {   // chats and the family's cache share one memory (Model::turn): beside an answer the chat idle longest goes to its
        // file, written first, and comes back as it was; nothing goes while a request waits or without a session folder
        auto now = steady_clock::now();
        for (const bool folder : {true, false}) {
            const std::string dir = folder ? temp_dir("turn", device) : "";
            Rig r(device, 4, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                sc.clock = [&now] { return now; };
                hc.save_delay_s = 100000;
            }, 2);
            std::vector<int32_t> again[2];
            for (const int k : {0, 1}) {
                now += seconds(1);
                r.submit(0, prompt_of(81 + k, 20 + k), 4);
                r.run();
                again[k] = r.store->records().at((size_t) k)->fed;
                again[k].insert(again[k].end(), {5, 6, 7});
            }
            conv::Record *x = r.store->records().at(0), *y = r.store->records().at(1);
            std::vector<uint64_t> gave;
            bool seen = false;
            auto& lm = static_cast<LanedModel&>(*r.model);
            lm.on_turn = [&](const sm::Model::IdleChats& c) {
                seen = c.any(30);
                if (seen) gave.push_back(c.give(30));
                return -1.0;
            };
            r.submit(1, prompt_of(83, 20), 60);
            r.loop->step();
            CHECK(!seen && gave.empty());   // (idle for a moment only)
            now += seconds(28);
            for (int i = 0; i < 3; ++i) r.loop->step();
            CHECK(!seen);
            now += seconds(1);   // (x: 30 s, y: 29 s)
            const uint64_t held = r.store->device_bytes(*x);
            r.loop->step();
            if (!folder) {
                CHECK(!seen && gave.empty() && x->tier == conv::Tier::device);
                r.run();
                continue;
            }
            CHECK(seen && gave.size() == 1 && gave[0] == 0 && x->tier == conv::Tier::device);   // its file first
            for (int i = 0; i < 2000 && x->tier == conv::Tier::device; ++i) r.loop->step(), std::this_thread::sleep_for(std::chrono::microseconds(200));
            CHECK(x->tier == conv::Tier::file && gave.back() == held && held > 0 && y->tier == conv::Tier::device);
            lm.on_turn = {};
            r.run();
            for (const int k : {0, 1}) {   // x from its file, y from its cells: as in a store where neither ever left
                Rig q(device, 4, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, {}, 2);
                q.submit(0, again[k], 8);
                q.run();
                r.submit(0, again[k], 8);
                r.run();
                CHECK(r.ev.s[0].toks.size() >= 8 && std::equal(q.ev.s[0].toks.end() - 8, q.ev.s[0].toks.end(), r.ev.s[0].toks.end() - 8));
            }
        }
        // nothing runs: the loop still gives the family its turn when it asked for one
        Rig r(device, 1, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, {}, 2);
        std::atomic<int> turns{0};
        static_cast<LanedModel&>(*r.model).on_turn = [&](const sm::Model::IdleChats&) { return ++turns, 0.002; };
        std::thread t([&] { r.loop->run(); });
        for (int i = 0; i < 20000 && turns < 20; ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
        r.loop->quit();
        t.join();
        CHECK(turns >= 20);
    }
    {   // the RAM for chats is full: the chat stays on the card, or goes to its file when that is current
        auto now = steady_clock::now();
        const std::string dir = temp_dir("rest", device);
        uint64_t need = 0;   // what the parked chat would take
        {
            Rig r(device, 1, 0);
            r.submit(0, p1, 8);
            r.run();
            need = r.store->device_bytes(*r.store->records().at(0)) + r.store->host_bytes();
        }
        for (const bool saved : {false, true}) {
            Rig r(device, 1, 0, 4, 64, saved ? dir : "", 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                sc.clock = [&now] { return now; };
                sc.keep_bytes = need - 1;
                hc.idle_give_s = 10;
                hc.save_delay_s = 1000;
            });
            r.submit(0, p1, 8);
            r.run();
            std::string err;
            conv::Record* x = r.store->records().at(0);
            CHECK(x->tier == conv::Tier::device);
            if (saved) CHECK(r.store->save(*x, err));
            now += seconds(11);
            r.loop->step();
            CHECK(x->tier == (saved ? conv::Tier::file : conv::Tier::device));
        }
        {   // tried every 15 s, and still saved in its time, by which it can go: a rest that fails moves neither the save's clock nor who the newest is
            std::filesystem::remove_all(dir);
            uint64_t keep = 0;   // both chats' checkpoints, and not the cells of one more
            {
                Rig q(device, 4, 0);
                for (const int seed : {75, 76}) q.submit(0, prompt_of(seed, 20), 4), q.run();
                keep = q.store->device_bytes(*q.store->records().at(0)) + q.store->host_bytes() - 1;
            }
            Rig r(device, 4, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                sc.clock = [&now] { return now; };
                sc.keep_bytes = keep;
                hc.idle_give_s = 120;
                hc.save_delay_s = 120;
                hc.cache_short = [] { return true; };
            });
            for (const int seed : {75, 76}) {
                now += seconds(1);
                r.submit(0, prompt_of(seed, 20), 4);
                r.run();
            }
            conv::Record *x = r.store->records().at(0), *y = r.store->records().at(1);
            const auto ended = x->idle_at, newest = y->idle_at;
            for (int i = 0; i < 119; ++i) now += seconds(1), r.loop->step();
            CHECK(x->tier == conv::Tier::device && y->tier == conv::Tier::device && x->idle_at == ended && y->idle_at == newest);
            std::string err;
            CHECK(r.store->save(*x, err) && r.store->save(*y, err));
            now -= seconds(60);   // (long before idle_give_s)
            x->kept_at = y->kept_at = {};
            r.loop->step();
            CHECK(x->tier == conv::Tier::file && y->tier == conv::Tier::device);
        }
        {   // a save that fails is tried again a delay later, and its chat does not count as the newest
            std::filesystem::remove_all(dir);
            Rig r(device, 4, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                sc.clock = [&now] { return now; };
                hc.save_delay_s = 120;
            });
            r.submit(0, prompt_of(77, 20), 4);
            r.run();
            conv::Record* x = r.store->records().at(0);
            const auto ended = x->idle_at;
            std::filesystem::remove_all(dir);
            std::ofstream(dir) << "x";   // (no folder there: every write fails)
            r.submit(1, prompt_of(78, 20), 1500);   // (an answer runs on: every turn looks for due saves)
            now += seconds(121);
            for (int i = 0; i < 200 && x->unsaved_at != now; ++i) r.loop->step(), std::this_thread::sleep_for(std::chrono::milliseconds(5));
            CHECK(x->unsaved_at == now && x->idle_at == ended && x->dirty && r.store->stats().saves == 0);
            const auto failed = now;
            now += seconds(119);
            for (int i = 0; i < 5; ++i) r.loop->step();
            CHECK(x->unsaved_at == failed && !x->save);
            std::filesystem::remove_all(dir);
            std::filesystem::create_directories(dir);
            now += seconds(2);
            for (int i = 0; i < 200 && r.store->stats().saves == 0; ++i) r.loop->step(), std::this_thread::sleep_for(std::chrono::milliseconds(5));
            CHECK(r.store->stats().saves == 1 && !x->dirty && x->idle_at == ended);
        }
        std::filesystem::remove_all(dir);
    }
}

// The session folder's disk stands still: the other chats do not.
void disk_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), disk" : "host seat, disk";
    const auto p1 = prompt_of(41, 60), p2 = prompt_of(42, 20);
    const std::string dir = temp_dir("disk", device);
    std::atomic<bool> stuck{false};
    std::atomic<int> waiting{0};
    auto set = [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
        hc.save_delay_s = 0;
        sc.io_tap = [&](bool) {
            ++waiting;
            while (stuck) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            --waiting;
        };
    };
    auto until = [](const std::function<bool()>& f) {
        for (int i = 0; i < 20000 && !f(); ++i) std::this_thread::sleep_for(std::chrono::microseconds(100));
        return f();
    };
    std::vector<int32_t> next;
    {
        Rig r(device, 2, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, set);
        r.submit(0, p1, 8);
        r.run();
        next = cat(cat(p1, r.ev.s[0].toks), prompt_of(43, 4));
        stuck = true;
        r.submit(1, p2, 200);
        CHECK(until([&] { return r.loop->step(), waiting > 0; }));   // p1's save is on its way and stands still
        r.run();
        CHECK(r.ev.s[1].toks == toy::toy_greedy(p2, 200) && r.store->stats().saves == 0);
        stuck = false;   // (the save of a chat that goes on is given up, never waited to its end)
        r.submit(2, next, 6);
        r.run();
        CHECK(r.ev.s[2].reused == (int64_t) next.size() - 5 && r.ev.s[2].toks == toy::toy_greedy(next, 6));
        r.store->save_all();
        next = cat(cat(next, r.ev.s[2].toks), prompt_of(44, 4));
    }
    {   // its file comes back slowly: only its own request waits
        Rig r(device, 2, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, set);
        CHECK(r.store->records().size() == 2);
        stuck = true;
        r.submit(0, next, 6);
        r.submit(1, prompt_of(45, 12), 200);
        for (int i = 0; i < 400 && r.ev.s[1].finish.empty(); ++i) r.loop->step();
        CHECK(r.ev.s[1].toks == toy::toy_greedy(prompt_of(45, 12), 200) && r.ev.s[0].toks.empty());
        stuck = false;
        r.run();
        CHECK(r.ev.s[0].reused == (int64_t) next.size() - 5 && r.ev.s[0].toks == toy::toy_greedy(next, 6));
        CHECK(r.store->stats().loads == 1);
        r.store->save_all();
    }
    for (const int savers : {1, 1 << 30}) {   // engines that save to one disk at once: each allows the time of all
        Rig r(device, 1, 0, 4, 64, dir + "-savers", 7, -1, toy::kContext, nullptr, 2048,
              [&](conv::StoreConfig& sc, sched::HostConfig& hc) { hc.save_delay_s = 100, sc.savers = savers; });
        r.submit(0, p1, 8);
        r.run();
        CHECK(r.store->exit_save_s() == (savers == 1 ? 10.0 : 600.0));   // (exit_save_budget_s's bounds)
    }
    for (const int how : {0, 1, 2}) {   // turn saves: only between answers; not of short chats; and no save at the exit
        std::error_code ec;
        const std::string d = dir + "-quiet";
        std::filesystem::remove_all(d, ec);
        Rig r(device, 2, 0, 4, 64, d, 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig&, sched::HostConfig& hc) {
            hc.save_delay_s = 0;
            hc.save_quiet = how == 1;
            hc.save_min_tokens = how == 2 ? 100 : 0;
        });
        r.submit(0, p1, 8);     // 68 tokens at its end
        r.submit(1, p2, 200);
        while (r.ev.s[0].finish.empty()) r.loop->step();
        const conv::Record* x = nullptr;
        for (const conv::Record* c : r.store->records())
            if (!c->busy) x = c;
        CHECK(x != nullptr);
        for (int i = 0; i < 5; ++i) r.loop->step();
        CHECK(r.ev.s[1].finish.empty() && (x->save != nullptr || !x->dirty) == (how == 0));
        r.run();
        std::thread t([&] { r.loop->run(); });   // (at rest the loop's own thread begins it)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        r.loop->quit();
        t.join();
        r.store->save_all(/*under_way_only=*/true);
        CHECK(x->dirty == (how == 2));
        std::filesystem::remove_all(d, ec);
    }
    {   // the day's write budget: the save that passes it is the last at a turn; the end still writes
        std::error_code ec;
        const std::string d = dir + "-budget";
        std::filesystem::remove_all(d, ec);
        Rig r(device, 2, 0, 4, 64, d, 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
            hc.save_delay_s = 0;
            sc.write_budget = 1;
        });
        r.submit(0, p1, 8);
        r.submit(1, p2, 200);   // (turn saves begin beside it)
        while (r.ev.s[0].finish.empty()) r.loop->step();
        for (int i = 0; i < 20 && !r.store->stats().saves; ++i) {
            r.loop->step();
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        CHECK(r.store->stats().saves == 1 && r.ev.s[1].finish.empty());
        r.ev.s[0].finish.clear();
        r.submit(0, cat(cat(p1, toy::toy_greedy(p1, 8)), prompt_of(20, 5)), 8);
        while (r.ev.s[0].finish.empty()) r.loop->step();
        for (int i = 0; i < 5; ++i) r.loop->step();
        CHECK(r.ev.s[1].finish.empty() && r.store->stats().saves == 1 && !r.store->io_pending());
        r.run();
        r.store->save_all();
        CHECK(r.store->stats().saves > 1);
        std::filesystem::remove_all(d, ec);
    }
    {   // cancelled while its file is read: the conversation stays, the next request has it
        Rig r(device, 1, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, set);
        const auto again = cat(cat(next, toy::toy_greedy(next, 6)), prompt_of(46, 3));
        stuck = true;
        r.submit(0, again, 6);
        for (int i = 0; i < 5; ++i) r.loop->step();
        r.loop->cancel(0);
        r.loop->step();
        CHECK(r.ev.s[0].finish == "cancel" && r.loop->idle());
        stuck = false;
        r.submit(1, again, 6);
        r.run();
        CHECK(r.ev.s[1].reused == (int64_t) again.size() - 4 && r.ev.s[1].toks == toy::toy_greedy(again, 6));
    }
    {   // the loop's own thread, asleep between the threads' news: the save lands without another request
        Rig r(device, 1, 0, 4, 64, "", 7);
        Rig q(device, 1, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.save_delay_s = 0; });
        const auto files = [&] {
            int n = 0;
            std::error_code ec;
            for (const auto& e : std::filesystem::directory_iterator(dir, ec)) n += e.path().extension() == ".sgcv";
            return n;
        };
        const int before = files();
        std::thread t([&] { q.loop->run(); });
        q.submit(0, prompt_of(47, 40), 5);
        CHECK(until([&] { return files() > before; }));
        q.loop->quit();
        t.join();
    }
    std::filesystem::remove_all(dir);
}

void cases(bool device) {
    g_seat = device ? "device seat (gpu::fake)" : "host seat";
    const auto p1 = prompt_of(1, 23), p2 = prompt_of(2, 40);
    {   // greedy, then the same with drafting
        Rig a(device, 2, 0), b(device, 2, 3);
        a.submit(0, p1, 30);
        b.submit(0, p1, 30);
        a.run();
        b.run();
        CHECK(a.ev.s[0].toks == toy::toy_greedy(p1, 30));
        CHECK(b.ev.s[0].toks == toy::toy_greedy(p1, 30));
        CHECK(a.ev.s[0].finish == "length");
        CHECK(b.ev.s[0].accepted > 0 && b.ev.s[0].accepted < b.ev.s[0].offered);
        CHECK(b.loop->stats().steps < a.loop->stats().steps);
        std::fprintf(stderr, "[%s] greedy: %llu steps plain, %llu drafting (accepted %lld / %lld)\n", g_seat,
                     (unsigned long long) a.loop->stats().steps, (unsigned long long) b.loop->stats().steps,
                     (long long) b.ev.s[0].accepted, (long long) b.ev.s[0].offered);
    }
    {   // the picker's rows and the host's in one step: the same tokens, greedy and sampled; a dead picker: the host's
        for (const bool broken : {false, true}) {
            TestPicker k;
            k.broken = broken;
            Rig a(device, 2, 3), b(device, 2, 3, 4, 64, "", 7, -1, toy::kContext, &k);
            for (Rig* r : {&a, &b}) {
                r->submit(0, p1, 40);
                r->submit(1, p2, 40, -1, 0.9, 77);
                r->run();
            }
            CHECK(a.ev.s[0].toks == b.ev.s[0].toks && a.ev.s[1].toks == b.ev.s[1].toks);
            CHECK(b.ev.s[1].toks.size() == 40);
            const auto& st = b.loop->stats();
            CHECK(k.reserved == 1 && k.calls > 0 && st.picks_host > 0 && st.picks_differ == 0);
            CHECK(broken ? st.picks_card == 0 : st.picks_card > st.picks_host);
            CHECK(a.loop->stats().picks_card == 0);
        }
    }
    {   // two rows in one step; a third waits for a row
        Rig r(device, 2, 3);
        r.submit(0, p1, 40);
        r.submit(1, p2, 40);
        r.submit(2, prompt_of(3, 9), 10);
        r.run();
        CHECK(r.ev.s[0].toks == toy::toy_greedy(p1, 40));
        CHECK(r.ev.s[1].toks == toy::toy_greedy(p2, 40));
        CHECK(r.ev.s[2].toks == toy::toy_greedy(prompt_of(3, 9), 10));
        CHECK(r.ev.s[2].waited);
        CHECK(r.loop->stats().max_rows_seen == 2);
    }
    // steps under way at once: every chat's tokens as alone, joins, a stop and a read beside them, a step that fails
    for (const int lanes : {2, 3})
        for (const int how : {0, 1, 2, 3}) {   // 2: a chat keeps its lane
            const bool slow = how & 1;
            auto rig = [&](int rows) {
                return std::make_unique<Rig>(device, rows, 3, 8, 64, "", 7, -1, toy::kContext, nullptr, 2048,
                                             [&](conv::StoreConfig&, sched::HostConfig& hc) { hc.keep_lanes = (how & 2) != 0; }, lanes);
            };
            auto of = [&](Rig& r) -> LanedModel& { return static_cast<LanedModel&>(*r.model); };
            auto a = rig(5);
            of(*a).slow = slow;
            for (int i = 0; i < 5; ++i) a->submit(i, prompt_of(30 + i, 9 + 11 * i), 80 + 6 * i, -1, i % 2 ? 0.9 : 0, 100 + i);
            for (int i = 0; i < 9; ++i) a->loop->step();
            a->loop->cancel(3);
            a->submit(5, prompt_of(40, 90), 20);
            a->run();
            for (int i = 0; i < 6; ++i) {   // each one alone, one step at a time
                Rig one(device, 1, 0);
                one.submit(0, i < 5 ? prompt_of(30 + i, 9 + 11 * i) : prompt_of(40, 90), i < 5 ? 80 + 6 * i : 20, -1,
                           i < 5 && i % 2 ? 0.9 : 0, 100 + i);
                one.run();
                const auto &got = a->ev.s[i].toks, &want = one.ev.s[0].toks;
                CHECK(got.size() <= want.size() && std::equal(got.begin(), got.end(), want.begin()));
                CHECK(a->ev.s[i].finish == (i == 3 ? "cancel" : "length") && (i == 3) == (got.size() < want.size()));
            }
            CHECK(of(*a).wrong == 0 && of(*a).most == lanes && of(*a).under.empty());
            CHECK(a->loop->stats().max_rows_seen <= (5 + lanes - 1) / lanes);   // an even share
            auto b = rig(4);   // a lone chat: one lane, the same path
            b->submit(0, p1, 30);
            b->run();
            CHECK(b->ev.s[0].toks == toy::toy_greedy(p1, 30) && of(*b).most == 1 && of(*b).wrong == 0);
            auto f = rig(4);   // the failed step's chats end, the other lane's go on
            of(*f).slow = slow;
            of(*f).fail_at = 6;
            for (int i = 0; i < 4; ++i) f->submit(i, prompt_of(50 + i, 12), 30);
            f->run();
            int ended = 0;
            for (int i = 0; i < 4; ++i) {
                if (f->ev.s[i].finish == "error") ++ended;
                else CHECK(f->ev.s[i].toks == toy::toy_greedy(prompt_of(50 + i, 12), 30));
            }
            CHECK(ended >= 1 && ended < 4 && of(*f).wrong == 0);
            auto g = rig(6);   // no memory for one row's growth: that chat alone ends, with the reason
            of(*g).slow = slow;
            of(*g).refuse_at = 6;
            for (int i = 0; i < 6; ++i) g->submit(i, prompt_of(50 + i, 12), 30);
            g->run();
            ended = 0;
            for (int i = 0; i < 6; ++i) {
                const Rec::S& c = g->ev.s[i];
                ended += !c.error.empty();
                CHECK(c.error.empty() ? c.toks == toy::toy_greedy(prompt_of(50 + i, 12), 30) : c.error.find("no VRAM is left") != std::string::npos);
            }
            CHECK(ended == 1 && of(*g).refused_rows == 1 && of(*g).wrong == 0 && of(*g).under.empty());
        }
    for (const int chats : {1, 2, 3, 4, 5}) {   // two groups only with two chats each; below that one holds them all
        Rig r(device, 5, 3, 8, 64, "", 7, -1, toy::kContext, nullptr, 2048, {}, 2, 2);
        for (int i = 0; i < chats; ++i) r.submit(i, prompt_of(60 + i, 7), 30);
        r.run();
        for (int i = 0; i < chats; ++i) CHECK(r.ev.s[i].toks == toy::toy_greedy(prompt_of(60 + i, 7), 30));
        const LanedModel& m = static_cast<LanedModel&>(*r.model);
        CHECK(m.wrong == 0 && m.most == (chats < 4 ? 1 : 2));
        CHECK(r.loop->stats().max_rows_seen <= 3);
    }
    {   // cancel one row mid-decode: the other goes on
        Rig r(device, 2, 0);
        r.submit(0, p1, 200);
        r.submit(1, p2, 30);
        for (int i = 0; i < 12; ++i) r.loop->step();
        r.loop->cancel(0);
        r.run();
        CHECK(r.ev.s[0].finish == "cancel");
        CHECK(r.ev.s[0].toks.size() < 200);
        const auto ref = toy::toy_greedy(p1, 200);
        CHECK(std::equal(r.ev.s[0].toks.begin(), r.ev.s[0].toks.end(), ref.begin()));
        CHECK(r.ev.s[1].toks == toy::toy_greedy(p2, 30));
        // a late cancel of a finished handle, then a new request on that handle in the same drain: it runs
        r.loop->cancel(1);
        r.submit(1, p1, 5);
        r.run();
        CHECK(r.ev.s[1].finish == "length");
    }
    {   // continuation: the next turn reuses the whole history; an edited reply reuses the checkpoint
        Rig r(device, 2, 3);
        r.submit(0, p1, 12);
        r.run();
        const auto reply = r.ev.s[0].toks;
        const auto t2 = cat(cat(p1, reply), prompt_of(4, 5));
        r.submit(1, t2, 12);
        r.run();
        CHECK(r.ev.s[1].mode == "continue");
        CHECK(r.ev.s[1].reused == (int64_t) (p1.size() + reply.size() - 1));   // the last reply token was not fed
        CHECK(r.ev.s[1].toks == toy::toy_greedy(t2, 12));
        auto edited = r.ev.s[1].toks;   // the client re-renders turn 2's reply differently
        edited[2] = (edited[2] + 5) % toy::kVocab;
        const auto t3 = cat(cat(t2, edited), prompt_of(5, 4));
        r.submit(2, t3, 12);
        r.run();
        CHECK(r.ev.s[2].reused == (int64_t) t2.size() - 1);   // the checkpoint: one before the prompt's end
        CHECK(r.ev.s[2].toks == toy::toy_greedy(t3, 12));
        CHECK(r.ev.s[2].error.empty());
    }
    {   // F5: the checkpoint before the prompt's last turn start - a next turn whose template re-renders the
        // previous reply's header reuses the history up to it; a regenerate reuses all but the last token
        const int32_t T = 250;
        Rig r(device, 1, 3, 4, 64, "", 7, T);
        const auto sys = prompt_of(20, 40), u1 = prompt_of(21, 9), u2 = prompt_of(22, 6);
        const auto turn1 = cat(cat(cat(cat(sys, {T}), u1), {T, 65, 66}), {});   // ... <T> assistant <think>
        r.submit(0, turn1, 10);
        r.run();
        const auto reply = r.ev.s[0].toks;
        // the next request renders turn 1's reply without the <think> (66) its generation prompt had
        const auto turn2 = cat(cat(cat(cat(cat(cat(sys, {T}), u1), {T, 65}), reply), cat({T}, u2)), {T, 65, 66});
        r.submit(1, turn2, 8);
        r.run();
        CHECK(r.ev.s[1].reused == (int64_t) (sys.size() + 1 + u1.size()));   // up to turn 1's last <T>
        CHECK(r.ev.s[1].toks == toy::toy_greedy(turn2, 8));
        r.submit(2, turn2, 8);   // a regenerate: the same prompt again
        r.run();
        CHECK(r.ev.s[2].reused == (int64_t) turn2.size() - 3);   // up to its last <T>
        CHECK(r.ev.s[2].toks == toy::toy_greedy(turn2, 8));
        Rig q(device, 1, 3);   // no turn token: a regenerate reuses all but the prompt's last token
        q.submit(0, p2, 6);
        q.run();
        q.submit(1, p2, 6, -1, 0.9, 7);
        q.run();
        CHECK(q.ev.s[1].reused == (int64_t) p2.size() - 1);
        CHECK(q.ev.s[1].error.empty() && q.ev.s[1].toks.size() == 6);
    }
    {   // the shared opening: root_scan's positions
        const int32_t T = 250;
        auto at = [&](std::vector<int32_t> p, int64_t least = 1) { return conv::root_scan(p, T, least); };
        CHECK(at({T, 1, 9, 9, T, 2, 9, T, 3}) == 4);
        CHECK(at({7, T, 1, 9, 9, T, 2, 9}) == 5);         // a BOS before the first turn
        CHECK(at({T, 1, 9, T, 1, 9, T, 2, 9}) == 6);      // two system turns
        CHECK(at({7, 8, 9, 9, T, 2, 9}) == 4);            // the opening is no turn (Mistral's shape)
        CHECK(at({T, 1, 9, 9, T, 2, 9}, 5) == -1);        // too short to keep
        CHECK(at({T, 1, 9, 9}) == -1 && at({9, 9}) == -1 && at({T}) == -1 && at({}) == -1);
        CHECK(conv::root_scan(std::vector<int32_t>{T, 1, 9, T, 2}, -1, 1) == -1);
    }
    {   // a new chat takes the shared opening of an earlier one, whatever became of that one
        const int32_t T = 250;
        auto low = [](std::vector<int32_t> p) {
            for (int32_t& t : p) t %= 240;
            return p;
        };
        auto chat = [&](int sys, int user, int n = 60) {
            return cat(cat(cat({T, 1}, low(prompt_of(sys, n))), cat({T, 2}, low(prompt_of(user, 15)))), {T, 3});
        };
        auto rig = [&](int rows, std::string dir = "", int keep = 64) {
            return std::make_unique<Rig>(device, rows, 3, 4, keep, dir, 7, T, toy::kContext, nullptr, 32);
        };
        const auto a = chat(20, 21), b = chat(20, 22), c = chat(20, 23), other = chat(30, 21);
        const int64_t k = 62;
        {
            auto r = rig(2);
            r->submit(0, a, 12);
            r->run();
            CHECK(r->ev.s[0].reused == 0 && r->store->stats().roots == 1);
            r->submit(1, b, 12);
            r->run();
            CHECK(r->ev.s[1].reused == k && r->ev.s[1].toks == toy::toy_greedy(b, 12));
            r->submit(2, other, 12);   // another system prompt: its own
            r->run();
            CHECK(r->ev.s[2].reused == 0 && r->ev.s[2].toks == toy::toy_greedy(other, 12));
            CHECK(r->store->stats().roots == 2 && r->store->stats().root_uses == 1);
            const auto next = cat(cat(b, r->ev.s[1].toks), {T, 2, 5, T, 3});   // the chat over it goes on as any
            r->submit(3, next, 12);
            r->run();
            CHECK(r->ev.s[3].reused == (int64_t) b.size() + 11 && r->ev.s[3].toks == toy::toy_greedy(next, 12));
            for (conv::Record* x : r->store->records())   // the donor (and every chat) gone
                if (!x->root) r->store->drop(*x);
            r->submit(4, c, 12);
            r->run();
            CHECK(r->ev.s[4].reused == k && r->ev.s[4].toks == toy::toy_greedy(c, 12));
            r->mem->bad_copies = 1;   // the copy fails: read anew
            r->submit(5, a, 12);
            r->run();
            CHECK(r->ev.s[5].reused == 0 && r->ev.s[5].toks == toy::toy_greedy(a, 12) && r->ev.s[5].error.empty());
            for (int s = 40; s < 52; ++s) r->submit(s, chat(s, 21), 2);   // more openings than are kept
            r->run();
            int roots = 0;
            for (const conv::Record* x : r->store->records()) roots += x->root;
            CHECK(roots == 8);
        }
        {   // two chats at once: the opening is read once
            auto r = rig(2);
            r->submit(0, a, 12);
            r->submit(1, b, 12);
            r->run();
            CHECK(r->ev.s[0].reused == 0 && r->ev.s[1].reused == k);
            CHECK(r->ev.s[0].toks == toy::toy_greedy(a, 12) && r->ev.s[1].toks == toy::toy_greedy(b, 12));
            CHECK(r->loop->stats().prefill_tokens == a.size() + b.size() - (size_t) k);
        }
        {   // ... and its reader cancelled half way: the other reads it itself
            auto r = rig(2);
            r->submit(0, a, 12);
            r->submit(1, b, 12);
            for (int i = 0; i < 3; ++i) r->loop->step();
            r->loop->cancel(0);
            r->run();
            CHECK(r->ev.s[0].finish == "cancel" && r->ev.s[1].reused == 0);
            CHECK(r->ev.s[1].toks == toy::toy_greedy(b, 12));
        }
        {   // the opening survives a restart, and room for one conversation in memory
            const std::string dir = (std::filesystem::temp_directory_path() /
                                     ("host_loop_test-root-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
            std::filesystem::remove_all(dir);
            {
                auto r = rig(1, dir, 1);
                r->submit(0, a, 6);
                r->run();
                r->submit(1, other, 6);
                r->run();
                r->store->save_all();
            }
            auto r = rig(1, dir, 1);
            r->submit(0, c, 12);
            r->run();
            CHECK(r->ev.s[0].reused == k && r->ev.s[0].toks == toy::toy_greedy(c, 12));
            std::filesystem::remove_all(dir);
        }
        {   // chat-restore-fix-145 (Finding 1.1): a chat over the shared opening when the opening's places do
            // not fit - the room runs out between the two - beside a chat held for its own cells.  The row
            // waiting on the opening's queued read holds (as open()'s does), and when nothing can make room it
            // reads its prompt without the opening instead of waiting for ever: both chats end, in bounded
            // time.  Before the fix the waiting row spun without holding and stopped the stuck clock of every
            // other held chat (hold()'s runs check counted it running).
            const std::string dir = (std::filesystem::temp_directory_path() /
                                     ("host_loop_test-rootfix-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
            std::filesystem::remove_all(dir);
            {
                auto r = rig(1, dir, 4);
                r->submit(0, a, 6);
                r->run();
                CHECK(r->store->stats().roots == 1);
                r->store->save_all();
            }
            {
                Rig r(device, 2, 0, 4, 4, dir, 7, T, toy::kContext, nullptr, 32,
                      [](conv::StoreConfig& sc, sched::HostConfig&) { sc.restore_direct = true; });
                // (the room for exactly one new conversation's places - the toy state's four allocations:
                //  the opening's take_places, which needs four more, and every later allocation are refused)
                r.mem->alloc_budget = 4;
                r.submit(0, b, 6);       // (over the opening: its places cannot be taken - the read is queued)
                r.submit(1, other, 6);   // (and one held for its own cells: its create is refused)
                r.run(20000);            // (bounded: both chats end)
                CHECK(!r.ev.s[0].finish.empty() || !r.ev.s[0].error.empty());
                CHECK(!r.ev.s[1].finish.empty() || !r.ev.s[1].error.empty());
                CHECK(r.loop->stats().memory_ends == 2);   // (the stuck clock ended both: nothing spun for ever)
            }
            std::filesystem::remove_all(dir);
        }
        for (int how = 0; how < 3; ++how) {   // the folder's disk: room; short, two old files leave; short beyond them all
            const std::string dir = (std::filesystem::temp_directory_path() /
                                     ("host_loop_test-cap-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
            std::filesystem::remove_all(dir);
            {
                auto r = rig(1, dir);
                r->submit(0, a, 6);
                r->submit(1, other, 6);
                r->run();
                r->store->save_all();
            }
            uint64_t held = 0;
            for (const auto& e : std::filesystem::directory_iterator(dir)) held += e.file_size();
            auto used = [&] {
                uint64_t n = 0;
                for (const auto& e : std::filesystem::directory_iterator(dir)) n += e.file_size();
                return n;
            };
            Rig r(device, 1, 3, 4, 64, dir, 7, T, toy::kContext, nullptr, 32, [&](conv::StoreConfig& sc, sched::HostConfig&) {
                sc.dir_keep_free = how == 2 ? 1ull << 40 : 1000;
                sc.disk_free = [&, how] { return how == 0 ? 1ull << 30 : 1000 + held - used(); };
            });
            CHECK(r.store->records().size() == 4);
            r.submit(0, prompt_of(3, 20), 4);
            r.run();
            r.store->save_all();
            int files = 0, mem = 0;
            for (const conv::Record* x : r.store->records()) (x->tier == conv::Tier::file ? files : mem) += 1;
            const bool written = !r.store->records().empty() && !r.store->records().back()->dirty;
            CHECK(mem == 1 && written == (how != 2));
            CHECK(how == 1 ? files >= 1 && files < 4 : files == 4);   // (a write that cannot fit deletes nothing)
            if (how == 1) CHECK(used() <= held);
            std::filesystem::remove_all(dir);
        }
        {   // a short opening is not kept
            Rig r(device, 1, 3, 4, 64, "", 7, T, toy::kContext, nullptr, 100);
            r.submit(0, a, 4);
            r.run();
            CHECK(r.store->stats().roots == 0);
        }
    }
    {   // park + restore: resident 1, two conversations taking turns
        Rig r(device, 1, 2, /*resident=*/1);
        std::vector<int32_t> h[2] = {p1, p2};
        int slot = 0;
        for (int turn = 0; turn < 3; ++turn)
            for (int c = 0; c < 2; ++c) {
                r.submit(slot, h[c], 9);
                r.run();
                CHECK(r.ev.s[slot].toks == toy::toy_greedy(h[c], 9));
                CHECK(turn == 0 || r.ev.s[slot].reused > 0);
                h[c] = cat(cat(h[c], r.ev.s[slot].toks), prompt_of(slot + 7, 3));
                ++slot;
            }
        CHECK(r.store->stats().parks >= 4 && r.store->stats().restores >= 4);
        std::fprintf(stderr, "[%s] park: %llu parks, %llu restores, %llu grows\n", g_seat,
                     (unsigned long long) r.store->stats().parks, (unsigned long long) r.store->stats().restores,
                     (unsigned long long) r.store->stats().grows);
    }
    {   // the session dir: keep 1 saves the older one, a restart reads the dir, the continuation comes from the file
        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("host_loop_test-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
        std::filesystem::remove_all(dir);
        std::vector<int32_t> next;
        {
            Rig r(device, 1, 0, 4, /*keep=*/1, dir);
            r.submit(0, p1, 8);
            r.run();
            next = cat(cat(p1, r.ev.s[0].toks), prompt_of(9, 4));
            r.submit(1, p2, 8);
            r.run();
            r.store->wait_io();
            CHECK(r.store->stats().saves >= 1);
            r.store->save_all();
        }
        Rig r(device, 1, 0, 4, 1, dir);
        CHECK(r.store->records().size() == 2);
        r.submit(0, next, 10);
        r.run();
        CHECK(r.ev.s[0].reused == (int64_t) next.size() - 4 - 1);
        CHECK(r.ev.s[0].toks == toy::toy_greedy(next, 10));
        CHECK(r.store->stats().loads == 1);
        std::filesystem::remove_all(dir);
    }
#if !defined(_WIN32)   // (chat-restore-direct-145 step 5's D-060 line is read from a pipe between steps -
    // POSIX-only, as the draft-line case's capture; the Windows build does not compile the tests)
    {   // chat-restore-direct-145 step 5 (D-060): a chat whose conversation never comes back - no room for
        // its places, nothing left to give, no other answer running - is read again from its prompt instead
        // of ending with an error: the save is a cache.  Its file stays; the new chat answers whole.
        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("host_loop_test-direct-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
        std::filesystem::remove_all(dir);
        std::vector<int32_t> next;
        {
            Rig r(device, 1, 0, 4, 4, dir);
            r.submit(0, p1, 8);
            r.run();
            next = cat(cat(p1, r.ev.s[0].toks), prompt_of(9, 4));
            r.store->save_all();
        }
        {   // (the control, over the same folder: without the switch the row ends with the reason)
            Rig r(device, 1, 0, 4, 4, dir);
            r.mem->alloc_budget = 0;   // (no room for the conversation's places - and for nothing else either)
            r.submit(0, next, 10);
            r.run();
            CHECK(!r.ev.s[0].error.empty());
            CHECK(r.loop->stats().memory_ends == 1);
        }
        {
            Rig r(device, 1, 0, 4, 4, dir, 7, -1, toy::kContext, nullptr, 2048,
                  [](conv::StoreConfig& sc, sched::HostConfig&) { sc.restore_direct = true; });
            r.mem->alloc_budget = 0;
            r.submit(0, next, 10);
            // (the D-060 line is the signal: it is printed inside the step where the stuck clock ends the
            //  wait - the room is found for a NEW chat right after it, never for the restore)
            std::string text;
            bool seen = false;
            std::fflush(stderr);
            int fds[2] = {-1, -1};
            const int saved = dup(STDERR_FILENO);
            if (pipe(fds) == 0 && saved >= 0) {
                dup2(fds[1], STDERR_FILENO);
                close(fds[1]);
                fcntl(fds[0], F_SETFL, O_NONBLOCK);
                for (int i = 0; i < 3000 && !seen && !r.loop->idle(); ++i) {
                    r.loop->step();
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    char buf[4096];
                    ssize_t got;
                    while ((got = ::read(fds[0], buf, sizeof(buf))) > 0) text.append(buf, (size_t) got);
                    seen = text.find("the save is a cache") != std::string::npos;
                }
                std::fflush(stderr);
                dup2(saved, STDERR_FILENO);
            }
            if (saved >= 0) close(saved);
            if (fds[0] >= 0) close(fds[0]);
            CHECK(seen);   // (the line said it: the chat is read again from its prompt)
            r.mem->alloc_budget = -1;   // (room for a new chat - found after the re-read, never for the restore)
            r.run();
            CHECK(r.ev.s[0].error.empty());
            CHECK(r.ev.s[0].reused == 0);   // (a new chat: the prompt is read from the start)
            CHECK(r.ev.s[0].toks == toy::toy_greedy(next, 10));
            int files = 0;
            for (const conv::Record* x : r.store->records())
                if (x->tier == conv::Tier::file) ++files;
            CHECK(files >= 1);   // (the save is a cache: its file stays)
        }
        std::filesystem::remove_all(dir);
    }
#endif
    {   // a device lost in a later turn: the chat's last save stays, and it comes back from it after the restart; a failed
        // read on a device that answers takes the save along, as ever
        for (const bool sticky : {false, true})
            for (const bool read : {false, true}) {
                const std::string dir = (std::filesystem::temp_directory_path() /
                                         ("host_loop_test-lost-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
                std::filesystem::remove_all(dir);
                std::vector<int32_t> next;
                {
                    Rig r(device, 1, 0, 4, 4, dir);
                    r.submit(0, p1, 8);
                    r.run();
                    next = cat(cat(p1, r.ev.s[0].toks), prompt_of(9, 4));
                    r.store->save_all();
                    toy::faults() = toy::Faults{read ? 0 : 2, sticky, false, read};
                    r.submit(1, next, 10);
                    r.run();
                    CHECK(r.ev.s[1].finish == "error" && r.ev.lost_msg.empty() == !sticky);
                }
                toy::faults() = toy::Faults{};
                Rig r(device, 1, 0, 4, 4, dir);
                CHECK(r.store->records().size() == (sticky ? 1u : 0u));
                r.submit(0, next, 10);
                r.run();
                CHECK(r.ev.s[0].reused == (sticky ? (int64_t) next.size() - 4 - 1 : 0));
                CHECK(r.ev.s[0].toks == toy::toy_greedy(next, 10));
                std::filesystem::remove_all(dir);
            }
    }
    {   // F3: the reply-start checkpoint survives a restart (an edited reply after it reuses the checkpoint)
        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("host_loop_test-ck-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
        std::filesystem::remove_all(dir);
        std::vector<int32_t> reply;
        {
            Rig r(device, 1, 0, 4, 4, dir);
            r.submit(0, p1, 8);
            r.run();
            reply = r.ev.s[0].toks;
            r.store->save_all();
        }
        Rig r(device, 1, 0, 4, 4, dir);
        reply[1] = (reply[1] + 3) % toy::kVocab;
        const auto t2 = cat(cat(p1, reply), prompt_of(11, 3));
        r.submit(0, t2, 6);
        r.run();
        CHECK(r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].reused == (int64_t) p1.size() - 1);
        CHECK(r.ev.s[0].toks == toy::toy_greedy(t2, 6));
        std::filesystem::remove_all(dir);
    }
    {   // F6: a memory shortage while a saved conversation comes back keeps it (file and parked bytes)
        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("host_loop_test-sh-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
        std::filesystem::remove_all(dir);
        std::vector<int32_t> next[2];
        {
            Rig r(device, 1, 0, 4, 4, dir);
            r.submit(0, p1, 8);
            r.run();
            next[0] = cat(cat(p1, r.ev.s[0].toks), prompt_of(12, 3));
            r.store->save_all();
        }
        {
            Rig r(device, 1, 0, 4, 4, dir);   // the file tier
            r.mem->short_ = true;
            r.submit(0, next[0], 4);
            r.run();
            CHECK(r.ev.s[0].finish == "error" && r.ev.s[0].held);   // it waited, nothing came: the conversation stays
            r.mem->short_ = false;
            CHECK(r.store->records().size() == 1 && r.store->records()[0]->tier == conv::Tier::host);
            r.submit(1, next[0], 4);
            r.run();
            CHECK(r.ev.s[1].reused == (int64_t) next[0].size() - 3 - 1);
            CHECK(r.ev.s[1].toks == toy::toy_greedy(next[0], 4));
        }
        {
            Rig r(device, 1, 0, /*resident=*/1, 4, "");   // the host tier: a parked conversation
            r.submit(0, p1, 8);
            r.run();
            next[0] = cat(cat(p1, r.ev.s[0].toks), prompt_of(13, 3));
            r.submit(1, p2, 8);
            r.run();
            next[1] = cat(cat(p2, r.ev.s[1].toks), prompt_of(14, 3));
            r.submit(2, next[1], 2);   // p2 resident, p1 parked
            r.run();
            r.mem->bad_copies = 1;     // p1's bytes do not go back: the record stays parked
            r.submit(3, next[0], 4);
            r.run();
            CHECK(r.ev.s[3].reused == 0);
            CHECK(r.store->records().size() == 3);   // p1's parked record stays beside the one read anew
            bool kept = false;
            for (conv::Record* x : r.store->records())
                kept |= x->tier == conv::Tier::host && x->fed.size() == next[0].size() - 4;
            CHECK(kept);
        }
        std::filesystem::remove_all(dir);
    }
    if (conv::log_supported()) {   // the newest save of a chat's file is damaged: its next turn goes on from the save before it
        const std::string dir = temp_dir("older", device);
        const auto grow = [&](const std::vector<int32_t>& p) {
            Rig r(device, 1, 0, 4, 64, dir);
            r.submit(0, p, 8);
            r.run();
            CHECK(r.ev.s[0].toks == toy::toy_greedy(p, 8));
            r.store->save_all();
            return r.ev.s[0].reused;
        };
        const auto t2 = cat(cat(p1, toy::toy_greedy(p1, 8)), prompt_of(16, 9));
        const auto t3 = cat(cat(t2, toy::toy_greedy(t2, 8)), prompt_of(17, 9));
        grow(p1);
        CHECK(grow(t2) == (int64_t) t2.size() - 10);
        for (const auto& e : std::filesystem::directory_iterator(dir)) {
            conv::LogFile f;
            conv::LogCommit c;
            std::string err;
            uint8_t b = 0;
            CHECK(f.open(e.path().string(), true) && conv::log_open(f, c, err) && c.seq == 2 && f.read(&b, 1, c.off - 1));
            b ^= 1;
            CHECK(f.write(&b, 1, c.off - 1));
        }
        CHECK(grow(t3) == (int64_t) t2.size() - 10);
        std::filesystem::remove_all(dir);
    }
    {   // F10: a corrupt session file (a huge blob length; a blob shorter than its part) is refused, never
        // allocated or restored: the request reads anew
        for (int how = 0; how < 2; ++how) {
            const std::string dir = (std::filesystem::temp_directory_path() /
                                     ("host_loop_test-bad-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
            std::filesystem::remove_all(dir);
            std::vector<int32_t> next;
            {
                Rig r(device, 1, 0, 4, 4, dir, 7, -1, toy::kContext, nullptr, 2048, [](conv::StoreConfig& sc, sched::HostConfig&) { sc.append = false; });
                r.submit(0, p1, 8);
                r.run();
                next = cat(cat(p1, r.ev.s[0].toks), prompt_of(15, 3));
                r.store->save_all();
            }
            std::filesystem::path f;
            for (const auto& e : std::filesystem::directory_iterator(dir)) f = e.path();
            std::vector<char> b;
            {
                std::ifstream in(f, std::ios::binary);
                b.assign(std::istreambuf_iterator<char>(in), {});
            }
            auto u64 = [&](size_t at) {
                uint64_t v;
                std::memcpy(&v, b.data() + at, 8);
                return v;
            };
            size_t at = 8;
            at += 8 + u64(at);              // identity
            at += 8;                        // hint
            at += 8 + 4 * u64(at);          // fed
            at += 8 + 4 * u64(at);          // ckpt tokens
            at += 8;                        // the parts' count; `at` is the first blob's length
            if (how == 0) {
                const uint64_t huge = 1ull << 62;
                std::memcpy(b.data() + at, &huge, 8);
            } else {
                const uint64_t m = u64(at) - 4;
                std::memcpy(b.data() + at, &m, 8);
                b.erase(b.begin() + (std::ptrdiff_t) (at + 8 + m), b.begin() + (std::ptrdiff_t) (at + 8 + m + 4));
            }
            {
                std::ofstream o(f, std::ios::binary | std::ios::trunc);
                o.write(b.data(), (std::streamsize) b.size());
            }
            Rig r(device, 1, 0, 4, 4, dir);
            r.submit(0, next, 5);
            r.run();
            CHECK(r.ev.s[0].error.empty());
            CHECK(r.ev.s[0].reused == 0);
            CHECK(r.ev.s[0].toks == toy::toy_greedy(next, 5));
            std::filesystem::remove_all(dir);
        }
    }
    {   // F4: near the context's end drafting gives "length", never an error - a row near its end beside a long
        // one (whose drafts widen the step), and a prompt one short of the context with drafting on
        for (int L = 1005; L <= 1012; ++L) {
            Rig r(device, 2, 3);
            const auto far = prompt_of(16, 30), near = prompt_of(L, L);
            r.submit(0, far, 900);
            r.submit(1, near, 100);
            r.run();
            CHECK(r.ev.s[1].error.empty() && r.ev.s[1].finish == "length");
            const auto ref = toy::toy_greedy(near, 100);
            CHECK(!r.ev.s[1].toks.empty() && std::equal(r.ev.s[1].toks.begin(), r.ev.s[1].toks.end(), ref.begin()));
            CHECK(r.ev.s[0].error.empty());
        }
        Rig r(device, 1, 3);
        const auto edge = prompt_of(17, toy::kContext - 3);
        r.submit(0, edge, 10);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].finish == "length");
        CHECK(r.ev.s[0].toks == toy::toy_greedy(edge, (int) r.ev.s[0].toks.size()));
    }
    {   // F10 nit: a file saved under a larger context is kept (not served) by a host with a smaller one
        const std::string dir = (std::filesystem::temp_directory_path() /
                                 ("host_loop_test-ctx-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
        std::filesystem::remove_all(dir);
        const auto big = prompt_of(23, 300);
        std::vector<int32_t> next;
        {
            Rig r(device, 1, 0, 4, 4, dir);
            r.submit(0, big, 8);
            r.run();
            next = cat(cat(big, r.ev.s[0].toks), prompt_of(24, 3));
            r.store->save_all();
        }
        {
            Rig r(device, 1, 0, 4, 4, dir, 7, -1, /*max_cells=*/256);
            CHECK(r.store->records().empty());
        }
        size_t files = 0;
        for (const auto& e : std::filesystem::directory_iterator(dir)) files += e.path().extension() == ".sgcv";
        CHECK(files == 1);
        Rig r(device, 1, 0, 4, 4, dir);
        CHECK(r.store->records().size() == 1);
        r.submit(0, next, 4);
        r.run();
        CHECK(r.ev.s[0].reused == (int64_t) next.size() - 4);
        std::filesystem::remove_all(dir);
    }
    {   // F9: the identity names the pack by content - the same name with other bytes is another identity
        const std::filesystem::path f = std::filesystem::temp_directory_path() /
                                        ("host_loop_test-pack-" + std::to_string(TEST_GETPID()) + ".gguf");
        const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
        auto put = [&](char c) {
            std::ofstream o(f, std::ios::binary | std::ios::trunc);
            std::string body(3u << 20, 'x');
            body[(3u << 20) - 7] = c;   // in the last MiB
            o << body;
        };
        put('a');
        const std::string a = conv::spec_identity(spec, f.string());
        put('b');
        const std::string b = conv::spec_identity(spec, f.string());
        CHECK(a != b);
        CHECK(a == conv::spec_identity(spec, (put('a'), f.string())));
        std::filesystem::remove(f);
    }
    {   // F12: a failed step whose device still answers ends its rows only (D-054); one whose device does not
        // (a sticky error) ends the session (lost -> fatal), every request with it
        for (int sticky = 0; sticky < 2; ++sticky) {
            toy::faults() = toy::Faults{3, sticky == 1, false};
            Rig r(device, 2, 0, 4, 64, "", 64);   // (both prompts read in the first turn)
            r.submit(0, p1, 20);
            r.submit(1, p2, 20);
            r.submit(2, prompt_of(30, 5), 5);
            r.run();
            toy::faults() = toy::Faults{};
            CHECK(r.ev.s[0].finish == "error" && r.ev.s[1].finish == "error");
            if (sticky) {
                CHECK(!r.ev.lost_msg.empty());
                CHECK(r.ev.s[2].finish == "error");
            } else {
                CHECK(r.ev.lost_msg.empty());
                CHECK(r.ev.s[2].finish == "length" && r.ev.s[2].toks == toy::toy_greedy(prompt_of(30, 5), 5));
            }
        }
    }
    {   // a failed read: the prompt's own while the device answers ("prefill: ", which serve/host_copies.py refuses
        // for good), the device's when it does not (tried again on another copy)
        for (const bool sticky : {false, true}) {
            toy::faults() = toy::Faults{0, sticky, false, true};
            Rig r(device, 1, 0);
            r.submit(0, p1, 5);
            r.run();
            toy::faults() = toy::Faults{};
            CHECK(r.ev.s[0].finish == "error" && r.ev.lost_msg.empty() == !sticky);
            CHECK(r.ev.s[0].error.rfind(sticky ? "the device failed: prefill: " : "prefill: ", 0) == 0);
        }
    }
    {   // F13: no memory for the logits window: the loop says it is not ready and runs nothing
        auto gm = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
        auto model = toy::make(sm::ModelConfig{});
        model->bind({});
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = toy::kContext;
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        conv::Store store(spec, *gm, sc);
        Rec ev;
        sched::HostConfig hc;
        hc.head_dev = gm->device_backed() ? 0 : -1;
        gm->short_ = true;
        sched::HostLoop loop(*model, spec, store, *gm, hc, ev);
        gm->short_ = false;
        CHECK(!loop.ready());
        sched::Submit sub;
        sub.slot = 0;
        sub.prompt = p1;
        sub.max_new = 4;
        loop.submit(std::move(sub));
        CHECK(!loop.step());
        CHECK(ev.s[0].toks.empty());
    }
    {   // sampled, seeded: repeats; stop ends the reply; a bad prompt fails alone
        Rig a(device, 2, 3), b(device, 2, 3);
        a.submit(0, p1, 25, -1, 0.8, 1234);
        b.submit(0, p1, 25, -1, 0.8, 1234);
        a.submit(1, {1, 2, 999}, 5);
        const auto ref = toy::toy_greedy(p2, 50);
        b.submit(1, p2, 50, ref[5]);
        a.run();
        b.run();
        CHECK(a.ev.s[0].toks == b.ev.s[0].toks && a.ev.s[0].toks.size() == 25);
        CHECK(a.ev.s[1].finish == "error" && !a.ev.s[1].error.empty());
        CHECK(b.ev.s[1].finish == "stop");
        CHECK(b.ev.s[1].toks == toy::toy_greedy(p2, 50, ref[5]));
    }
    {   // repeat-seed-144: one seed, one text whatever the draft widths are - the fixed widths 1..4 cells
        // (0..3 drafts a step), and the adaptive width changing in between (DraftWidth follows the measured
        // time, so a run's widths change and differ run to run).  The toy's logits and drafts depend on the
        // position alone, so the text may not move with the widths: every draw is keyed (seed, position).
        // top_p 1 and temperature 3: the toy's logits peak on one token (+10 over a <= 0.875 floor), so at
        // the defaults (top_p 0.95, temperature 0.8) the cut keeps that one token and its probability is
        // ~0.9998 - no draw is ever read and the widths would agree without the counter being right.  At
        // top_p 1 / temperature 3 the peak holds ~half the mass: the draws decide, and they are keyed
        // (seed, position) alone.
        const std::vector<int32_t> p = prompt_of(8, 30);
        std::vector<int32_t> ref;
        for (const int draft : {0, 1, 2, 3}) {
            Rig r(device, 1, draft, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048,
                  [](conv::StoreConfig&, sched::HostConfig& hc) { hc.fixed_draft = true; });
            r.submit(0, p, 300, -1, 3.0, 1234, -1, 0, 1.0f, 0.0f, 0.0f, -1, 1.0f);
            r.run();
            CHECK(r.ev.s[0].toks.size() == 300);
            if (draft == 0) ref = r.ev.s[0].toks;
            else CHECK(r.ev.s[0].toks == ref);
        }
        {   // the adaptive width: the loop chooses it from the measured time and it changes in between
            // (the table names every width a step ran at); the same text, and drafts did run
            Rig r(device, 1, 3);
            r.submit(0, p, 300, -1, 3.0, 1234, -1, 0, 1.0f, 0.0f, 0.0f, -1, 1.0f);
            r.run();
            CHECK(r.ev.s[0].toks == ref);
            CHECK(r.ev.s[0].offered > 0 && r.ev.s[0].accepted > 0);
            std::fprintf(stderr, "[%s] repeat-seed-144 adaptive widths: %s\n", g_seat,
                         r.loop->draft_widths().table(1).c_str());
        }
    }
#if !defined(_WIN32)   // (the case's stderr capture is pipe / dup2 - POSIX-only; the Windows build does not
    // compile the tests - MAYA_BUILD_TESTS=OFF on every Windows path - and the case stays out of its reach)
    {   // nc-gl-draft-measure: the per-request draft line finish() prints - the fields the card tool reads
        // (tools/card_tests/draft_measure.py parses exactly this shape): tokens, steps, drafts offered and
        // accepted, the acceptance by position summing to them, and the solo-step timing fields.
        auto capture = [](const std::function<void()>& run) {
            std::string text;
            std::fflush(stderr);
            int fds[2] = {-1, -1};
            const int saved = dup(STDERR_FILENO);
            if (pipe(fds) == 0 && saved >= 0) {
                dup2(fds[1], STDERR_FILENO);
                close(fds[1]);
                run();
                std::fflush(stderr);
                dup2(saved, STDERR_FILENO);
                char buf[4096];
                ssize_t got;
                while ((got = read(fds[0], buf, sizeof(buf))) > 0) text.append(buf, (size_t) got);
            }
            if (saved >= 0) close(saved);
            if (fds[0] >= 0) close(fds[0]);
            return text;
        };
        auto num_after = [](const std::string& s, const std::string& key) -> long long {
            const size_t p = s.find(key);
            if (p == std::string::npos) return -1;
            size_t i = p + key.size();
            while (i < s.size() && s[i] == ' ') ++i;
            return std::strtoll(s.c_str() + i, nullptr, 10);
        };
        auto done_line = [](const std::string& text) {
            const size_t p = text.find("[host] slot 0 done");
            if (p == std::string::npos) return std::string();
            const size_t e = text.find('\n', p);
            return text.substr(p, e == std::string::npos ? std::string::npos : e - p);
        };
        Rig r(device, 2, 3);
        r.submit(0, p1, 30);
        const std::string text = capture([&] { r.run(); });
        const std::string line = done_line(text);
        CHECK(!line.empty());
        CHECK(line.find("(length)") != std::string::npos);
        CHECK(line.find("30 tokens") != std::string::npos);
        CHECK(num_after(line, "drafts ") == r.ev.s[0].accepted);
        CHECK(num_after(line, " of ") == r.ev.s[0].offered);
        long long steps = -1;
        {   // "N tokens in T ms, S steps;"
            const size_t c = line.find(" ms, ");
            CHECK(c != std::string::npos);
            if (c != std::string::npos) steps = std::strtoll(line.c_str() + c + 5, nullptr, 10);
        }
        CHECK(steps > 0);
        {   // "S solo steps:" - the figure sits BEFORE the key (unlike the ones num_after reads)
            long long solo = -1;
            const size_t p = line.find("solo steps:");
            CHECK(p != std::string::npos);
            if (p != std::string::npos) {
                size_t i = p;
                while (i > 0 && line[i - 1] == ' ') --i;
                const size_t d0 = i;
                while (i > 0 && line[i - 1] >= '0' && line[i - 1] <= '9') --i;
                if (i < d0) solo = std::strtoll(line.c_str() + i, nullptr, 10);
            }
            CHECK(solo == steps);   // one row the whole time: every step was solo
        }
        CHECK(line.find("verify ") != std::string::npos && line.find(" ms/step, draft ") != std::string::npos);
        // the acceptance by position: every pair's sums are the request's accepted / offered
        {
            const size_t p = line.find("accepted by position ");
            CHECK(p != std::string::npos);
            long long ok_sum = 0, tested_sum = 0;
            size_t i = p + std::string("accepted by position ").size();
            const size_t e = line.find(';', i);
            CHECK(e != std::string::npos);
            bool any = false;
            while (i < e) {
                long long d = -1, ok = -1, tested = -1;
                int used = 0;
                const int got = std::sscanf(line.c_str() + i, "%lld:%lld/%lld%n", &d, &ok, &tested, &used);
                if (got != 3 || d < 1 || ok < 0 || tested < 0 || ok > tested) break;
                ok_sum += ok;
                tested_sum += tested;
                any = true;
                i += (size_t) used;
                while (i < e && line[i] == ' ') ++i;
            }
            CHECK(any);
            CHECK(ok_sum == r.ev.s[0].accepted);
            CHECK(tested_sum == r.ev.s[0].offered);
        }
        Rig off(device, 2, 0);
        off.submit(0, p1, 30);
        const std::string off_line = done_line(capture([&] { off.run(); }));
        CHECK(!off_line.empty());
        CHECK(off_line.find("drafts 0 of 0 accepted") != std::string::npos);
        CHECK(off_line.find("accepted by position none") != std::string::npos);
        CHECK(off_line.find("verify ") != std::string::npos);   // the plain step still carries its time
    }
#endif
}

#ifndef _WIN32
// The loop ends while the server still holds the pipe open: serve() returns with its reader ended, so the pipe's
// EOF after that finds nobody who would call the gone loop (it aborted at some shutdowns).
void reader_ends_with_the_loop() {
    for (int k = 0; k < 20; ++k) {
        int in[2], out[2];
        CHECK(pipe(in) == 0 && pipe(out) == 0);
        saguaro::serve::FrameIO io(in[0], out[1]);
        {
            Rig r(false, 1, 0);
            saguaro::serve::EngineServer es(io);
            std::thread q([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(2 * k));
                r.loop->quit();
            });
            es.serve(*r.loop);
            q.join();
        }
        close(in[1]);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        for (const int fd : {in[0], out[0], out[1]}) close(fd);
    }
}
#endif

}  // namespace

// A conversation leaves one loop for another (several engines of a model on one machine): its file changes hands by a
// rename, the other goes on from it as if it had read it, and what cannot move stays.
void move_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), a move" : "host seat, a move";
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / ("host_loop_move_" + std::to_string(TEST_GETPID()) + (device ? "d" : "h"));
    fs::remove_all(base);
    auto files = [&](const char* d) {
        std::vector<std::string> f;
        if (fs::exists(base / d))
            for (const auto& e : fs::directory_iterator(base / d)) f.push_back(e.path().filename().string());
        return f;
    };
    {
        Rig a(device, 2, 3, 4, 64, (base / "a").string()), b(device, 2, 3, 4, 64, (base / "b").string());
        const auto p = prompt_of(1, 40);
        a.submit(0, p, 9);
        a.run();
        const auto next = cat(cat(p, a.ev.s[0].toks), {3, 4});
        auto sent = [&](Rig& r, int64_t id, const std::vector<int32_t>& ids) {
            r.ev.moved.clear();
            r.loop->send_out(id, ids);
            for (int i = 0; i < 20000 && r.ev.moved.empty(); ++i)
                if (!r.loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
            CHECK(r.ev.moved.size() == 1 && r.ev.moved[0].id == id);
            return r.ev.moved.empty() ? conv::Sent{} : r.ev.moved[0];
        };
        CHECK(!sent(a, 7, prompt_of(9, 12)).ok);        // (nobody's)
        const conv::Sent f = sent(a, 8, next);
        CHECK(f.ok && fs::exists(f.file) && f.held == (int64_t) p.size() + 8);
        CHECK(!sent(a, 9, next).ok);                    // (gone from here)
        b.loop->take_in(f.file);
        b.submit(0, next, 12);
        b.run();
        CHECK(b.ev.s[0].reused == (int64_t) p.size() + 8);
        CHECK(b.ev.s[0].toks == toy::toy_greedy(next, 12));
        CHECK(!fs::exists(f.file) && files("a").empty() && files("b").size() == 1);
        // a running one stays
        const auto more = cat(cat(next, b.ev.s[0].toks), {5});
        b.submit(1, more, 400);
        while (b.ev.s[1].toks.empty()) b.loop->step();
        CHECK(!sent(b, 10, cat(cat(more, b.ev.s[1].toks), {6})).ok);
        b.run();
        CHECK(b.ev.s[1].toks == toy::toy_greedy(more, 400));
        // a file that is none of this model's stands
        fs::create_directories(base / "x");
        { std::ofstream(base / "x" / "conv-1.sgcv") << "SGCV0001 of another"; }
        b.loop->take_in((base / "x" / "conv-1.sgcv").string());
        b.submit(2, p, 3);
        b.run();
        CHECK(b.ev.s[2].finish == "length" && files("x").size() == 1);
    }
    {
        Rig a(device, 2, 0, 4, 64, "");                 // no folder: nothing leaves
        a.submit(0, prompt_of(1, 40), 4);
        a.run();
        a.loop->send_out(1, cat(cat(prompt_of(1, 40), a.ev.s[0].toks), {3}));
        for (int i = 0; i < 100 && a.ev.moved.empty(); ++i) a.loop->step();
        CHECK(a.ev.moved.size() == 1 && !a.ev.moved[0].ok);
    }
    fs::remove_all(base);
}

// PLAN-adopt-room-144 (ref/REPORT-int-review4-144 L2): the start's size check never drops a chat file the
// server is about to take in.  The session folder's start check (Store::start_room - the check a write runs,
// once with nothing to write) waits for the adoptions the server queued at the start (the conv_in Moves of
// serve/host_copies.py's adopt_strays, handed over by serve/model_host.py's take_in): every hand-over in
// flight is taken in - or fails - first, so the check that brings an over-limit folder under its cap never
// sheds the file a recovery was bringing back.  A chat taken into an over-limit folder then follows the
// normal rule (oldest first, by its stamp - the adoption marks it used), never a special one; an over-limit
// folder is brought under its cap soon after the start also when the server hands over nothing and also
// when a hand-over fails.

// A saved chat's file in `dir`: a request is answered and the conversation sent out - its state written to a
// file, its record forgotten (Store::send_out; the file is then the server's to hand to another engine).
// The empty string when the send-out was refused.
std::string saved_chat(bool device, const std::filesystem::path& dir, int seed, int64_t id) {
    Rig r(device, 2, 0, 4, 64, dir.string());
    const auto p = prompt_of(seed, 40);
    r.submit(0, p, 9);
    r.run();
    const auto next = cat(cat(p, r.ev.s[0].toks), {3, 4});
    r.ev.moved.clear();
    r.loop->send_out(id, next);
    for (int i = 0; i < 20000 && r.ev.moved.empty(); ++i)
        if (!r.loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
    if (r.ev.moved.size() != 1 || !r.ev.moved[0].ok) return "";
    return r.ev.moved[0].file;
}

// The loop's first turn ran and settled: any of `gone` having left says the turn ran (the hand-over taken in
// and the folder's start check - or, in the window, the check's shed).  Then quit and join.
void first_turn(sched::HostLoop& loop, const std::vector<std::filesystem::path>& gone) {
    std::thread th([&] { loop.run(); });
    bool settled = false;
    for (int i = 0; i < 10000 && !settled; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        for (const auto& g : gone) settled = settled || !std::filesystem::exists(g);
    }
    loop.quit();
    th.join();
    CHECK(settled);   // (the loop's first turn did not settle)
}

void adopt_room_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), adopt-room" : "host seat, adopt-room";
    namespace fs = std::filesystem;
    const fs::path base =
        fs::temp_directory_path() / ("host_loop_adopt_" + std::to_string(TEST_GETPID()) + (device ? "d" : "h"));
    fs::remove_all(base);
    fs::create_directories(base);

    // 1. stray + over the cap (the window): the folder over its limit with a stray file - a saved
    // conversation the server's adopt_strays lists and take_in hands over (here the file stands in the
    // folder, its record pinned the oldest, as the check sheds first).  The loop's first turn takes the
    // hand-over in before the check runs: the stray - the chat a recovery was bringing back - stands,
    // taken in and owned, and the check brings the folder under its cap with the older chat.
    {
        const fs::path d = base / "stray";
        fs::create_directories(d);
        const std::string fa = saved_chat(device, d, 1, 8);
        CHECK(!fa.empty() && fs::exists(fa));   // (the first chat saved)
        const uint64_t one = fs::file_size(fa);
        const fs::path stray = d / "stray.sgcv";
        fs::copy_file(fa, stray);
        Rig r(device, 2, 0, 4, 64, d.string(), 7, -1, toy::kContext, nullptr, 2048,
              [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                  sc.dir_cap = one + one / 2;   // (over by one file's half: one chat leaves)
                  hc.start_room = true;
              });
        conv::Record* stray_rec = nullptr;
        for (conv::Record* rec : r.store->records())
            if (rec->file == stray.string()) stray_rec = rec;
        CHECK(stray_rec != nullptr && r.store->records().size() == 2);   // (the stray indexed beside the chat)
        stray_rec->stamp = 0;   // (the folder's own order picks the victim; the window is about the file the
                                // check sheds first - pinned here as the oldest)
        r.loop->take_in(stray.string());   // (the server's take_in: conv_in is in flight as a Move)
        first_turn(*r.loop, {stray, fs::path(fa)});
        CHECK(fs::exists(stray));   // (the stray stands: the start's check never sheds a file the server is taking in)
        uint64_t used = 0;
        int files = 0;
        for (const auto& e : fs::directory_iterator(d))
            if (e.path().extension() == ".sgcv") ++files, used += e.file_size();
        CHECK(files == 1 && used <= one + one / 2);   // (the folder is under its cap)
        int owned = 0;
        for (conv::Record* rec : r.store->records())
            if (rec->tier == conv::Tier::file) ++owned;
        CHECK(owned == 1 && !r.store->records().empty() && r.store->records()[0]->file == stray.string());
        // (the stray's record is the one that stands)
    }

    // 2. no strays: the folder over its limit, nothing handed over - the check runs at the first turn (the
    // wait is for the adoptions, and there are none), as before: the oldest chat leaves and the folder is
    // under its cap soon after the start.
    {
        const fs::path d = base / "no_stray";
        fs::create_directories(d);
        const std::string fa = saved_chat(device, d, 2, 8);
        const std::string fb = saved_chat(device, d, 3, 9);
        CHECK(!fa.empty() && !fb.empty() && fa != fb);   // (two chats saved)
        const uint64_t one = std::max(fs::file_size(fa), fs::file_size(fb));
        Rig r(device, 2, 0, 4, 64, d.string(), 7, -1, toy::kContext, nullptr, 2048,
              [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                  sc.dir_cap = one + one / 2;   // (over by one file's half: one chat leaves)
                  hc.start_room = true;
              });
        conv::Record* rec_fa = nullptr;
        for (conv::Record* rec : r.store->records())
            if (rec->file == fa) rec_fa = rec;
        CHECK(r.store->records().size() == 2 && rec_fa != nullptr);   // (the two chats indexed)
        rec_fa->stamp = 0;   // (pinned: the older chat is the one that leaves)
        first_turn(*r.loop, {fs::path(fa)});
        CHECK(!fs::exists(fa) && fs::exists(fb));   // (the older chat left, the newer stands)
        uint64_t used = 0;
        int files = 0;
        for (const auto& e : fs::directory_iterator(d))
            if (e.path().extension() == ".sgcv") ++files, used += e.file_size();
        CHECK(files == 1 && used <= one + one / 2);   // (the folder is under its cap)
        CHECK(r.store->records().size() == 1 && r.store->records()[0]->file == fb);   // (the newer chat owned)
    }

    // 3. a failed hand-over: a file whose header reads - the server's adopt_strays lists it and take_in
    // hands it over - but whose body is torn, so the adoption's read fails (a stopped copy's last write cut
    // short).  The adoption refuses it and leaves it standing; the folder's check still runs at the start -
    // a failed hand-over is no reason to leave an over-limit folder over its cap.  (The file is written
    // after the store indexed the folder: load_dir drops an unreadable .sgcv at the start, as D-013 says.)
    {
        const fs::path d = base / "failed";
        fs::create_directories(d);
        const std::string fa = saved_chat(device, d, 4, 8);
        CHECK(!fa.empty() && fs::exists(fa));   // (the chat saved)
        const uint64_t one = fs::file_size(fa);
        Rig r(device, 2, 0, 4, 64, d.string(), 7, -1, toy::kContext, nullptr, 2048,
              [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                  sc.dir_cap = 3 * one / 4;   // (the chat alone is over it; the torn file is no record: it stands)
                  hc.start_room = true;
              });
        const fs::path bad = d / "bad.sgcv";
        fs::copy_file(fa, bad);
        fs::resize_file(bad, one / 2);   // (the header stands, the body is cut short: the adoption's read fails)
        r.loop->take_in(bad.string());   // (the server's take_in of the file its header listed)
        first_turn(*r.loop, {fs::path(fa)});
        CHECK(fs::exists(bad));   // (the failed hand-over's file stands)
        CHECK(!fs::exists(fa));   // (the folder's check ran: the over-limit chat left)
        uint64_t used = 0;
        for (const auto& e : fs::directory_iterator(d))
            if (e.path().extension() == ".sgcv") used += e.file_size();
        CHECK(used <= 3 * one / 4);   // (the folder is under its cap)
        CHECK(r.store->records().empty());   // (nothing owned: the torn file refused, the chat left)
    }

    // 4. two copies of the host: each its own folder.  A stray in a third folder - what a stopped copy left
    // (adopt_strays globs the folders no running engine owns) - is handed to one copy; the other's folder is
    // untouched.  The copy that takes it in keeps it, and its folder - over its cap once the stray is in -
    // is brought under the cap soon after the start (the check ran after the adoption).
    {
        const fs::path da = base / "copy-a", db = base / "copy-b", ds = base / "strays";
        fs::create_directories(da);
        fs::create_directories(db);
        fs::create_directories(ds);
        const std::string faa = saved_chat(device, da, 5, 8);
        const std::string fbb = saved_chat(device, db, 6, 9);
        CHECK(!faa.empty() && !fbb.empty());   // (both copies' chats saved)
        const uint64_t one = fs::file_size(fbb);
        const fs::path stray = ds / "stray.sgcv";
        fs::copy_file(fbb, stray);
        Rig a(device, 2, 0, 4, 64, da.string());   // copy 0: no limit of its own here - its folder is untouched
        Rig b(device, 2, 0, 4, 64, db.string(), 7, -1, toy::kContext, nullptr, 2048,
              [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                  sc.dir_cap = 3 * one / 2;   // (over by one file's half once the stray is taken in)
                  hc.start_room = true;
              });
        b.loop->take_in(stray.string());
        // (pre-fix the stray moves in and nothing leaves; the fix: the older chat leaves.  PLAN-adopt-room2-144:
        // the stray leaves ds/ when the adoption moves it in - before the check, which now waits the hand-over
        // window - so first_turn waits on fbb, the file the CHECK sheds: that the check ran after the adoption.)
        first_turn(*b.loop, {fs::path(fbb)});
        CHECK(fs::exists(db / "stray.sgcv"));   // (the stray was taken into the copy's folder)
        CHECK(!fs::exists(ds / "stray.sgcv"));   // (the stray's folder is empty)
        CHECK(!fs::exists(fbb));   // (the older chat left: the folder is under its cap soon after the start)
        uint64_t used = 0;
        int files = 0;
        for (const auto& e : fs::directory_iterator(db))
            if (e.path().extension() == ".sgcv") ++files, used += e.file_size();
        CHECK(files == 1 && used <= 3 * one / 2);   // (the folder is under its cap)
        CHECK(fs::exists(faa));   // (the other copy's folder is untouched)
        int owned = 0;
        for (conv::Record* rec : b.store->records())
            if (rec->tier == conv::Tier::file) ++owned;
        CHECK(owned == 1);   // (the taken-in chat is the one owned)
    }

    // 5. the normal rule, never a special one (PLAN-adopt-room-144 step 3): a chat taken into a folder whose
    // cap is below the chat's own size has no room there - the oldest-first rule lets it leave like any other,
    // the adoption giving it no exception (its stamp only rises, so it leaves last - here, last of two).
    {
        const fs::path d = base / "normal_rule";
        fs::create_directories(d);
        const std::string fa = saved_chat(device, d, 7, 8);
        CHECK(!fa.empty() && fs::exists(fa));   // (the chat saved)
        const uint64_t one = fs::file_size(fa);
        const fs::path stray = d / "stray.sgcv";
        fs::copy_file(fa, stray);
        Rig r(device, 2, 0, 4, 64, d.string(), 7, -1, toy::kContext, nullptr, 2048,
              [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                  sc.dir_cap = one / 2;   // (below one chat: neither chat has room)
                  hc.start_room = true;
              });
        conv::Record* stray_rec = nullptr;
        for (conv::Record* rec : r.store->records())
            if (rec->file == stray.string()) stray_rec = rec;
        CHECK(stray_rec != nullptr && r.store->records().size() == 2);   // (the stray indexed beside the chat)
        r.loop->take_in(stray.string());   // (the server's take_in: the hand-over is taken in first)
        first_turn(*r.loop, {fs::path(fa)});
        CHECK(!fs::exists(fa) && !fs::exists(stray));   // (both left: the taken-in chat has no exception)
        CHECK(r.store->records().empty());   // (the folder is under its cap - empty)
    }

    // 6. the wire's order (ref/REPORT-int-review5-144 finding S2-3): the server sends its hand-overs
    // only after it has read the host's ready, so the loop's first turn - whose start_check runs - finds
    // nothing queued, and the conv_in lands after it.  Cases 1-5 queue the hand-over before the first
    // turn, an order the wire never makes.  Here the first turn runs with nothing queued and the
    // hand-over arrives after: the check must wait for the hand-over window, not run before it - else it
    // sheds the file the hand-over is bringing and the chat a recovery was bringing back is lost.
    {
        const fs::path d = base / "real_order";
        fs::create_directories(d);
        const std::string fa = saved_chat(device, d, 8, 8);
        CHECK(!fa.empty() && fs::exists(fa));   // (the first chat saved)
        const uint64_t one = fs::file_size(fa);
        const fs::path stray = d / "stray.sgcv";
        fs::copy_file(fa, stray);
        Rig r(device, 2, 0, 4, 64, d.string(), 7, -1, toy::kContext, nullptr, 2048,
              [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                  sc.dir_cap = one + one / 2;   // (over by one file's half: one chat leaves)
                  hc.start_room = true;
              });
        conv::Record* stray_rec = nullptr;
        for (conv::Record* rec : r.store->records())
            if (rec->file == stray.string()) stray_rec = rec;
        CHECK(stray_rec != nullptr && r.store->records().size() == 2);   // (the stray indexed beside the chat)
        stray_rec->stamp = 0;   // (pinned the oldest: the check sheds it first - the window is about this file)
        // The loop's first turn runs with nothing queued, as on the wire (the conv_in is in flight):
        std::thread th([&] { r.loop->run(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));   // (the first turn ran: its check ran - before the fix - or waits for the window)
        r.loop->take_in(stray.string());   // (the hand-over arrives after the first turn, as on the wire)
        std::this_thread::sleep_for(std::chrono::milliseconds(700));   // (the window closes; the check runs then, the hand-over taken in first)
        r.loop->quit();
        th.join();
        CHECK(fs::exists(stray));   // (the stray stands: the check waited for the hand-over, never shed it)
        uint64_t used = 0;
        int files = 0;
        for (const auto& e : fs::directory_iterator(d))
            if (e.path().extension() == ".sgcv") ++files, used += e.file_size();
        CHECK(files == 1 && used <= one + one / 2);   // (the folder is under its cap: the older chat left)
    }

    fs::remove_all(base);
}

// A model whose first prefill / decode stands still until released: quit() lands while the loop is
// inside the call, as a SIGTERM does while a read is on the card.
struct SlowModel final : sm::Model {
    std::unique_ptr<sm::Model> m;
    std::atomic<bool> entered{false}, release{false}, decoding{false}, release_decode{false};
    int prefills = 0, decodes = 0;
    explicit SlowModel(std::unique_ptr<sm::Model> inner) : m(std::move(inner)) {}
    sm::Status bind(const BindInput& in) override { return m->bind(in); }
    sm::Status prefill(const sm::SeqView& r, std::span<const int32_t> c, sm::ReadCtx& x) override {
        if (prefills == 0) {
            entered.store(true);
            for (int i = 0; i < 5000 && !release.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ++prefills;
        return m->prefill(r, c, x);
    }
    sm::Status decode(const sm::Step& s, sm::StepOut& o) override {
        if (decodes == 0) {
            decoding.store(true);
            for (int i = 0; i < 5000 && !release_decode.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ++decodes;
        return m->decode(s, o);
    }
    sm::spec::ModelDrafter* drafter() override { return m->drafter(); }
    sm::vision::Tower* tower() override { return m->tower(); }
};

void quit_cases(bool device) {
    g_seat = device ? "device seat, quit during a call" : "host seat, quit during a call";
    auto make_loop = [&](SlowModel& sm, Gate& mem, conv::Store& store, Rec& ev, sched::HostConfig& hc) {
        const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
        sm.bind({});
        hc.head_dev = mem.device_backed() ? 0 : -1;
        return std::make_unique<sched::HostLoop>(sm, spec, store, mem, hc, ev);
    };
    {   // quit during a prompt read: the read ends at its next chunk end, what was read is kept
        auto mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
        auto sm = std::make_unique<SlowModel>(toy::make(sm::ModelConfig{}));
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = toy::kContext;
        sc.resident = 4, sc.keep = 64;
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        conv::Store store(spec, *mem, sc);
        Rec ev;
        sched::HostConfig hc;
        hc.rows = 2, hc.max_draft = 0, hc.chunk = 7, hc.stuck_ms = 60, hc.retry_ms = 5;
        auto loop = make_loop(*sm, *mem, store, ev, hc);
        const auto p = prompt_of(1, 40);
        sched::Submit sub;
        sub.slot = 0, sub.prompt = p, sub.max_new = 10, sub.params.greedy = true;
        std::thread t([&] { loop->run(); });
        loop->submit(std::move(sub));
        for (int i = 0; i < 5000 && !sm->entered.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(sm->entered.load());
        loop->quit();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        sm->release.store(true);
        t.join();
        CHECK(ev.s[0].finish == "cancel");
        CHECK(sm->prefills <= 2);
        CHECK(!ev.s[0].read.empty() && ev.s[0].read.back() <= 14 && ev.s[0].read.back() > 0);
        CHECK(ev.s[0].toks.empty());
    }
    {   // quit while several chats write: every one ends as cancelled, none goes on
        auto mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
        auto sm = std::make_unique<SlowModel>(toy::make(sm::ModelConfig{}));
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = toy::kContext;
        sc.resident = 4, sc.keep = 64;
        for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
        conv::Store store(spec, *mem, sc);
        Rec ev;
        sched::HostConfig hc;
        hc.rows = 3, hc.max_draft = 0, hc.chunk = 64, hc.stuck_ms = 60, hc.retry_ms = 5;
        auto loop = make_loop(*sm, *mem, store, ev, hc);
        sm->release.store(true);   // the reads run; only the first step stands still
        std::thread t([&] { loop->run(); });
        for (int s = 0; s < 3; ++s) {
            sched::Submit sub;
            sub.slot = s, sub.prompt = prompt_of(10 + s, 20), sub.max_new = 200, sub.params.greedy = true;
            loop->submit(std::move(sub));
        }
        for (int i = 0; i < 5000 && !sm->decoding.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(sm->decoding.load());
        loop->quit();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        sm->release_decode.store(true);
        t.join();
        CHECK(sm->decodes == 1);   // the step under way, then the stop: no chat writes another step
        for (int s = 0; s < 3; ++s) {
            CHECK(ev.s[s].finish == "cancel");
            const auto ref = toy::toy_greedy(prompt_of(10 + s, 20), 200);
            CHECK(ev.s[s].toks.size() < 200 && std::equal(ev.s[s].toks.begin(), ev.s[s].toks.end(), ref.begin()));
        }
    }
}

// gather_ms: a request sent once the one before it was placed is placed in the same turn.
void gather_case(bool device) {
    g_seat = device ? "device seat, requests together" : "host seat, requests together";
    for (const double ms : {0.0, 2000.0}) {
        Rig r(device, 3, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig&, sched::HostConfig& hc) { hc.gather_ms = ms; });
        r.submit(0, prompt_of(1, 10), 5);
        std::thread t([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            r.submit(1, prompt_of(20, 10), 5);
            if (ms > 0) r.loop->quit();   // (ends the wait for a third)
        });
        r.loop->step();
        CHECK((ms > 0) == !r.ev.s[1].mode.empty());
        t.join();
        r.run();
        CHECK(r.ev.s[1].finish == (ms > 0 ? "cancel" : "length"));
    }
}

// A beside read that lands only after `asks` questions: quit() lands while it is under way, beside a
// step still under way on its lane (LanedModel slow: decode_turn finishes only the front group a turn).
void quit_beside_read_case(bool device) {
    g_seat = device ? "device seat, quit during a beside read" : "host seat, quit during a beside read";
    Rig r(device, 3, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048,
          [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1; }, 2);
    LanedModel& lm = *dynamic_cast<LanedModel*>(r.model.get());
    lm.beside = true, lm.slow = true, lm.asks = 1000000, lm.gate_begin = true;
    std::thread t([&] { r.loop->run(); });
    r.submit(0, prompt_of(1, 10), 200);
    r.submit(1, prompt_of(20, 10), 200);
    for (int i = 0; i < 5000 && !lm.begin_entered.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(lm.begin_entered.load());   // the first step is starting; its lane stays under way (slow)
    r.submit(2, prompt_of(50, 40), 10);
    lm.gate_begin_open.store(true);
    for (int i = 0; i < 5000 && lm.reads == 0 && !lm.reading; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(lm.reading);   // the read began beside the step under way
    r.loop->quit();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    lm.asks = 0;   // let it land: the chunk end, as a client going away would see it
    t.join();
    CHECK(r.ev.s[2].finish == "cancel");
    CHECK(lm.reads == 1);   // one chunk read, then the stop: read_ended says no progress on a cancel
    CHECK(r.ev.s[0].finish == "cancel" && r.ev.s[0].toks.size() < 200);
    CHECK(r.ev.s[1].finish == "cancel" && r.ev.s[1].toks.size() < 200);
}

// The watchdog's rule: finished work and rest keep it quiet, a drive that is read holds it back, a standstill ends it.
void watchdog_rule_case() {
    g_seat = "the watchdog's rule";
    using sched::WatchdogSample;
    using V = sched::WatchdogVerdict;
    sched::WatchdogState st;
    const auto at = [&](int64_t s, uint64_t beats, bool busy, uint64_t act = 0, uint64_t d = 0, int64_t allow = 0) {
        return st.tick(WatchdogSample{s * 1000, beats, busy, act, d, allow}, 60000, 600000);
    };
    for (int s = 0; s < 300; ++s) CHECK(at(s, 7, false) == V::Keep);              // idle
    for (int s = 300; s < 600; ++s) CHECK(at(s, 7 + s / 50, true) == V::Keep);    // a slow step every 50 s
    for (int s = 600; s < 610; ++s) (void) at(s, 100, true);
    for (int s = 610; s < 660; ++s) CHECK(at(s, 100, true) == V::Keep);
    CHECK(at(660, 100, true) == V::Fire);
    st = {};
    (void) at(0, 1, true);
    int notes = 0;
    for (int s = 1; s < 600; ++s) {
        const V v = at(s, 1, true, (uint64_t) s * 100);
        CHECK(v != V::Fire);
        notes += v == V::NoteSlow;
    }
    CHECK(notes == 1);
    CHECK(at(600, 1, true, 60000) == V::Fire);
    st = {};
    (void) at(0, 1, true, 5);
    for (int s = 1; s < 60; ++s) (void) at(s, 1, true, 5, 3);   // threads in D and no byte moves: a hang
    CHECK(at(60, 1, true, 5, 3) == V::Fire);
    st = {};
    (void) at(0, 1, true);
    CHECK(at(100, 1, true, 0, 0, 102000) == V::Keep);
    CHECK(at(102, 1, true, 0, 0, 102000) == V::Fire);
    st = {};   // the machine sleeps for an hour in the middle of a step: that hour does not count
    for (int s = 1000; s < 1030; ++s) CHECK(at(s, 1, true, 0, 0, 1080000) == V::Keep);
    for (int s = 4630; s < 4679; ++s) CHECK(at(s, 1, true, 0, 0, 1080000) == V::Keep);
    CHECK(at(4681, 1, true, 0, 0, 1080000) == V::Fire);
}

// A step, or a read beside steps, that never lands: run() reports it.  Slow work and rest do not.
void watchdog_case(bool device) {
    g_seat = device ? "device seat, a standstill" : "host seat, a standstill";
    enum { step_stands, read_stands, all_well };
    for (const int kind : {step_stands, read_stands, all_well}) {
        std::atomic<int> fired{0};
        std::atomic<bool> open{false};
        std::function<void()> on_stall = [&] { ++fired, open.store(true); };
        Rig r(device, 3, 0, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig&, sched::HostConfig& hc) {
            hc.decode_share = 1, hc.watchdog_ms = 500, hc.on_stall = on_stall;
        }, 2);
        LanedModel& lm = *dynamic_cast<LanedModel*>(r.model.get());
        lm.stand = &open;
        lm.stand_step = kind == step_stands ? 3 : -1;
        lm.beside = kind != step_stands, lm.stand_read = kind == read_stands;
        std::thread t([&] { r.loop->run(); });
        r.submit(0, prompt_of(1, 10), kind == read_stands ? 5 : 40);
        r.submit(1, prompt_of(20, 40), 5);
        r.submit(2, prompt_of(50, 40), 5);
        if (kind == all_well) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));   // the answers, then rest past the limit
            CHECK(fired.load() == 0);
        } else {
            for (int i = 0; i < 10000 && !fired.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            CHECK(fired.load() == 1);
        }
        open.store(true);
        for (int i = 0; i < 5000 && !r.loop->idle(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        r.loop->quit();
        t.join();
        CHECK(r.ev.s[0].finish == "length");
    }
}

// Long prompts that arrive together: the first is read alone and answers first, a prompt under half its length goes before it.
void lone_read_case(bool device) {
    g_seat = device ? "device seat, one long read first" : "host seat, one long read first";
    for (const bool shorter : {false, true}) {
        LanedModel::next_together = 4;
        Rig r(device, 4, 0, 8, 64, "", 200, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1, hc.read_alone_over = 100; }, 2);
        LanedModel::next_together = 1;
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.beside = m.yields = true;
        r.submit(0, prompt_of(1, 800), 5);
        r.loop->step();
        r.submit(1, prompt_of(2, 800), 5);
        r.submit(2, prompt_of(3, shorter ? 300 : 800), 5);
        while (r.ev.s[0].toks.empty() && r.ev.s[1].toks.empty() && r.ev.s[2].toks.empty()) r.loop->step();
        CHECK(!r.ev.s[shorter ? 2 : 0].toks.empty() && r.ev.s[1].read.empty());
        CHECK(m.shared_reads == 0);
        r.run();
        CHECK(m.shared_reads > 0 && m.wrong == 0);
        for (int i = 0; i < 3; ++i)
            CHECK(r.ev.s[i].toks == toy::toy_greedy(prompt_of(1 + i, i == 2 && shorter ? 300 : 800), 5));
    }
}

// (host-late-prompt-144) A short prompt that arrives while a long read is under way goes ahead of that read's
// rest: the family says its read ends at a chunk boundary for a waiting request (Model::reads_yield), the host
// takes the read with the least left first, and the long one carries on from where it stood - it is never read
// again from the start.  This is the late-prompt ordering the seven families' reads_yield enable.
void late_prompt_case(bool device) {
    g_seat = device ? "device seat, a late short prompt" : "host seat, a late short prompt";
    constexpr int64_t kChunk = 100;
    Rig r(device, 4, 0, 8, 64, "", (int) kChunk, -1, toy::kContext, nullptr, 2048,
          [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1; }, 2);
    LanedModel& m = static_cast<LanedModel&>(*r.model);
    m.yields = true;   // (host-late-prompt-144) the read ends at a chunk boundary for a waiting request
    const auto long_p = prompt_of(1, 600);
    r.submit(0, long_p, 5);
    for (int g = 0; g < 100000 && (int64_t) r.ev.s[0].read.size() < 2; ++g)   // two of the long read's chunks, 200 of 600
        if (!r.loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
    CHECK(r.ev.s[0].read.size() == 2);
    r.ev.reads.clear();
    const auto short_p = prompt_of(2, 50);
    r.submit(1, short_p, 5);
    r.run();
    std::vector<int> order;   // the read calls (not the steps) in the order they landed
    for (int s : r.ev.reads) if (s >= 0) order.push_back(s);
    CHECK(!order.empty() && order[0] == 1);   // the short one's read is the next call: it went ahead of the long one's rest
    CHECK(std::is_sorted(r.ev.s[0].read.begin(), r.ev.s[0].read.end()));   // the long one never starts again
    CHECK(!r.ev.s[0].read.empty() && r.ev.s[0].read.back() == 600);   // ... and it ends whole
    CHECK(m.wrong == 0);
    CHECK(r.ev.s[0].toks == toy::toy_greedy(long_p, 5));
    CHECK(r.ev.s[1].toks == toy::toy_greedy(short_p, 5));
}

// A read that is the only work goes on in one long call; with another chat about, the calls are short ones.
void lone_call_case(bool device) {
    g_seat = device ? "device seat, a lone read's call" : "host seat, a lone read's call";
    uint64_t calls[2];
    for (const bool other : {false, true}) {
        Rig r(device, 4, 0, 8, 64, "", 200, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1, hc.lone_chunk = 4096; }, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.beside = m.yields = true;
        if (other) r.submit(1, prompt_of(2, 800), 5);
        r.submit(0, prompt_of(1, 800), 5);
        r.run();
        calls[other] = r.loop->stats().prefill_calls;
        CHECK(m.wrong == 0 && r.ev.s[0].toks == toy::toy_greedy(prompt_of(1, 800), 5));
    }
    std::printf("lone read: %d calls, with another chat about %d\n", (int) calls[0], (int) calls[1]);
    CHECK(calls[0] <= 2 && calls[1] >= 6);
}

// The points a lone call's cards copy on the way are those of the short calls; a cut or failed call leaves no half one.
void lone_points_case() {
    g_seat = "a lone read's restore points";
    std::map<int64_t, std::vector<std::vector<uint8_t>>> want;
    int64_t reused = 0;
    enum { kShort, kLone, kCut, kFails, kNoRam };
    for (const int how : {kShort, kLone, kCut, kFails, kNoRam}) {
        Rig r(false, 4, 0, 8, 64, "", 100, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
            hc.lone_chunk = how == kShort ? 0 : 4096, sc.point_every = 1, sc.part_dev = {0, 0, 1, -1};
            if (how == kNoRam) sc.keep_bytes = 1 << 20, sc.host_free = [] { return (uint64_t) 8; };
        }, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.yields = true, m.piece = 100, m.cut = how == kCut || how == kFails ? 600 : 0, m.cut_fails = how == kFails;
        std::vector<int32_t> p = prompt_of(1, 800);
        r.submit(0, p, 5);
        r.run();
        if (how == kFails) {
            CHECK(!r.ev.s[0].error.empty());
            for (const conv::Record* x : r.store->records()) CHECK(x->points.empty());
            continue;
        }
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(p, 5));
        int same = 0;
        for (const conv::Point& q : r.store->records().at(0)->points) {
            CHECK(q.fixed.size() == 4 && !q.fixed[1].empty() && !q.fixed[2].empty() && !q.fixed[3].empty());
            if (how == kShort) want[q.pos] = q.fixed;
            else if (how != kNoRam && want.count(q.pos) && ++same) CHECK(q.fixed == want[q.pos]);
        }
        std::printf("lone read's points, way %d: %d, %d as the short calls'\n", how, (int) r.store->records().at(0)->points.size(), same);
        if (how == kLone || how == kCut) CHECK(same >= 2);
        for (size_t i = 500; i < p.size(); ++i) p[i] = (p[i] + 1) % toy::kVocab;
        r.ev.s[0] = {};
        r.submit(0, p, 5);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(p, 5) && r.ev.s[0].reused <= 500);
        if (how == kShort) reused = r.ev.s[0].reused;
        CHECK(reused > 0 && (how == kNoRam ? r.ev.s[0].reused < reused : r.ev.s[0].reused == reused));
    }
}

// (gl-edit-reuse-144) A windowed conversation with restore points: an edited turn deep in the chat reuses the
// point before it - the answer equals the chat read from the start - whether the conversation stands on the
// card, parks in RAM, or rests in its file under a low RAM bound.  Without the points the same edit reads the
// whole chat again (the T4 failure this plan sets out to fix).
void window_points_case(bool device) {
    g_seat = device ? "device seat, window and points" : "host seat, window and points";
    const int64_t kEvery = 64;
    const auto window = [&](conv::StoreConfig& sc) {
        sc.window_cells = 256;   // (the window slides: a point's cells below the split live in the host region)
    };
    {   // no points: an edited turn mid-chat reuses nothing - the whole chat is read again (the seen failure)
        Rig r(device, 2, 0, 8, 64, "", 64, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig&) {
            window(sc);
        });
        auto p = prompt_of(1, 900);
        r.submit(0, p, 5);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(p, 5));
        p[450] = (p[450] + 7) % toy::kVocab;
        r.ev.s[1] = {};
        r.submit(1, p, 5);
        r.run();
        std::printf("window, no points: an edit at 450 reuses %lld\n", (long long) r.ev.s[1].reused);
        CHECK(r.ev.s[1].error.empty() && r.ev.s[1].toks == toy::toy_greedy(p, 5));
        CHECK(r.ev.s[1].reused == 0);   // (the reply-start checkpoint at 899 is no prefix of an edit at 450)
    }
    {   // with points: an edit at a quarter, a half, three quarters and the last turn of a 900-token chat each
        // reuses the point before it (thinned by their distance from the end, Qwen's grid - slot_grid.hpp)
        Rig r(device, 2, 0, 8, 64, "", 64, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig&) {
            window(sc), sc.point_every = kEvery;
        });
        auto p = prompt_of(1, 900);
        r.submit(0, p, 5);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(p, 5));
        for (const int64_t at : {225, 450, 675, 899}) {
            p[at] = (p[at] + 7) % toy::kVocab;   // (a chat's history diverges at its first change: the edits are cumulative)
            r.ev.s[1] = {};
            r.submit(1, p, 5);
            r.run();
            std::printf("window points: an edit at %lld reuses %lld\n", (long long) at, (long long) r.ev.s[1].reused);
            CHECK(r.ev.s[1].error.empty());
            CHECK(r.ev.s[1].toks == toy::toy_greedy(p, 5));   // the answer equals the chat read from the start
            CHECK(r.ev.s[1].reused > 0 && r.ev.s[1].reused <= at);
        }
    }
    {   // (the refusal's carve-out) the conversation parks in RAM: its points come back with it - a parked
        // record's cells are not in its views (r.cells is 0), so the refusal must not bind it
        Rig r(device, 2, 0, 8, 64, "", 64, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig&) {
            window(sc), sc.point_every = kEvery;
        });
        auto p = prompt_of(2, 900);
        r.submit(0, p, 5);
        r.run();
        CHECK(r.ev.s[0].error.empty());
        std::string err;
        conv::Record* x = r.store->records().at(0);
        CHECK(r.store->park(*x, err) && x->tier == conv::Tier::host && x->cells == 0);
        p[450] = (p[450] + 7) % toy::kVocab;
        r.ev.s[1] = {};
        r.submit(1, p, 5);
        r.run();
        std::printf("window points: a parked chat's edit at 450 reuses %lld\n", (long long) r.ev.s[1].reused);
        CHECK(r.ev.s[1].error.empty());
        CHECK(r.ev.s[1].toks == toy::toy_greedy(p, 5));
        CHECK(r.ev.s[1].reused > 0 && r.ev.s[1].reused <= 450);
    }
    {   // (low RAM, then a restore from the file) the RAM bound is under what the chat holds: it leaves to its
        // file; the edited chat fetches it back and reuses its point
        auto now = std::chrono::steady_clock::now();
        const std::string dir = temp_dir("wpoints", device);
        uint64_t need = 0;   // what a chat of this prompt holds (the measurement chat keeps no points)
        {
            Rig r(device, 1, 0);
            r.submit(0, prompt_of(3, 900), 8);
            r.run();
            need = r.store->device_bytes(*r.store->records().at(0)) + r.store->host_bytes();
        }
        Rig r(device, 2, 0, 8, 64, dir, 64, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
            window(sc), sc.point_every = kEvery;
            sc.clock = [&now] { return now; };
            sc.keep_bytes = need - 1;
            hc.idle_give_s = 10;
            hc.save_delay_s = 1000;
        });
        auto p = prompt_of(3, 900);
        r.submit(0, p, 5);
        r.run();
        CHECK(r.ev.s[0].error.empty());
        std::string err;
        conv::Record* x = r.store->records().at(0);
        CHECK(r.store->save(*x, err));
        now += std::chrono::seconds(11);
        r.loop->step();
        CHECK(x->tier == conv::Tier::file);
        p[225] = (p[225] + 7) % toy::kVocab;
        r.ev.s[1] = {};
        r.submit(1, p, 5);
        r.run();
        std::printf("window points: a filed chat's edit at 225 reuses %lld\n", (long long) r.ev.s[1].reused);
        CHECK(r.ev.s[1].error.empty());
        CHECK(r.ev.s[1].toks == toy::toy_greedy(p, 5));
        CHECK(r.ev.s[1].reused > 0 && r.ev.s[1].reused <= 225);
        std::filesystem::remove_all(dir);
    }
}

// (chat-restore-direct-145, review Finding 1) A WINDOWED conversation - a Tier::both part, the chat longer than
// its window - comes back with the switch on.  take_places takes the windowed part's host tier with the places
// and sets the split the read routes by (fill_piece: the cells below the split to the host region, the rest to
// the card); without the split every cell is routed to the card, the read fails past its cells, and the next
// ask drops the record - file and all (D-013) - so the chat is read from 0 instead.  The save is made with the
// window running (the file image holds the whole chat either way); the control proves the save reads windowed
// with the switch off, as window_points_case's filed chat does.
void windowed_direct_case(bool device) {
    g_seat = device ? "device seat, windowed direct restore" : "host seat, windowed direct restore";
    const std::string dir = temp_dir("wdirect", device);
    // (the chat (900) runs past the window: its cells part slides)
    const auto window = [](conv::StoreConfig& sc, sched::HostConfig&) { sc.window_cells = 256; };
    std::vector<int32_t> next;
    {
        Rig r(device, 1, 0, 4, 4, dir, 64, -1, toy::kContext, nullptr, 2048, window);
        r.submit(0, prompt_of(1, 900), 8);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks == toy::toy_greedy(prompt_of(1, 900), 8));
        next = cat(cat(prompt_of(1, 900), r.ev.s[0].toks), prompt_of(9, 4));
        r.store->save_all();
    }
    {   // (the control, over the same folder: the switch off comes back the parked way, windowed)
        Rig r(device, 1, 0, 4, 4, dir, 64, -1, toy::kContext, nullptr, 2048, window);
        r.submit(0, next, 10);
        r.run();
        CHECK(r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].toks == toy::toy_greedy(next, 10));
        CHECK(r.ev.s[0].reused > 0);
    }
    {   // with it on: the same chat comes back straight into its windowed places - and its save is not lost
        Rig r(device, 1, 0, 4, 4, dir, 64, -1, toy::kContext, nullptr, 2048, [](conv::StoreConfig& sc, sched::HostConfig&) {
            sc.window_cells = 256;
            sc.restore_direct = true;
        });
        r.submit(0, next, 10);
        r.run();
        CHECK(r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].toks == toy::toy_greedy(next, 10));
        CHECK(r.ev.s[0].reused > 0);   // (the windowed state came back whole: nothing read from 0, nothing dropped)
        CHECK(r.store->records().size() == 1);
        std::error_code ec;
        int files = 0;
        for (const auto& e : std::filesystem::directory_iterator(dir, ec))
            if (e.path().extension() == ".sgcv") ++files;
        CHECK(files == 1);   // (the save is the chat's: it was not refused and deleted)
    }
    std::filesystem::remove_all(dir);
}

// An answer ends beside another: the hook runs once, never while a chat opens or is read.
void ended_case(bool device) {
    g_seat = device ? "device seat, an answer ends beside others" : "host seat, an answer ends beside others";
    int at = 0, bad = 0;
    std::function<bool()> reading;
    Rig r(device, 3, 0, 8, 64, "", 50, -1, toy::kContext, nullptr, 2048, [&](conv::StoreConfig&, sched::HostConfig& hc) {
        hc.ended_every_s = 0, hc.beside_ms = 0;
        hc.on_ended = [&] { ++at, bad += reading && reading(); };
    });
    reading = [&] { return r.ev.s.count(2) > 0 && r.ev.s[2].toks.empty(); };
    r.submit(0, prompt_of(1, 5), 300);
    r.submit(1, prompt_of(2, 5), 4);
    while (r.ev.s[1].finish.empty()) r.loop->step();
    r.submit(2, prompt_of(3, 900), 4);
    r.run();
    CHECK(at >= 1 && at <= 2 && bad == 0);
}

// Two groups of reads whose calls outlast the starve limit: the second gets a part, then the first ends.
void starved_group_case(bool device) {
    g_seat = device ? "device seat, two groups of reads" : "host seat, two groups of reads";
    LanedModel::next_together = 2;
    Rig r(device, 5, 0, 8, 64, "", 200, -1, toy::kContext, nullptr, 2048,
          [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1, hc.read_starve_s = 0.3, hc.read_turn = 50; }, 2);
    LanedModel::next_together = 1;
    LanedModel& m = static_cast<LanedModel&>(*r.model);
    m.beside = true;
    r.submit(0, prompt_of(9, 5), 900);
    while (r.ev.s[0].toks.empty()) r.loop->step();
    std::atomic<bool> go{false};
    m.stand = &go, m.stand_read = true;
    for (int i = 1; i <= 4; ++i) r.submit(i, prompt_of(i, 300), 5);
    while (m.shared_reads == 0) r.loop->step();
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    go.store(true);
    r.run();
    std::vector<int> late;
    for (int i = 1; i <= 4; ++i) {
        CHECK(r.ev.s[i].toks == toy::toy_greedy(prompt_of(i, 300), 5));
        if (r.ev.s[i].read.front() == 50) late.push_back(i);
        else CHECK(r.ev.s[i].read.front() == 200);
    }
    CHECK((late == std::vector<int>{3, 4}) && m.wrong == 0);
}

// ... but a first group with only a few tokens left ends before the starved second.
void starved_last_piece_case(bool device) {
    g_seat = device ? "device seat, a read's last piece" : "host seat, a read's last piece";
    LanedModel::next_together = 2;
    Rig r(device, 5, 0, 8, 64, "", 200, -1, toy::kContext, nullptr, 2048,
          [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1, hc.read_starve_s = 0.3, hc.read_turn = 50; }, 2);
    LanedModel::next_together = 1;
    LanedModel& m = static_cast<LanedModel&>(*r.model);
    m.beside = true;
    r.submit(0, prompt_of(9, 5), 900);
    while (r.ev.s[0].toks.empty()) r.loop->step();
    std::atomic<bool> go{false};
    m.stand = &go, m.stand_read = true;
    for (int i = 1; i <= 4; ++i) r.submit(i, prompt_of(i, i <= 2 ? 206 : 300), 5);
    while (m.shared_reads == 0) r.loop->step();
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    go.store(true);
    while (r.ev.s[1].toks.empty() || r.ev.s[2].toks.empty()) r.loop->step();
    CHECK(r.ev.s[3].toks.empty() && r.ev.s[4].toks.empty() && r.ev.s[3].read.empty() && r.ev.s[4].read.empty());
    r.run();
    for (int i = 1; i <= 4; ++i) CHECK(r.ev.s[i].toks == toy::toy_greedy(prompt_of(i, i <= 2 ? 206 : 300), 5));
    CHECK(m.wrong == 0);
}

// A chat opened beside a read and an answer, the idle chats parked for it: nothing is freed while a graph on the card can
// need this thread.  With room on the card the idle chat's memory changes hands; without, the model lands its work first.
void quiet_memory_case(bool device) {
    g_seat = device ? "device seat, no free beside a read" : "host seat, no free beside a read";
    const auto p1 = prompt_of(1, 5), p2 = prompt_of(2, 140), p3 = prompt_of(3, 6), p4 = prompt_of(4, 120);
    for (const bool other_size : {false, true}) {
        Rig r(device, 4, 0, 8, 64, "", 40, -1, toy::kContext, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.decode_share = 1; }, 2);
        LanedModel& m = static_cast<LanedModel&>(*r.model);
        m.beside = true, m.asks = 40;
        r.mem->waits = [&] { return m.waits(); };
        r.submit(2, other_size ? p4 : p3, 2);   // ends, and stays on the card
        r.run();
        r.submit(0, p1, 200);
        while (r.ev.s[0].toks.empty()) r.loop->step();
        r.submit(1, p2, 8);
        while (!m.reading) r.loop->step();
        r.mem->cap = r.mem->card;
        const uint64_t parks = r.store->stats().parks;
        const int frees = r.mem->frees, lands = m.lands;
        r.submit(3, prompt_of(5, 6), 3);
        for (int i = 0; i < 20000 && r.ev.s[3].toks.empty(); ++i) r.loop->step();
        CHECK(!r.ev.s[3].toks.empty());
        CHECK(r.store->stats().parks > parks);
        if (other_size) CHECK(m.lands > lands && r.mem->frees > frees);
        r.mem->cap = SIZE_MAX;
        r.run();
        CHECK(r.mem->hangs == 0 && m.wrong == 0);
        CHECK(r.ev.s[0].toks == toy::toy_greedy(p1, 200) && r.ev.s[1].toks == toy::toy_greedy(p2, 8));
        CHECK(r.ev.s[3].toks == toy::toy_greedy(prompt_of(5, 6), 3));
    }
    {   // the memory itself: kept, taken again zeroed, given back at the quiet moment or for a need
        auto g = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
        bool busy = false, can = false;
        mem::QuietMemory q(*g);
        q.under_way = [&] { return busy; };
        q.land = [&] { return can; };
        char* a = static_cast<char*>(q.alloc(0, 4096));
        const std::vector<char> ones(4096, 1);
        std::vector<char> got(4096, 1);
        CHECK(a && q.copy(a, 0, ones.data(), -1, 4096));
        busy = true;
        q.release(a, 0);
        CHECK(g->frees == 0 && q.holds(0, 4096) && !q.holds(0, 2048));
        CHECK(q.freed(0) == 4096 && q.freed(-1) == 0);
        CHECK(q.alloc(0, 4096) == a && q.copy(got.data(), -1, a, 0, 4096) && got == std::vector<char>(4096, 0));
        q.release(a, 0);
        g->cap = g->card;
        CHECK(q.alloc(0, 2048) == nullptr && g->frees == 0);
        can = true;
        void* b = q.alloc(0, 2048);
        CHECK(b != nullptr && g->frees == 1);
        q.release(b, 0);
        q.bound(4096);
        CHECK(g->frees == 1 && q.holds(0, 2048));
        g->cap = SIZE_MAX;
        q.release(q.alloc(0, 4096), 0);
        q.bound(4096);   // (more than that is kept: it lands and goes back)
        CHECK(g->frees == 3 && !q.holds(0, 4096) && g->card == 0);
        q.release(q.alloc(0, 2048), 0);
        busy = false;
        q.let_go();
        CHECK(g->frees == 4 && g->card == 0);
    }
}

// A model whose prefill works in pieces and checks the host's stop flag between them (NemoChonk's passes):
// quit() during the first piece ends the read after that piece, with what was written kept.
struct PieceModel final : sm::Model {
    std::unique_ptr<sm::Model> m;
    std::atomic<bool> entered{false}, release{false};
    const std::atomic<bool>* stop_flag = nullptr;
    int pieces = 0;
    explicit PieceModel(std::unique_ptr<sm::Model> inner) : m(std::move(inner)) {}
    sm::Status bind(const BindInput& in) override { return m->bind(in); }
    void set_stop_flag(const std::atomic<bool>* flag) override { stop_flag = flag; }
    sm::Status prefill(const sm::SeqView& r, std::span<const int32_t> c, sm::ReadCtx& x) override {
        constexpr int64_t piece = 7;
        for (int64_t at = 0; at < (int64_t) c.size(); at += piece) {
            if (pieces == 0) {
                entered.store(true);
                for (int i = 0; i < 5000 && !release.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const int64_t n = std::min<int64_t>(piece, (int64_t) c.size() - at);
            sm::SeqView sv = r;
            sv.pos = r.pos + at;
            if (const sm::Status st = m->prefill(sv, c.subspan((size_t) at, (size_t) n), x); !st.ok) return st;
            ++pieces;
            if (stop_flag && stop_flag->load() && at + n < (int64_t) c.size())
                return sm::Status{true, "", true, at + n};
        }
        return {};
    }
    sm::Status decode(const sm::Step& s, sm::StepOut& o) override { return m->decode(s, o); }
    sm::spec::ModelDrafter* drafter() override { return m->drafter(); }
    sm::vision::Tower* tower() override { return m->tower(); }
};

// Where the loop says a call's logits window lies: the memory it was allocated in, not the seat's (a family whose head
// writes to host memory, Placement::logits_dev -1, runs on a device build too).
struct WhereModel final : sm::Model {
    std::unique_ptr<sm::Model> m = toy::make(sm::ModelConfig{});
    std::set<saguaro::sample::Where> read, step;
    sm::Status bind(const BindInput& in) override { return m->bind(in); }
    sm::Status prefill(const sm::SeqView& r, std::span<const int32_t> c, sm::ReadCtx& x) override {
        if (x.logits) read.insert(x.logits->where);
        return m->prefill(r, c, x);
    }
    sm::Status decode(const sm::Step& s, sm::StepOut& o) override { return step.insert(o.logits.where), m->decode(s, o); }
    sm::spec::ModelDrafter* drafter() override { return m->drafter(); }
};

void window_where_case(bool device, bool host_window) {
    g_seat = device ? "device seat, the logits window's memory" : "host seat, the logits window's memory";
    auto mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
    const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
    WhereModel model;
    model.bind({});
    conv::StoreConfig sc;
    sc.initial_cells = 16;
    sc.max_cells = toy::kContext;
    sc.resident = 4, sc.keep = 64;
    for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
    conv::Store store(spec, *mem, sc);
    Rec ev;
    sched::HostConfig hc;
    hc.rows = 1, hc.max_draft = 0, hc.chunk = 16, hc.stuck_ms = 60, hc.retry_ms = 5;
    const bool on_card = mem->device_backed() && !host_window;
    hc.head_dev = on_card ? 0 : -1;
    sched::HostLoop loop(model, spec, store, *mem, hc, ev);
    sched::Submit sub;
    sub.slot = 0, sub.prompt = prompt_of(1, 40), sub.max_new = 5, sub.params.greedy = true;
    loop.submit(std::move(sub));
    for (int i = 0; i < 100000 && !loop.idle(); ++i)
        if (!loop.step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
    using saguaro::sample::Where;
    const std::set<Where> want{on_card ? Where::kDevice : Where::kHost};
    CHECK(ev.s[0].finish == "length" && model.read == want && model.step == want);
}

void quit_between_pieces_case(bool device) {
    g_seat = device ? "device seat, quit between read pieces" : "host seat, quit between read pieces";
    auto mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
    const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
    auto sm = std::make_unique<PieceModel>(toy::make(sm::ModelConfig{}));
    sm->bind({});
    conv::StoreConfig sc;
    sc.initial_cells = 16;
    sc.max_cells = toy::kContext;
    sc.resident = 4, sc.keep = 64;
    for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
    conv::Store store(spec, *mem, sc);
    Rec ev;
    sched::HostConfig hc;
    hc.rows = 1, hc.max_draft = 0, hc.chunk = 28, hc.stuck_ms = 60, hc.retry_ms = 5;
    hc.head_dev = mem->device_backed() ? 0 : -1;
    auto loop = std::make_unique<sched::HostLoop>(*sm, spec, store, *mem, hc, ev);
    const auto p = prompt_of(1, 40);
    sched::Submit sub;
    sub.slot = 0, sub.prompt = p, sub.max_new = 10, sub.params.greedy = true;
    std::thread t([&] { loop->run(); });
    loop->submit(std::move(sub));
    for (int i = 0; i < 5000 && !sm->entered.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(sm->entered.load());
    loop->quit();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    sm->release.store(true);
    t.join();
    CHECK(ev.s[0].finish == "cancel");
    CHECK(sm->pieces == 1);
    CHECK(ev.s[0].toks.empty());
    // what the piece wrote stands: the same prompt on a fresh loop reuses it
    auto sm2 = std::make_unique<PieceModel>(toy::make(sm::ModelConfig{}));
    sm2->bind({});
    Rec ev2;
    auto loop2 = std::make_unique<sched::HostLoop>(*sm2, spec, store, *mem, hc, ev2);
    sched::Submit sub2;
    sub2.slot = 0, sub2.prompt = p, sub2.max_new = 5, sub2.params.greedy = true;
    loop2->submit(std::move(sub2));
    sm2->release.store(true);   // (no stop this time: the read runs to its end)
    for (int i = 0; i < 100000 && !loop2->idle(); ++i)
        if (!loop2->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
    CHECK(ev2.s[0].finish == "length");
    CHECK(ev2.s[0].reused == 7);   // the one piece the stop kept
}

// A chat cancelled inside a read call ends it at the family's next piece; what it read stands, and the next chat's read
// runs to its end.
void cancel_between_pieces_case(bool device) {
    g_seat = device ? "device seat, cancel between read pieces" : "host seat, cancel between read pieces";
    auto mem = std::make_unique<Gate>(device ? mem::make_device_part_memory() : mem::make_host_part_memory());
    const sm::ModelSpec spec = toy::describe(sm::ModelConfig{});
    PieceModel model(toy::make(sm::ModelConfig{}));
    model.bind({});
    conv::StoreConfig sc;
    sc.initial_cells = 16;
    sc.max_cells = toy::kContext;
    sc.resident = 4, sc.keep = 64;
    for (const sm::StatePart& p : spec.state) sc.part_dev.push_back(p.tiers == sm::Tier::host ? -1 : 0);
    conv::Store store(spec, *mem, sc);
    Rec ev;
    sched::HostConfig hc;
    hc.rows = 1, hc.max_draft = 0, hc.chunk = 28, hc.stuck_ms = 60, hc.retry_ms = 5;
    hc.head_dev = mem->device_backed() ? 0 : -1;
    sched::HostLoop loop(model, spec, store, *mem, hc, ev);
    auto ask = [&](int slot, int seed) {
        sched::Submit s;
        s.slot = slot, s.prompt = prompt_of(seed, 40), s.max_new = 5, s.params.greedy = true;
        loop.submit(std::move(s));
    };
    std::thread t([&] { loop.run(); });
    ask(0, 1);
    for (int i = 0; i < 5000 && !model.entered.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(model.entered.load());
    loop.cancel(3);   // (another slot's: nothing stops)
    CHECK(!model.stop_flag->load());
    loop.cancel(0);
    CHECK(model.stop_flag->load());
    ask(1, 2);
    ask(2, 1);   // (the first chat's prompt again)
    model.release.store(true);
    for (int i = 0; i < 5000 && !loop.idle(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    loop.quit();
    t.join();
    CHECK(ev.s[0].finish == "cancel" && ev.s[0].toks.empty());
    CHECK(ev.s[1].finish == "length" && ev.s[1].toks.size() == 5);
    CHECK(ev.s[2].finish == "length" && ev.s[2].reused == 7);   // (the one piece the cancel kept)
}

// ---- logprobs (host-logprobs-142): every written token's row -------------------------------------------------

// The row the loop owes for a written token: the toy's own logits at the toy's state after every token before
// it, the request's penalties over the last `last_n` of those, then the plain log-softmax in double - the
// test's own arithmetic, as runtime/sample/tests/sample_logprobs_test.cpp's (a positive logit divided by the
// repeat penalty, a non-positive one multiplied, frequency per count, presence once).  Drafting changes no
// token and no row: a written token's row is always the row of the state after every token before it, over the
// window of the last `last_n` of those - so the oracle needs no step simulation, drafted tokens included.
struct LpOracle {
    std::vector<int32_t> hist;   // the prompt and every token written so far
    uint64_t h = 0;              // the toy's state after `hist`
    int last_n = 0, k = 20;
    float rep = 1.0f, freq = 0.0f, pres = 0.0f;
    void seed(const std::vector<int32_t>& prompt, int last_n_, float rep_, float freq_, float pres_) {
        hist = prompt;
        last_n = last_n_, rep = rep_, freq = freq_, pres = pres_;
        for (int32_t t : prompt) h = toy::mix(h, t);
    }
    // the token the request's greedy pick writes next and the row it owes for it (nothing mutated)
    std::pair<int32_t, saguaro::sample::LogprobRow> next() const {
        std::vector<float> row((size_t) toy::kVocab);
        toy::write_logits(row.data(), h);
        std::vector<float> sc((size_t) toy::kVocab);
        const int n = std::min(last_n, (int) hist.size());
        float mx = -INFINITY;
        for (int v = 0; v < toy::kVocab; ++v) {
            int c = 0;
            for (int j = (int) hist.size() - n; j < (int) hist.size(); ++j) c += hist[j] == v;
            float x = row[v];
            if (c > 0) {
                x = x <= 0.0f ? x * rep : x / rep;
                x -= (float) c * freq + pres;
            }
            sc[v] = x;
            if (x > mx) mx = x;
        }
        double s = 0.0;
        for (float x : sc)
            if (x > -INFINITY) s += std::exp((double) x - (double) mx);
        const double lse = (double) mx + std::log(s);
        int32_t pick = 0;
        for (int v = 1; v < toy::kVocab; ++v)
            if (sc[v] > sc[pick]) pick = v;   // (strict >: the lower id on a tie, as the greedy kernel's)
        saguaro::sample::LogprobRow r;
        r.id = pick;
        r.lp = (float) ((double) sc[pick] - lse);
        std::vector<int> ord((size_t) toy::kVocab);
        for (int v = 0; v < toy::kVocab; ++v) ord[v] = v;
        const int kk = std::min(k, toy::kVocab);
        std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(),
                          [&](int a, int b) { return sc[a] > sc[b] || (sc[a] == sc[b] && a < b); });
        r.n = kk;
        for (int j = 0; j < kk; ++j) {
            r.top[j] = ord[j];
            r.top_lp[j] = (float) ((double) sc[ord[j]] - lse);
        }
        return {pick, r};
    }
    void advance(int32_t tok) { hist.push_back(tok), h = toy::mix(h, tok); }
};

bool lp_near(double a, double b) { return std::fabs(a - b) <= 1e-5 * (1.0 + std::fabs(b)); }

// One run's rows against the oracle, token by token: every written token its row (none missing, none extra),
// its id, its own logprob and its alternatives' ids and logprobs - and, when asked, the loop's own pick
void lp_check(const Rec::S& s_, const std::vector<int32_t>& toks, LpOracle& o, bool check_picks) {
    CHECK(s_.lps.size() == toks.size());
    const size_t n = std::min(toks.size(), s_.lps.size());
    for (size_t j = 0; j < n; ++j) {
        const auto [pick, want] = o.next();
        if (check_picks) CHECK(toks[j] == pick);
        const auto& got = s_.lps[j];
        CHECK(got.id == toks[j]);
        CHECK(got.n == want.n);
        CHECK(lp_near(got.lp, want.lp));
        for (int i = 0; i < got.n && i < want.n; ++i) {
            CHECK(got.top[i] == want.top[i]);
            CHECK(lp_near(got.top_lp[i], want.top_lp[i]));
        }
        o.advance(toks[j]);
    }
}

void lp_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), logprobs" : "host seat, logprobs";
    {   // greedy, no penalties: the tokens are the reference's and every written token's row is the row of the
        // state after every token before it - for k of 0 (the token's logprob alone), 1, 3, 20 and 25 (clamped)
        for (const int k : {0, 1, 3, 20, 25}) {
            Rig r(device, 2, 0, 4, 64, "", 7);
            const std::vector<int32_t> p = prompt_of(11, 23);
            r.submit(0, p, 30, -1, 0, 0, k);
            r.run();
            CHECK(r.ev.s[0].finish == "length" && r.ev.s[0].error.empty());
            CHECK(r.ev.s[0].toks == toy::toy_greedy(p, 30));
            LpOracle o;
            o.seed(p, 0, 1.0f, 0.0f, 0.0f);
            o.k = std::min(k, saguaro::sample::kTopLogprobs);
            lp_check(r.ev.s[0], r.ev.s[0].toks, o, true);
        }
    }
    {   // drafted: the tokens drafted and accepted get their rows too (drafting changes no token and no row)
        Rig r(device, 2, 3, 4, 64, "", 7);
        const std::vector<int32_t> p = prompt_of(12, 25);
        r.submit(0, p, 60, -1, 0, 0, 3);
        r.run();
        CHECK(r.ev.s[0].finish == "length" && r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].toks == toy::toy_greedy(p, 60));
        CHECK(r.ev.s[0].accepted > 0 && r.ev.s[0].accepted < r.ev.s[0].offered);
        LpOracle o;
        o.seed(p, 0, 1.0f, 0.0f, 0.0f);
        o.k = 3;
        lp_check(r.ev.s[0], r.ev.s[0].toks, o, true);
    }
    std::vector<int32_t> pen_toks;
    {   // the request's penalties over the cell's window: the row follows the window the pick over that cell
        // used - here the last 4 of the tokens before each, repeat 1.3, frequency 0.2, presence 0.1
        Rig r(device, 2, 0, 4, 64, "", 7);
        const std::vector<int32_t> p = prompt_of(14, 19);
        r.submit(0, p, 40, -1, 0, 0, 3, 4, 1.3f, 0.2f, 0.1f);
        r.run();
        CHECK(r.ev.s[0].finish == "length" && r.ev.s[0].error.empty());
        pen_toks = r.ev.s[0].toks;
        LpOracle o;
        o.seed(p, 4, 1.3f, 0.2f, 0.1f);
        o.k = 3;
        lp_check(r.ev.s[0], pen_toks, o, true);
    }
    {   // the same request drafted: drafting changes no token and no row - the rows are the plain run's, each
        // cell's over the window of the tokens before it (the row-t index within the step)
        Rig r(device, 2, 3, 4, 64, "", 7);
        const std::vector<int32_t> p = prompt_of(14, 19);
        r.submit(0, p, 40, -1, 0, 0, 3, 4, 1.3f, 0.2f, 0.1f);
        r.run();
        CHECK(r.ev.s[0].finish == "length" && r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].toks == pen_toks);
        LpOracle o;
        o.seed(p, 4, 1.3f, 0.2f, 0.1f);
        o.k = 3;
        lp_check(r.ev.s[0], r.ev.s[0].toks, o, true);
    }
    {   // a stop token: it is written, so it gets its row too, and the answer ends "stop"
        Rig r(device, 2, 0, 4, 64, "", 7);
        const std::vector<int32_t> p = prompt_of(13, 17);
        const auto ref = toy::toy_greedy(p, 30);
        const int32_t st = ref[7];
        size_t e = 0;
        while (e < ref.size() && ref[e] != st) ++e;
        CHECK(e < ref.size());
        const std::vector<int32_t> want(ref.begin(), ref.begin() + (long) e + 1);
        r.submit(0, p, 30, st, 0, 0, 5);
        r.run();
        CHECK(r.ev.s[0].finish == "stop" && r.ev.s[0].error.empty());
        CHECK(r.ev.s[0].toks == want);
        LpOracle o;
        o.seed(p, 0, 1.0f, 0.0f, 0.0f);
        o.k = 5;
        lp_check(r.ev.s[0], want, o, true);
    }
    {   // not asked: no rows at all and the answer as before - no cost when the request does not ask
        Rig r(device, 2, 2, 4, 64, "", 7);
        const std::vector<int32_t> p = prompt_of(15, 21);
        r.submit(0, p, 25);
        r.run();
        CHECK(r.ev.s[0].finish == "length" && r.ev.s[0].toks == toy::toy_greedy(p, 25) && r.ev.s[0].lps.empty());
    }
}

// shared-openings-gl-142: a named cut inside the first user message is a shared opening, behind
// HostConfig::root_doc (off by default).  The cut is named by the request (Submit::root_doc), checked by
// conv::root_cut, and then the ordinary root path takes it: the first chat reads the document and saves
// the state at the cut, later chats mount it, and the answers are the toy model's either way.
void root_doc_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), a named document cut" : "host seat, a named document cut";
    const int32_t T = 250;
    auto low = [](std::vector<int32_t> p) {
        for (int32_t& t : p) t %= 240;
        return p;
    };
    const auto sys = cat({T, 1}, low(prompt_of(20, 40)));        // 42 tokens: the leading run
    const auto doc = low(prompt_of(50, 40));                    // 40 tokens: the shared document
    const auto tail = std::vector<int32_t>{T, 3};
    auto chat = [&](int user) {   // the document is the first user turn's opening, before its question
        return cat(cat(cat(sys, cat({T, 2}, doc)), low(prompt_of(user, 15))), tail);
    };
    const int64_t k = (int64_t) sys.size() + 2 + (int64_t) doc.size();   // 84: the document's end
    auto rig_on = [&](int rows, int64_t root_min = 32, std::string dir = "", int resident = 4, int keep = 64) {
        return std::make_unique<Rig>(device, rows, 3, resident, keep, dir, 7, T, toy::kContext, nullptr, root_min,
                                      [](conv::StoreConfig&, sched::HostConfig& hc) { hc.root_doc = true; });
    };
    const auto a = chat(21), b = chat(22), c = chat(23);
    {   // conv::root_cut's checks, on the prompt shape above (last turn boundary at 99)
        CHECK(conv::root_cut(a, T, 32, k) == k);
        CHECK(conv::root_cut(a, T, 32, k + 1) == k + 1);
        CHECK(conv::root_cut(a, T, 100, k) == -1);   // below root_min
        CHECK(conv::root_cut(a, T, 32, (int64_t) sys.size()) == -1);   // at the leading run's end, not past it
        CHECK(conv::root_cut(a, T, 32, 99) == -1);   // at the last turn boundary
        CHECK(conv::root_cut(a, T, 32, 100) == -1);  // past the last turn boundary
        CHECK(conv::root_cut(std::vector<int32_t>{1, 2, 3}, T, 1, 2) == -1);   // no turn token
        CHECK(conv::root_cut(a, -1, 32, k) == -1);
    }
    {   // same opening, different endings: chat 1 reads it, chat 2 and a third take the cut
        auto r = rig_on(2);
        r->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[0].reused == 0 && r->ev.s[0].toks == toy::toy_greedy(a, 12));
        CHECK(r->store->stats().roots == 1 && r->store->stats().root_uses == 0);
        const uint64_t read_before = r->loop->stats().prefill_tokens;
        r->submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[1].reused == k && r->ev.s[1].toks == toy::toy_greedy(b, 12));
        CHECK(r->loop->stats().prefill_tokens - read_before == b.size() - (size_t) k);
        r->submit(2, c, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[2].reused == k && r->ev.s[2].toks == toy::toy_greedy(c, 12));
        CHECK(r->store->stats().roots == 1 && r->store->stats().root_uses == 2);
        // an opening that differs in the document's last token shares nothing
        auto diff = doc;
        diff.back() = (diff.back() + 1) % 240;
        const auto d = cat(cat(cat(sys, cat({T, 2}, diff)), low(prompt_of(21, 15))), tail);
        r->submit(3, d, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[3].reused == 0 && r->ev.s[3].toks == toy::toy_greedy(d, 12));
        CHECK(r->store->stats().roots == 2 && r->store->stats().root_uses == 2);
        // another document entirely: its own root, not the first one's
        const auto other = cat(cat(cat(sys, cat({T, 2}, low(prompt_of(51, 40)))), low(prompt_of(21, 15))), tail);
        r->submit(4, other, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[4].reused == 0 && r->ev.s[4].toks == toy::toy_greedy(other, 12));
        CHECK(r->store->stats().roots == 3);
    }
    {   // the switch off: the named cut is ignored, today's system opening (42) stands
        Rig r(device, 2, 3, 4, 64, "", 7, T, toy::kContext, nullptr, 32);
        r.submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r.run();
        CHECK(r.store->stats().roots == 1);
        r.submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r.run();
        CHECK(r.ev.s[1].reused == (int64_t) sys.size() && r.ev.s[1].toks == toy::toy_greedy(b, 12));
    }
    {   // a cut below root_min, or at the last turn boundary: ignored, the scan stands (42, or none)
        auto r = rig_on(2, 100);
        r->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[0].reused == 0 && r->store->stats().roots == 0 && r->ev.s[0].toks == toy::toy_greedy(a, 12));
        auto q = rig_on(2);
        q->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, 99);
        q->run();
        q->submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, 99);
        q->run();
        CHECK(q->ev.s[1].reused == (int64_t) sys.size() && q->ev.s[1].toks == toy::toy_greedy(b, 12));
    }
    {   // donor gone first (and parked past the resident count): the sharer and a third still take the cut
        auto r = rig_on(2, 32, "", /*resident=*/1);
        r->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        r->submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[1].reused == k && r->ev.s[1].toks == toy::toy_greedy(b, 12));
        CHECK(r->store->stats().parks >= 1);   // giving memory back: resident 1 parks the idle one
        const auto next = cat(cat(b, r->ev.s[1].toks), {T, 2, 5, T, 3});   // the sharer goes on from its own state
        r->submit(2, next, 12);
        r->run();
        CHECK(r->ev.s[2].reused > k && r->ev.s[2].toks == toy::toy_greedy(next, 12));
        for (conv::Record* x : r->store->records())   // donor and sharer both gone
            if (!x->root) r->store->drop(*x);
        r->submit(3, c, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[3].reused == k && r->ev.s[3].toks == toy::toy_greedy(c, 12));
    }
    {   // sharer gone first: the donor's state is untouched and goes on; then the root outlives both
        auto r = rig_on(2);
        r->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        r->submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[1].reused == k);
        for (conv::Record* x : r->store->records())   // the sharer's record only
            if (!x->root && x->fed.size() >= b.size() && std::equal(x->fed.begin(), x->fed.begin() + (std::ptrdiff_t) b.size(), b.begin()))
                r->store->drop(*x);
        const auto next = cat(cat(a, r->ev.s[0].toks), {T, 2, 5, T, 3});
        r->submit(2, next, 12);
        r->run();
        CHECK(r->ev.s[2].reused > k && r->ev.s[2].toks == toy::toy_greedy(next, 12));
        for (conv::Record* x : r->store->records())
            if (!x->root) r->store->drop(*x);
        r->submit(3, c, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[3].reused == k && r->ev.s[3].toks == toy::toy_greedy(c, 12));
    }
    {   // the first chat saved meanwhile: a restart takes the cut from its file
        const std::string dir = (std::filesystem::temp_directory_path() /
                                  ("host_loop_test-rootdoc-" + std::to_string(TEST_GETPID()) + (device ? "-d" : "-h"))).string();
        std::filesystem::remove_all(dir);
        {
            auto r = rig_on(1, 32, dir);
            r->submit(0, a, 6, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
            r->run();
            r->store->save_all();
        }
        auto r = rig_on(1, 32, dir);
        r->submit(0, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[0].reused == k && r->ev.s[0].toks == toy::toy_greedy(b, 12));
        r->store->save_all();   // both saved now
        std::filesystem::remove_all(dir);
    }
    {   // too little memory for the copy: the chat reads as today, and the cut is not re-tried
        auto r = rig_on(2);
        r->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->store->stats().roots == 1);
        // room for the new record's four first allocations (16 cells + its fixed parts), then none:
        // the mount's growth to 128 cells refuses, parking the donor frees room but the retry refuses too,
        // and the first read chunk (11 cells) fits
        r->mem->alloc_budget = 4;
        r->submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        for (int i = 0; i < 100 && r->ev.s[1].read.empty(); ++i) r->loop->step();
        CHECK(!r->ev.s[1].read.empty() && r->ev.s[1].toks.empty());   // read as today, past the failed copy
        r->mem->alloc_budget = -1;
        r->run();
        CHECK(r->ev.s[1].reused == 0 && r->ev.s[1].toks == toy::toy_greedy(b, 12));
        CHECK(r->store->stats().root_uses == 0 && r->store->stats().roots == 1);
        r->mem->bad_copies = 1;   // the copy itself fails: read anew again
        r->submit(2, c, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[2].reused == 0 && r->ev.s[2].toks == toy::toy_greedy(c, 12) && r->ev.s[2].error.empty());
    }
    {   // two chats at once with the same named cut: the document is read once
        auto r = rig_on(2);
        r->submit(0, a, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->submit(1, b, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, k);
        r->run();
        CHECK(r->ev.s[0].reused == 0 && r->ev.s[1].reused == k);
        CHECK(r->ev.s[0].toks == toy::toy_greedy(a, 12) && r->ev.s[1].toks == toy::toy_greedy(b, 12));
        CHECK(r->loop->stats().prefill_tokens == a.size() + b.size() - (size_t) k);
    }
}

// SAGUARO_HOST_GIVEWAY_TABLE (ref/ELASTIC-HOST-PLAN.md 5.1, host-giveway-142 step 3): the card budget asks the
// compiled give-way table's order (config::kGiveWayOrder) instead of the single give_way at the cache's floor.  A
// fake family records the rank sequence the walk asks: enough at the first rank, all ranks needed, nothing gives
// (the request waits as today - the walk adds no new end), and a chat that is being saved (rank 1 never touches
// it - its memory is lent to the writer, LIFE-11).
namespace {

// The fake family: per-rank pools it gives from, recording every ask (rank, want) in the walk's order.
struct GwFamily {
    std::vector<std::pair<int, uint64_t>> order;   // (rank, want) asked, in order
    std::map<int, uint64_t> pool, given;           // rank -> bytes it can give / has given
    uint64_t give(int rank, uint64_t want) {
        order.push_back({rank, want});
        uint64_t left = 0;
        if (auto it = pool.find(rank); it != pool.end()) left = it->second - given[rank];
        uint64_t n = want < left ? want : left;
        given[rank] += n;
        return n;
    }
};

// Wire a recording table walk into a CardBudget (host_main's wiring, over the fake family): ranks 1, 5 and 7,
// each recording its ask.  The lambdas outlive the call, so they capture only `fam` (the owner is copied in).
void wire_giveway(app::CardBudget& cards, GwFamily& fam) {
    cards.table = true;
    cards.sources.push_back({app::give_way_rank("saved_ram_copies"), "saved copies", false,
        [&fam](int, uint64_t w) -> uint64_t { return fam.give(1, w); }});
    cards.sources.push_back({app::give_way_rank("expert_ram_tier"), "expert RAM tier", false,
        [&fam](int, uint64_t w) -> uint64_t { return fam.give(5, w); }});
    cards.sources.push_back({app::give_way_rank("expert_vram_cache"), cards.name, true,
        [&fam](int, uint64_t w) -> uint64_t { return fam.give(7, w); }});
}

}  // namespace

void giveway_table_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), give-way table" : "host seat, give-way table";
    using GWOrder = std::vector<std::pair<int, uint64_t>>;
    app::CacheFit f;
    f.slots = {10};
    f.floor = {4};
    f.slot_bytes = {100};   // room = (10 - 4) x 100 = 600; whole slots of 100

    {   // enough at the first rank: rank 1 (saved RAM copies) covers the want, the walk stops there
        app::CardBudget b;
        b.init({3}, {1000}, f);
        GwFamily fam;
        fam.pool[1] = 1000;   // rank 1 gives plenty; ranks 5/7 have nothing
        wire_giveway(b, fam);
        // shortfall: used 1000 + 300 over state 1000 -> want 300
        const uint64_t got = b.make_room(3, 1000, 300, false, 42);
        CHECK(got == 300);
        CHECK((fam.order == GWOrder{{1, 300}}));                       // (only rank 1 asked)
        CHECK(b.given[0] == 0 && b.state[0] == 1000);                  // (a RAM rank's give is not booked)
        CHECK(b.floor_hits == 0);
    }
    {   // all ranks needed: rank 1 and 5 give part, the cache (rank 7) the rest, in the table's order
        app::CardBudget b;
        b.init({3}, {1000}, f);
        GwFamily fam;
        fam.pool[1] = 100;
        fam.pool[5] = 100;
        fam.pool[7] = 1000;
        wire_giveway(b, fam);
        const uint64_t got = b.make_room(3, 1000, 300, false, 42);
        CHECK(got == 300);
        CHECK((fam.order == GWOrder{{1, 300}, {5, 200}, {7, 100}}));   // (asked 1, then 5, then 7)
        CHECK(b.given[0] == 100 && b.state[0] == 1100);                // (only the cache rank's give is booked)
    }
    {   // nothing gives: every rank asked in order, all give nothing, make_room returns 0 - the request then waits
        // or is refused exactly as the single path's 0 does (wait_shortfall_cases, the alone-and-nothing case)
        app::CardBudget b;
        b.init({3}, {1000}, f);
        GwFamily fam;   // (no pools: nothing gives)
        wire_giveway(b, fam);
        const uint64_t got = b.make_room(3, 1000, 300, false, 42);
        CHECK(got == 0);
        CHECK((fam.order == GWOrder{{1, 300}, {5, 300}, {7, 300}}));   // (every rank asked, in order)
        CHECK(b.given[0] == 0 && !b.gave[0]);
    }
    {   // the cache rank is still floor-capped in the walk (G3): a want past the room gives only down to it
        app::CardBudget b;
        b.init({3}, {1000}, f);
        GwFamily fam;
        fam.pool[7] = 100000;   // (the cache would give plenty, but the floor caps it)
        wire_giveway(b, fam);
        const uint64_t got = b.make_room(3, 1000, 5000, false, 42);   // (want 5000 > room 600)
        CHECK(got == 600);
        CHECK(b.floor_hits == 1 && b.given[0] == 600);
    }

    if (device) {   // (the budget path is the card's: a host seat never calls make_room)
        // nothing gives through the real Store's path: the answer ends as it does today, the walk ran
        struct Wiring {
            app::CardBudget cards;
            conv::Store* store = nullptr;
        };
        auto w = std::make_shared<Wiring>();
        GwFamily fam;   // (nothing gives)
        auto set = [&](conv::StoreConfig& sc, sched::HostConfig&) {
            w->cards.init({0}, {0}, f);   // (state 0: every allocation is short, the walk runs)
            wire_giveway(w->cards, fam);
            sc.make_room = [w](int dev, size_t bytes, bool failed, uint64_t conv) {
                if (w->store) w->cards.make_room(dev, w->store->card_bytes(dev), bytes, failed, conv);
            };
            sc.shortfall = [w](int dev, size_t bytes) -> uint64_t {
                return w->store ? w->cards.shortfall(dev, w->store->card_bytes(dev), bytes) : 0;
            };
        };
        const auto p1 = prompt_of(71, 20);
        Rig r(device, 2, 3, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, set);
        w->store = r.store.get();
        r.submit(0, p1, 300);
        while (r.ev.s[0].toks.size() < 40) r.loop->step();
        r.mem->cap = r.mem->card;   // (the card refuses every growth from here)
        r.run();
        CHECK(!fam.order.empty());                                   // (the walk ran through the Store)
        CHECK(r.ev.s[0].finish == "memory" && r.loop->stats().memory_ends >= 1);   // (ends as today, no new end)
        const auto ref = toy::toy_greedy(p1, 300);
        CHECK(r.ev.s[0].toks.size() >= 40 &&
              std::equal(r.ev.s[0].toks.begin(), r.ev.s[0].toks.end(), ref.begin()));
    }

    {   // a chat that is being saved: rank 1 gives the clean parked copy and never touches the one being saved
        const std::string dir = temp_dir("giveway", device);
        std::atomic<bool> stuck{false};
        std::atomic<int> waiting{0};
        auto set = [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
            hc.save_delay_s = 0;
            sc.io_tap = [&](bool) {
                ++waiting;
                while (stuck) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                --waiting;
            };
        };
        GwFamily fam;
        app::CardBudget b;
        conv::Store* st = nullptr;
        b.init({0}, {1000}, f);
        b.table = true;
        b.sources.push_back({app::give_way_rank("saved_ram_copies"), "saved copies", false,
            [&](int, uint64_t w) -> uint64_t {
                const uint64_t n = st ? st->give_saved_copies(w) : 0;
                fam.order.push_back({1, w});
                return n;
            }});
        const auto pA = prompt_of(61, 20), pB = prompt_of(62, 20);
        Rig r(device, 2, 0, 4, 64, dir, 7, -1, toy::kContext, nullptr, 2048, set);
        st = r.store.get();
        r.submit(0, pA, 8);
        r.run();
        r.submit(1, pB, 8);
        r.run();
        auto recs = r.store->records();
        CHECK(recs.size() == 2);
        conv::Record* A = recs[0];
        conv::Record* B = recs[1];
        std::string err;
        CHECK(r.store->save(*B, err) && r.store->park(*B, err));   // B: a clean parked copy (file current, tier host)
        CHECK(B->tier == conv::Tier::host && !B->dirty && !B->file.empty());
        A->dirty = true;   // (the loop's turn save of it is done; its next turn's changes make it save again)
        stuck = true;
        CHECK(r.store->begin_save(*A, err) && A->save != nullptr);   // A: being saved, its memory lent to the writer
        const uint64_t got = b.make_room(0, 1000, 300, false, 42);
        CHECK(got > 0);
        CHECK(B->tier == conv::Tier::file);                          // (B left RAM for its file)
        CHECK(A->save != nullptr && A->tier == conv::Tier::device);  // (A being saved: never touched)
        CHECK((fam.order == GWOrder{{1, 300}}));                     // (rank 1 asked once)
        stuck = false;
        r.store->wait_io();
        std::filesystem::remove_all(dir);
    }
}

// (hy4-give-144, design 6.7) a family that gives way is asked while a chat grows: host_main's book_as_used wiring
// (cards.give_way / take_back to the family itself - the single give_way, no table) asked through the Store's
// growth, and a settled quiet point taking back what the chats no longer fill (the host's on_ended path).  The
// family records every ask; the answer is the reference's.
namespace {

// The fake family of the single give_way path: a per-dev pool it gives from, recording every ask.
struct GwModel {
    std::vector<std::pair<int, uint64_t>> asked;   // (give_way: dev, want)
    std::vector<uint64_t> took;                    // (take_back: want)
    std::map<int, uint64_t> pool, given;           // dev -> bytes it can give / has given
    uint64_t give(int dev, uint64_t want) {
        asked.push_back({dev, want});
        uint64_t left = 0;
        if (auto it = pool.find(dev); it != pool.end()) left = it->second - given[dev];
        uint64_t n = want < left ? want : left;
        given[dev] += n;
        return n;
    }
    uint64_t take(int, uint64_t want) {
        took.push_back(want);
        return want;   // (the fake takes it all back)
    }
};

}  // namespace

void giveway_family_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), give-way family" : "host seat, give-way family";
    app::CacheFit f;
    f.slots = {10};
    f.floor = {4};
    f.slot_bytes = {100};   // room = (10 - 4) x 100 = 600; whole slots of 100

    {   // a settled quiet point takes back what the chats no longer fill: after a give, take_back is asked with the
        // budget's surplus over what is used (the bytes the family took are booked out of given and state)
        app::CardBudget b;
        b.init({0}, {1000}, f);
        GwModel fam;
        fam.pool[0] = 1000;
        b.give_way = [&fam](int dev, uint64_t w) { return fam.give(dev, w); };
        b.take_back = [&fam](int dev, uint64_t w) { return fam.take(dev, w); };
        // shortfall: used 1000 + 300 wanted against state 1000 -> want 300, the family gives it
        const uint64_t got = b.make_room(0, 1000, 300, false, 42);
        CHECK(got == 300);
        CHECK((fam.asked == std::vector<std::pair<int, uint64_t>>{{0, 300}}));
        CHECK(b.given[0] == 300 && b.state[0] == 1300);
        const uint64_t back = b.quiet(0, 1000, true);
        CHECK(back == 300);
        CHECK((fam.took == std::vector<uint64_t>{300}));
        CHECK(b.state[0] == 1000 && b.given[0] == 0);
    }

    if (!device) return;   // (the Store's growth path is the card's: a host seat never calls make_room)

    {   // a chat grows past the budget: the family's give_way is asked through the Store's growth (host_main's
        // wiring - sc.make_room / sc.shortfall over the budget's cards), the bytes it gave are booked into the
        // budget's state, and the answer is the reference's (the give moves the experts, never the tokens)
        struct Wiring {
            app::CardBudget cards;
            conv::Store* store = nullptr;
        };
        auto w = std::make_shared<Wiring>();
        GwModel fam;
        fam.pool[0] = 100000;   // (plenty: every growth is covered)
        auto set = [&](conv::StoreConfig& sc, sched::HostConfig&) {
            w->cards.init({0}, {500}, f);   // (state 500: the chat's first growth is short of it)
            w->cards.give_way = [&fam](int dev, uint64_t b) { return fam.give(dev, b); };
            w->cards.take_back = [&fam](int dev, uint64_t b) { return fam.take(dev, b); };
            sc.make_room = [w](int dev, size_t bytes, bool failed, uint64_t conv) {
                if (w->store) w->cards.make_room(dev, w->store->card_bytes(dev), bytes, failed, conv);
            };
            sc.shortfall = [w](int dev, size_t bytes) -> uint64_t {
                return w->store ? w->cards.shortfall(dev, w->store->card_bytes(dev), bytes) : 0;
            };
        };
        const auto p1 = prompt_of(71, 20);
        Rig r(device, 2, 3, 4, 64, "", 7, -1, toy::kContext, nullptr, 2048, set);
        w->store = r.store.get();
        r.submit(0, p1, 300);
        r.run();
        CHECK(!fam.asked.empty());                                   // (the family was asked while the chat grew)
        for (const auto& a : fam.asked) CHECK(a.second > 0 && a.first == 0);
        CHECK(w->cards.given[0] > 0 && w->cards.state[0] > 500);     // (what it gave is booked)
        CHECK(r.ev.s[0].finish != "memory" && r.ev.s[0].finish != "error");
        const auto ref = toy::toy_greedy(p1, 300);
        CHECK(r.ev.s[0].toks.size() <= ref.size() &&
              std::equal(r.ev.s[0].toks.begin(), r.ev.s[0].toks.end(), ref.begin()));
    }
}

// The wire's sampling table as QFN's request path reads it (engines/qfn's admission_parse.hpp adm_parse:221-287):
// an absent top_p is 1.0 - the cut off - not the Params struct's 0.95 (a request that names no top_p sampled the
// whole top_k list on saguaro-qfn and would answer differently here); min_p clamps to 0..1 (adm_parse's
// std::clamp); penalty_last_n is the engine's window, 0..4096 (adm_parse's std::max, generate.cpp's
// kPenaltyWindowCap).
void sampling_parse_case() {
    g_seat = "sampling parse";
    auto ival = [](int64_t i) { wire::Value v; v.t = wire::Value::T::Int; v.i = i; return v; };
    auto dval = [](double d) { wire::Value v; v.t = wire::Value::T::Real; v.d = d; return v; };
    auto sval = [](const std::string& s) { wire::Value v; v.t = wire::Value::T::Str; v.s = s; return v; };
    // An absent key keeps QFN's request-path default: greedy, top_p 1.0, top_k 20, no penalties, no seed.
    {
        wire::Kv kv;
        std::vector<int32_t> stop;
        auto p = serve::params_from(kv, &stop);
        CHECK(sample::greedy_request(p));
        CHECK(p.top_p == 1.0f);
        CHECK(p.top_k == 20);
        CHECK(p.min_p == 0.0f);
        CHECK(p.penalty_last_n == 0);
        CHECK(p.penalty_repeat == 1.0f && p.penalty_freq == 0.0f && p.penalty_present == 0.0f);
        CHECK(p.seed == 0);
        CHECK(stop.empty());
    }
    // A positive temperature samples; 0 (or below) is greedy, as QE sends no temperature key for a greedy request.
    {
        wire::Kv kv{{"temperature", dval(0.7)}};
        auto p = serve::params_from(kv, nullptr);
        CHECK(!p.greedy);
        CHECK(p.temperature == 0.7f);
        CHECK(p.top_p == 1.0f);   // (the cut off unless the request names one: QFN's default, not the struct's 0.95)
    }
    {
        wire::Kv kv{{"temperature", dval(0.0)}};
        CHECK(sample::greedy_request(serve::params_from(kv, nullptr)));
    }
    // min_p clamps to 0..1 (admission_parse.hpp:282): above 1 keeps the head alone on saguaro-qfn (clamped to 1),
    // below 0 is off (clamped to 0) - never the raw value (a min_p above 1 there sampled on, here would keep one).
    {
        wire::Kv kv{{"min_p", dval(5.0)}};
        CHECK(serve::params_from(kv, nullptr).min_p == 1.0f);
    }
    {
        wire::Kv kv{{"min_p", dval(-1.0)}};
        CHECK(serve::params_from(kv, nullptr).min_p == 0.0f);
    }
    // penalty_last_n: the engine's window caps at 4096 (generate.cpp:1084's kPenaltyWindowCap, applied at
    // generate.cpp:17020) and a negative one is 0 (admission_parse.hpp:283) - a request's huge one must not
    // size a huge penalty history per row (host_loop.cpp's hist_), as the cap did on saguaro-qfn.
    {
        wire::Kv kv{{"penalty_last_n", ival(100000)}};
        CHECK(serve::params_from(kv, nullptr).penalty_last_n == 4096);
    }
    {
        wire::Kv kv{{"penalty_last_n", ival(2147483647)}};
        CHECK(serve::params_from(kv, nullptr).penalty_last_n == 4096);
    }
    {
        wire::Kv kv{{"penalty_last_n", ival(-5)}};
        CHECK(serve::params_from(kv, nullptr).penalty_last_n == 0);
    }
    // The stop ids: comma-joined, as serve/model_host.py's _sampling_kv writes them.
    {
        wire::Kv kv{{"stop", sval("12,34,0")}};
        std::vector<int32_t> stop;
        serve::params_from(kv, &stop);
        CHECK((stop == std::vector<int32_t>{12, 34, 0}));
    }
    // A request's own seed rides as it is; 0 (absent) the loop replaces with a time seed (host_loop.cpp:764).
    {
        wire::Kv kv{{"seed", ival(42)}};
        CHECK(serve::params_from(kv, nullptr).seed == 42);
    }
}

// (read-join-144) A prompt that arrives while another is being read joins that read at the next chunk boundary:
// with HostConfig::read_join on and the family saying it can (Model::reads_yield, Model::reads_together), the
// waiting rows ride the running read's next call (read_group's shared Model::read_begin(span)), as saguaro-qfn's
// br_feed feeds the waiting reads' pieces with the running ones (generate.cpp:12265).  Counted, before (the
// switch off - every waiting prompt takes a read call of its own) and after (on): the read calls each prompt
// waited through, from its arrival to its first token, and the running read's own.
void read_join_cases(bool device) {
    g_seat = device ? "device seat, a prompt joins a running read" : "host seat, a prompt joins a running read";
    constexpr int64_t kChunk = 16;
    auto rig = [&](bool join, int rows) {
        return std::make_unique<Rig>(device, rows, 0, 64, 64, "", (int) kChunk, -1, toy::kContext, nullptr, 0,
              [join](conv::StoreConfig&, sched::HostConfig& hc) { hc.read_join = join; }, 1, 1, "toy-join");
    };
    // 1 long + n shorts, each arriving at a chunk boundary of the long read
    for (const int n : {1, 8, 15}) {
        const int64_t long_len = kChunk * (n + 4);   // the long read outlasts every arrival
        int64_t long_calls[2] = {0, 0}, total_calls[2] = {0, 0};
        std::vector<int> short_wait[2];
        for (const int j : {0, 1}) {   // 0: read_join off (today), 1: on
            const bool join = j != 0;
            auto r = rig(join, n + 2);
            auto& c = toy::read_counts_of(*r->model);
            std::map<int, int> first_at;   // slot -> the read calls when its first token landed
            std::set<int> seen;
            const auto note = [&] {
                for (int slot = 0; slot <= n; ++slot) {
                    auto it = r->ev.s.find(slot);
                    if (it == r->ev.s.end() || it->second.toks.empty()) continue;
                    if (seen.insert(slot).second) first_at[slot] = c.calls;
                }
            };
            const auto pl = prompt_of(11, (int) long_len);
            r->submit(0, pl, 2);
            std::vector<int> at_arrival(n);
            for (int i = 0; i < n; ++i) {
                for (int g = 0; g < 100000 && (int64_t) r->ev.s[0].read.size() < i + 1; ++g)
                    if (!r->loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
                note();
                at_arrival[i] = c.calls;
                r->submit(i + 1, prompt_of(20 + i, 8), 2);
            }
            for (int g = 0; g < 200000 && !r->loop->idle(); ++g) {
                if (!r->loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
                note();
            }
            note();
            long_calls[j] = first_at.count(0) ? first_at[0] : c.calls;
            total_calls[j] = c.calls;
            short_wait[j].assign(n, -1);
            for (int i = 0; i < n; ++i)
                if (first_at.count(i + 1)) short_wait[j][i] = first_at[i + 1] - at_arrival[i];
            CHECK(r->ev.s[0].toks == toy::toy_greedy(pl, 2));
            for (int i = 0; i < n; ++i)
                CHECK(r->ev.s[i + 1].toks == toy::toy_greedy(prompt_of(20 + i, 8), 2));
        }
        const int worst0 = *std::max_element(short_wait[0].begin(), short_wait[0].end());
        const int worst1 = *std::max_element(short_wait[1].begin(), short_wait[1].end());
        std::fprintf(stderr, "[read-join] 1 long + %2d short, each at a chunk: the long read's own calls %lld -> %lld "
                     "(its speed kept), the model's read calls %lld -> %lld, the worst short's wait %d -> %d;\n"
                     "            each short waited:", n, (long long) long_calls[0], (long long) long_calls[1],
                     (long long) total_calls[0], (long long) total_calls[1], worst0, worst1);
        for (int i = 0; i < n; ++i)
            std::fprintf(stderr, " s%d %d->%d", i, short_wait[0][i], short_wait[1][i]);
        std::fprintf(stderr, "\n");
        CHECK(long_calls[1] <= long_calls[0]);   // the running read's own chunks: the join does not slow it (its speed kept)
        CHECK(total_calls[1] <= total_calls[0]);   // ... but the shorts ride its chunks instead of each taking a call
        CHECK(worst1 <= worst0);   // and the worst-waiting short waits no longer for it
    }
    // two longs: the join takes them together at a boundary; each still answers as the toy's greedy continuation
    {
        int64_t calls[2] = {0, 0};
        for (const int j : {0, 1}) {
            const bool join = j != 0;
            auto r = rig(join, 3);
            auto& c = toy::read_counts_of(*r->model);
            const auto p0 = prompt_of(31, 200), p1 = prompt_of(32, 200);
            r->submit(0, p0, 2);
            r->submit(1, p1, 2);
            r->run();
            calls[j] = c.calls;
            CHECK(r->ev.s[0].toks == toy::toy_greedy(p0, 2));
            CHECK(r->ev.s[1].toks == toy::toy_greedy(p1, 2));
        }
        std::fprintf(stderr, "[read-join] two long reads: the model's read calls %lld -> %lld\n",
                     (long long) calls[0], (long long) calls[1]);
        CHECK(calls[1] <= calls[0]);
    }
}

// (read-join-144) what the join keeps: a cancel of either row of a joined read ends that row and not the read it
// joined; a part refused for card memory parks its row while the read it joined goes on, and the refused part goes
// on once there is room (no prompt waits without end); a part that fails ends that row and not the others.
void read_join_fault_cases(bool device) {
    g_seat = device ? "device seat, the join keeps cancel / refuse / fault" : "host seat, the join keeps cancel / refuse / fault";
    constexpr int64_t kChunk = 16;
    auto rig = [&](int rows) {
        return std::make_unique<Rig>(device, rows, 0, 64, 64, "", (int) kChunk, -1, toy::kContext, nullptr, 0,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.read_join = true; }, 1, 1, "toy-join");
    };
    // A long and a short read submitted together join at the first boundary (lone_seq_ is still 0, so the lone
    // read's "one alone first" does not hold the short out).  Waits for the joined call and returns the long read's
    // conversation - the smaller id, admitted first - for the knob below to name the short instead.
    auto joined_long_conv = [&](Rig& r, const std::vector<int32_t>& pl, const std::vector<int32_t>& ps) {
        r.submit(0, pl, 2);
        r.submit(1, ps, 2);
        auto& c = toy::read_counts_of(*r.model);
        for (int g = 0; g < 100000 && c.by_conv.size() < 2; ++g)
            if (!r.loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
        CHECK(c.by_conv.size() >= 2);   // the short joined the long read
        return c.by_conv.begin()->first;
    };
    // a cancel of the short that joined the long read: it ends as a cancel, the long read goes on
    {
        auto r = rig(3);
        const auto pl = prompt_of(11, 200), ps = prompt_of(12, 8);
        r->submit(0, pl, 2);
        r->submit(1, ps, 2);
        for (int g = 0; g < 100000 && (int64_t) r->ev.s[1].read.size() < 1; ++g)
            if (!r->loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
        CHECK((int64_t) r->ev.s[1].read.size() >= 1);   // the short has read a chunk of the joined read
        r->loop->cancel(1);
        r->run();
        CHECK(r->ev.s[1].finish == "cancel");
        CHECK(r->ev.s[0].finish == "length" && r->ev.s[0].toks == toy::toy_greedy(pl, 2));
    }
    // a cancel of the long read the short joined: it ends as a cancel, and the short that joined it goes on
    {
        auto r = rig(3);
        const auto pl = prompt_of(11, 200), ps = prompt_of(12, 8);
        r->submit(0, pl, 2);
        r->submit(1, ps, 2);
        for (int g = 0; g < 100000 && (int64_t) r->ev.s[0].read.size() < 1; ++g)
            if (!r->loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
        CHECK((int64_t) r->ev.s[0].read.size() >= 1);   // the long read has read a chunk of the joined read
        r->loop->cancel(0);
        r->run();
        CHECK(r->ev.s[0].finish == "cancel");
        CHECK(r->ev.s[1].finish == "length" && r->ev.s[1].toks == toy::toy_greedy(ps, 2));
    }
    // a part refused for card memory: that row waits, the read it joined goes on, and it goes on when there is room
    {
        auto r = rig(3);
        const auto pl = prompt_of(11, 200), ps = prompt_of(12, 8);
        const uint64_t keep = joined_long_conv(*r, pl, ps);
        toy::faults().join_refuse = [keep](uint64_t conv) { return conv != keep; };
        for (int g = 0; g < 100000 && r->ev.s[0].finish.empty(); ++g)
            if (!r->loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
        CHECK(r->ev.s[0].finish == "length");   // the long read went on past the refused part
        CHECK(r->ev.s[1].finish.empty());       // the refused row has not answered
        toy::faults().join_refuse = nullptr;    // there is room now
        r->run();
        CHECK(r->ev.s[1].finish == "length" && r->ev.s[1].toks == toy::toy_greedy(ps, 2));
    }
    // a part that fails: that row ends, the read it joined goes on
    {
        auto r = rig(3);
        const auto pl = prompt_of(11, 200), ps = prompt_of(12, 8);
        const uint64_t keep = joined_long_conv(*r, pl, ps);
        toy::faults().join_fail = [keep](uint64_t conv) { return conv != keep; };
        r->run();
        CHECK(!r->ev.s[1].error.empty());       // the failed part's row (the short) ends
        CHECK(r->ev.s[0].finish == "length" && r->ev.s[0].toks == toy::toy_greedy(pl, 2));   // the long read went on
        toy::faults().join_fail = nullptr;
    }
}

// (points-gl-nc-144 step 1) A family without restore points - StoreConfig::point_every 0, Glimmer's and
// NemoChonk's shape until SAGUARO_HOST_POINTS - in the three shapes where the next turn's prompt does not
// carry the last request's reply the way the record holds it:
//   a. a thinking closed at the server's limit: the answer's rest goes as a new request (the prompt + the
//      thinking), whose reply-start checkpoint replaces the first request's; the next turn leaves the
//      thinking out, and no checkpoint fits - the whole chat is read again;
//   b. an answer stopped by the client: its continuation request's checkpoint replaced the first request's,
//      and the next turn re-renders the history with a small difference inside the thinking (a finished
//      turn re-renders with small differences, serve/server.py's Conversation note), so the replaced
//      checkpoint - the one the next turn would go back to - is gone with it;
//   c. an edited last turn: the edit stands after the reply-start checkpoint, which still fits - the one
//      shape the reply-start checkpoint already saves at point_every 0 (the F5 case above).
// Step 2 keeps the replaced checkpoint as the chat's one point (Store::checkpoint, runtime/conv), and
// (a) and (b) go back to it (A1.size() - 3, the first request's reply start).  (The readings: Glimmer
// declares rewind 16, glm_spec.hpp - the rings' slots past the window; NemoChonk declares none, the
// default 0, its state recurrent, nc_state.hpp.  rewind only splits a read at a checkpoint close to its
// prompt's end, host_loop.cpp's read_ready - it saves none of the three shapes; the reply-start
// checkpoint and the kept point do.)
void thinking_stop_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), no points" : "host seat, no points";
    const int32_t T = 250;
    const auto u1 = prompt_of(21, 7), u2 = prompt_of(22, 6);
    const auto A1 = cat(cat({T, 1}, u1), {T, 65, 66});   // ... <T> user1 <T> assistant <think>
    {   // a. the closed thinking's next turn, without the thinking
        Rig r(device, 1, 0, 4, 64, "", 7, T);
        r.submit(0, A1, 10);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks.size() == 10);
        const auto think = r.ev.s[0].toks;
        const auto A2 = cat(cat(A1, think), {T, 65});   // the server's next request: the prompt + the thinking
        r.submit(1, A2, 10);
        r.run();
        CHECK(r.ev.s[1].error.empty() && r.ev.s[1].toks.size() == 10);
        const auto A3 = cat(cat(cat(cat(A1, r.ev.s[1].toks), {T, 2}), u2), {T, 65, 66});   // the thinking out
        r.submit(2, A3, 8);
        r.run();
        CHECK(r.ev.s[2].error.empty() && r.ev.s[2].toks == toy::toy_greedy(A3, 8));
        std::fprintf(stderr, "[%s] a closed thinking's next turn: reused %lld of %zu\n", g_seat,
                     (long long) r.ev.s[2].reused, A3.size());
        CHECK(r.ev.s[2].reused == (int64_t) A1.size() - 3);   // the first request's checkpoint, kept as the
                                                               // chat's one point (points-gl-nc-144 step 2)
    }
    {   // b. the stopped answer's continuation replaced the checkpoint; the next turn re-renders differently
        Rig r(device, 1, 0, 4, 64, "", 7, T);
        r.submit(0, A1, 10);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks.size() == 10);
        const auto think = r.ev.s[0].toks;
        const auto A2 = cat(cat(A1, think), {T, 65});
        r.submit(1, A2, 200);
        while (r.ev.s[1].toks.size() < 3) r.loop->step();
        r.loop->cancel(1);
        r.run();
        CHECK(r.ev.s[1].finish == "cancel" && r.ev.s[1].error.empty());
        auto think2 = think;
        think2.back() = (think2.back() + 5) % toy::kVocab;   // the client's small difference in the re-render
        const auto A3 = cat(cat(cat(cat(A1, think2), {T, 2}), u2), {T, 65, 66});   // the stopped answer out
        r.submit(2, A3, 8);
        r.run();
        CHECK(r.ev.s[2].error.empty() && r.ev.s[2].toks == toy::toy_greedy(A3, 8));
        std::fprintf(stderr, "[%s] a stopped answer's next turn: reused %lld of %zu\n", g_seat,
                     (long long) r.ev.s[2].reused, A3.size());
        CHECK(r.ev.s[2].reused == (int64_t) A1.size() - 3);   // (as above: the kept point.)
    }
    {   // c. the edited last turn: the reply-start checkpoint still fits (saved today, and after step 2)
        Rig r(device, 1, 0, 4, 64, "", 7, T);
        r.submit(0, A1, 10);
        r.run();
        CHECK(r.ev.s[0].error.empty() && r.ev.s[0].toks.size() == 10);
        const auto t2 = cat(cat(cat(cat(A1, r.ev.s[0].toks), {T, 2}), u2), {T, 65, 66});
        r.submit(1, t2, 10);
        r.run();
        CHECK(r.ev.s[1].error.empty() && r.ev.s[1].toks.size() == 10);
        auto edited = r.ev.s[1].toks;
        edited[3] = (edited[3] + 5) % toy::kVocab;
        const auto u3 = prompt_of(23, 4);
        const auto t3 = cat(cat(cat(cat(t2, edited), {T, 2}), u3), {T, 65, 66});
        r.submit(2, t3, 8);
        r.run();
        CHECK(r.ev.s[2].error.empty() && r.ev.s[2].toks == toy::toy_greedy(t3, 8));
        std::fprintf(stderr, "[%s] an edited last turn: reused %lld of %zu\n", g_seat, (long long) r.ev.s[2].reused,
                     t3.size());
        CHECK(r.ev.s[2].reused == (int64_t) t2.size() - 3);   // the checkpoint before t2's last turn start
    }
}

// (PLAN-read-beside-chunk-145) A read's next chunk is sized by TIME while somebody waits or answers (HostConfig::
// read_wait_chunk): about a second at the read's own measured rate (the toy's unmeasured default: 512 tokens), never
// below the family's smallest good chunk, and the whole chunk again when nobody is there - the P40's 3.94 s first
// word (ref/p40-ling-parallel2.txt) becomes about a second.  The four shapes the plan names: a waiting prompt, a
// running answer, both gone, two long reads at once - and the manager's addendum's own shape: the waiter arrives
// after the read has already begun.  (The read ends are the chunk ends: ev.s[slot].read; the
// reply-start checkpoint splits the last token off every prompt, so a 1024-prompt read ends .., 1023, 1024.)
void read_wait_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), a read sized by time" : "host seat, a read sized by time";
    using V = std::vector<int64_t>;
    constexpr int64_t kChunk = 1024;
    auto rig = [&](bool on, int rows) {
        return std::make_unique<Rig>(device, rows, 0, 8, 64, "", (int) kChunk, -1, 2048, nullptr, 2048,
              [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.read_wait_chunk = on; }, 1, 1);
    };
    const auto fmt = [](const V& v) {
        std::string s;
        for (int64_t x : v) s += std::to_string(x) + " ";
        return s;
    };
    {   // a waiting prompt: the long read's first chunk is about a second, not the whole chunk
        V reads_off, reads_on;
        for (const bool on : {false, true}) {
            auto r = rig(on, 1);
            const auto long_p = prompt_of(41, 1024), short_p = prompt_of(42, 8);
            r->submit(0, long_p, 3);
            r->submit(1, short_p, 3);   // (rows=1: it waits in the queue while the long read goes on)
            r->run();
            CHECK(r->ev.s[0].toks == toy::toy_greedy(long_p, 3));
            CHECK(r->ev.s[1].toks == toy::toy_greedy(short_p, 3));
            (on ? reads_on : reads_off) = r->ev.s[0].read;
        }
        std::fprintf(stderr, "[read-wait] a waiting prompt beside a long read: the read's chunks %s-> %s\n",
                     fmt(reads_off).c_str(), fmt(reads_on).c_str());
        CHECK((reads_off == V{1023, 1024}));   // (the switch off: the whole chunk - the P40's wait)
        CHECK((reads_on == V{512, 1023, 1024}));   // (on: about a second - 512 at the unmeasured rate's default)
    }
    {   // a running answer: the read beside it stays at the floor (as before the switch) and the answer goes on
        V reads[2];
        for (const bool on : {false, true}) {
            auto r = rig(on, 2);
            const auto answer_p = prompt_of(43, 20), long_p = prompt_of(47, 1024);   // (20 < 512: no rate measured)
            r->submit(0, answer_p, 300);
            while (r->ev.s[0].toks.empty() && r->ev.s[0].error.empty()) r->loop->step();
            CHECK(!r->ev.s[0].toks.empty());
            r->submit(1, long_p, 3);
            r->run();
            CHECK(r->ev.s[1].toks == toy::toy_greedy(long_p, 3));
            CHECK(r->ev.s[0].toks.size() == 300 && r->ev.s[0].error.empty());
            reads[on] = r->ev.s[1].read;
        }
        std::fprintf(stderr, "[read-wait] a running answer beside a long read: the read's chunks %s-> %s\n",
                     fmt(reads[0]).c_str(), fmt(reads[1]).c_str());
        CHECK((reads[0] == V{512, 1023, 1024}));   // (the switch off: the floor, as beside_cases pins)
        CHECK((reads[1] == reads[0]));   // (on: the same - the switch keeps the guarantee, the answer goes on)
    }
    {   // both gone: the whole chunk again - a lone read does not lose a token of speed
        auto r = rig(true, 1);
        const auto long_p = prompt_of(44, 1024);
        r->submit(0, long_p, 3);
        r->run();
        CHECK(r->ev.s[0].toks == toy::toy_greedy(long_p, 3));
        std::fprintf(stderr, "[read-wait] both gone: the lone read's chunks %s\n", fmt(r->ev.s[0].read).c_str());
        CHECK((r->ev.s[0].read == V{1023, 1024}));   // (the whole chunk: nobody waits, nobody answers)
    }
    {   // two long reads at once: each is sized by time - the second's chunk from the first's measured rate
        // (read_hold_ms 600: a 512-token read takes 600 ms, so the measured rate is 0.853 tok/ms and the by-time
        //  chunk is 768, not the unmeasured default's 512 - the rate the read itself measured)
        V off0, off1, on0, on1;
        for (const bool on : {false, true}) {
            toy::faults().read_hold_ms = 600;
            auto r = rig(on, 2);
            const auto p0 = prompt_of(45, 1024), p1 = prompt_of(46, 1024);
            r->submit(0, p0, 3);
            r->submit(1, p1, 3);
            r->run();
            toy::faults().read_hold_ms = 0;
            CHECK(r->ev.s[0].toks == toy::toy_greedy(p0, 3) && r->ev.s[1].toks == toy::toy_greedy(p1, 3));
            if (on) on0 = r->ev.s[0].read, on1 = r->ev.s[1].read;
            else off0 = r->ev.s[0].read, off1 = r->ev.s[1].read;
        }
        std::fprintf(stderr, "[read-wait] two long reads at once: s0 %s-> %s, s1 %s-> %s\n", fmt(off0).c_str(),
                     fmt(on0).c_str(), fmt(off1).c_str(), fmt(on1).c_str());
        CHECK((off0 == V{1023, 1024} && off1 == V{1023, 1024}));   // (off: both whole chunks)
        CHECK((on0 == V{512, 1023, 1024}));   // (on: the first read's chunk is the unmeasured default's)
        CHECK((on1 == V{768, 1023, 1024}));   // ... the second's, the first read's measured rate's
    }
    {   // (the manager's 12-28 addendum) the exact shape of the P40's 16.8 s: the short prompt arrives AFTER the
        // read has already begun.  The chunk under way cannot be cut (Inkling's engine reads only its stop flag -
        // a ReadCtx::yield wired into it could end a call with done 0, which the host reads as a cancel,
        // ik2_model.hpp:52-59), and this plain toy family declares no reads_yield - as the measured build's ik2
        // did (host-late-prompt-144's sort came after it): the rows go in row order, so the long read's next
        // whole chunk runs before the short one's read, and its first word - emitted at the end of its own read -
        // spans the remainder plus a whole chunk: the prompt goes in at the chunk AFTER next.  (The sort that
        // puts the short one at the next chunk's end is host-late-prompt-144's, pinned by late_prompt_case.)
        // What this case pins is the switch's own mark on a read already under way: the chunk that starts after
        // the arrival is sized by time when the switch is on, whole when off - item 2's "also when the read has
        // already begun".  (read_hold_ms 1200: a 1024-token chunk takes 1200 ms, the measured rate 0.853 tok/ms
        // makes the by-time chunk 768, not the whole 1024.  max_cells 4096: the 2048 read and the short prompt
        // both stand in the store at once.)
        V off_reads, on_reads;
        int off_ends = 0, on_ends = 0;
        for (const bool on : {false, true}) {
            toy::faults().read_hold_ms = 1200;
            auto r = std::make_unique<Rig>(device, 2, 0, 8, 64, "", (int) kChunk, -1, 4096, nullptr, 2048,
                  [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.read_wait_chunk = on; }, 1, 1);
            const auto long_p = prompt_of(48, 2048), short_p = prompt_of(49, 29);
            r->submit(0, long_p, 3);
            while (r->ev.s[0].read.empty() && r->ev.s[0].error.empty()) r->loop->step();   // (the read has begun:
            CHECK(!r->ev.s[0].read.empty());                                                //  its first chunk done)
            r->submit(1, short_p, 3);   // (the short prompt arrives mid-read - the addendum's shape)
            r->run();
            toy::faults().read_hold_ms = 0;
            CHECK(r->ev.s[0].toks == toy::toy_greedy(long_p, 3));
            CHECK(r->ev.s[1].toks == toy::toy_greedy(short_p, 3));
            (on ? on_reads : off_reads) = r->ev.s[0].read;
            // the long read's chunk ends before the short one's first read call: the chunk under way at the
            // arrival, then - in the row order - the one that runs before the short one's read
            int ends = 0;
            for (int e : r->ev.reads) {
                if (e == 1) break;
                if (e == 0) ++ends;
            }
            (on ? on_ends : off_ends) = ends;
        }
        std::fprintf(stderr, "[read-wait] the short one arrives mid-read: the long read's chunks %s-> %s; its first "
                     "read call follows %d/%d of the long read's chunk ends\n", fmt(off_reads).c_str(),
                     fmt(on_reads).c_str(), off_ends, on_ends);
        CHECK((off_reads == V{1024, 2047, 2048}));   // (off: the whole chunks - a read already under way keeps its
                                                      //  size while nothing decodes: the P40's wait)
        CHECK((on_reads == V{1024, 1792, 2047, 2048}));   // (on: the chunk that starts after the arrival is 768 -
                                                      //  0.853 tok/ms x 1000 ms, rounded to 256 - the read already
                                                      //  begun shrinks from the moment somebody waits)
        CHECK(off_ends == 2 && on_ends == 2);   // (the row order, both ways: the short one's read goes in behind
                                                //  the chunk under way and the one after it - the 16.8 s shape)
    }
}

// (PLAN-read-company-144) The P40's log's shape (ref/p40-ikwon-engine.log): a chat's budget ends, the server
// cancels its slot and sends the rest as a new request.  The cancelled row does not count in decoding(), the
// queue is still empty - without the rule the long read's next chunk was a whole one (21 s on the card) and the
// chat stood still.  With the rule the read that had company keeps short chunks for 20 s after the company
// left.  (read_hold_ms 600: the beside chunks' 512 tokens measure 0.853 tok/ms, so the company chunk is 3328 =
// 0.853 x 4000 ms rounded down to 256 - the read's own measured rate, as on the card.)
void read_company_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), a read that had company" : "host seat, a read that had company";
    using V = std::vector<int64_t>;
    constexpr int64_t kChunk = 4096;
    const auto fmt = [](const V& v) {
        std::string s;
        for (int64_t x : v) s += std::to_string(x) + " ";
        return s;
    };
    // the cancelled slot's done before the long read's next chunk past 1024 (the log's 21 s late done), in order
    const auto done_before_chunk = [](const Rec& e, int slot) {
        size_t i = 0;
        for (; i < e.order.size() && !(e.order[i].first == slot && e.order[i].second == -1); ++i) {}
        for (; i < e.order.size(); ++i)
            if (e.order[i].first == 0 && e.order[i].second > 1024) return true;   // (the done came before it)
        return false;
    };
    {   // 1. the log's cancel + resubmit: the cancelled row's done goes out before the long read's next chunk
         // (item 3, both ways), and the chunk itself the company's 3328, not the whole 4096 (item 1).  (beside_ms
         // 250: the beside chunks stay at the 512 floor, so the measured rate stays 0.853 tok/ms - a 768-token
         // beside chunk would measure 1.28 and lift the company chunk to the whole chunk.  The reads are the chunk
         // ENDS, and the read's last chunk ends at the reply-start checkpoint, prompt's end - 1.)
        V reads_off, reads_on;
        bool order_off = false, order_on = false;
        for (const bool on : {false, true}) {
            toy::faults().read_hold_ms = 600;
            auto r = std::make_unique<Rig>(device, 2, 0, 8, 64, "", (int) kChunk, -1, 8192, nullptr, 2048,
                  [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.read_company = on, hc.beside_ms = 250; }, 1, 1);
            const auto p1 = prompt_of(71, 20), long_p = prompt_of(72, 5120);
            r->submit(1, p1, 300);
            while (r->ev.s[1].toks.empty() && r->ev.s[1].error.empty()) r->loop->step();
            CHECK(!r->ev.s[1].toks.empty());
            r->submit(0, long_p, 3);
            for (int i = 0; i < 20 && r->ev.s[0].read.size() < 2; ++i) r->loop->step();
            CHECK(r->ev.s[0].read.size() == 2 && r->ev.s[0].error.empty());
            r->loop->cancel(1);
            r->loop->step();   // (drain: the cancel; note_company: the cancelled row is still in use - it IS the
                               //  company; end_cancelled: its done goes out; then the read's next chunk)
            CHECK(r->ev.s[0].read.size() == 3 && r->ev.s[0].error.empty());
            CHECK(r->ev.s[0].read[2] == (on ? 4352 : 5119));   // (on: the company's 3328; off: to the checkpoint)
            r->run();
            toy::faults().read_hold_ms = 0;
            CHECK(r->ev.s[0].toks == toy::toy_greedy(long_p, 3));
            CHECK(r->ev.s[1].finish == "cancel" && !r->ev.s[1].toks.empty());
            (on ? reads_on : reads_off) = r->ev.s[0].read;
            (on ? order_on : order_off) = done_before_chunk(r->ev, 1);
            const auto next = cat(cat(p1, r->ev.s[1].toks), prompt_of(73, 4));   // (the log's rest: a new request)
            r->ev.s[1].toks.clear();   // (the slot's tokens start fresh: the record's history carries the rest)
            r->submit(1, next, 3);
            r->run();
            CHECK(r->ev.s[1].toks == toy::toy_greedy(next, 3) && r->ev.s[1].finish == "length");
        }
        std::fprintf(stderr, "[read-company] the log's cancel: the long read's chunks %s-> %s; the cancelled slot's "
                     "done before its next chunk: %d-> %d\n", fmt(reads_off).c_str(), fmt(reads_on).c_str(),
                     (int) order_off, (int) order_on);
        CHECK((reads_off == V{512, 1024, 5119, 5120}));   // (off: the whole chunk to the checkpoint - the P40's 21 s)
        CHECK((reads_on == V{512, 1024, 4352, 5119, 5120}));   // (on: the company's chunk, then the rest)
        CHECK(order_off && order_on);
    }
    {   // 2. the gap: a tool call of 5 s - the chunks stay the company's; 30 s more - the whole chunk again.
         // (The test clock the file already has: the window is measured by it, not by the wall.  (beside_least 256:
         // the beside chunks stay under the 512-token measuring floor, so the first company chunk comes at the
         // unmeasured rate - 0.512 x 4000 ms = 2048, kReadCompanyLeast itself.  Its 3600 ms hold measures 0.569
         // tok/ms, which keeps the 5 s-in chunk a company-sized 2048 instead of the whole 4096; that chunk's
         // 1800 ms hold lifts the rate to 0.853, so a window that never ended would size the 35 s-in chunk 3328
         // instead of the whole 4095 to the checkpoint.))
        using namespace std::chrono;
        auto now = steady_clock::now();
        toy::faults().read_hold_ms = 3600;
        auto r = std::make_unique<Rig>(device, 2, 0, 8, 64, "", (int) kChunk, -1, 12288, nullptr, 2048,
              [&](conv::StoreConfig& sc, sched::HostConfig& hc) {
                  sc.clock = [&now] { return now; };
                  hc.read_company = true, hc.beside_least = 256;
              }, 1, 1);
        const auto p1 = prompt_of(74, 20), long_p = prompt_of(75, 8704);
        r->submit(1, p1, 300);
        while (r->ev.s[1].toks.empty() && r->ev.s[1].error.empty()) r->loop->step();
        CHECK(!r->ev.s[1].toks.empty());
        r->submit(0, long_p, 3);
        for (int i = 0; i < 20 && r->ev.s[0].read.size() < 2; ++i) r->loop->step();
        CHECK((r->ev.s[0].read == V{256, 512}));   // (the beside chunks: under the measuring floor, unmeasured)
        r->loop->cancel(1);
        r->loop->step();
        toy::faults().read_hold_ms = 1800;
        CHECK((r->ev.s[0].read == V{256, 512, 2560}));   // (the company's chunk at once: the window starts now)
        now += seconds(5);
        r->loop->step();
        CHECK(r->ev.s[0].read.size() == 4 && r->ev.s[0].read[3] == 4608);   // (5 s in: still the company's 2048)
        toy::faults().read_hold_ms = 0;
        now += seconds(30);
        r->loop->step();
        CHECK(r->ev.s[0].read.size() == 5 && r->ev.s[0].read[4] == 8703);   // (35 s: the whole chunk to the
                                                                             //  checkpoint - the window is over)
        r->run();
        CHECK(r->ev.s[0].read.size() == 6 && r->ev.s[0].read[5] == 8704);
        CHECK(r->ev.s[0].toks == toy::toy_greedy(long_p, 3) && r->ev.s[0].error.empty());
        std::fprintf(stderr, "[read-company] the gap: the chunks %s (5 s in, 35 s out)\n",
                     fmt(r->ev.s[0].read).c_str());
    }
    {   // 3. a read that never had company: the whole chunk from the first to the last - the same calls as the
         // switch off (item 2)
        V reads_off, reads_on;
        for (const bool on : {false, true}) {
            toy::faults().read_hold_ms = 0;
            auto r = std::make_unique<Rig>(device, 2, 0, 8, 64, "", (int) kChunk, -1, 8192, nullptr, 2048,
                  [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.read_company = on; }, 1, 1);
            const auto long_p = prompt_of(76, 6144);
            r->submit(0, long_p, 3);
            r->run();
            CHECK(r->ev.s[0].toks == toy::toy_greedy(long_p, 3) && r->ev.s[0].error.empty());
            (on ? reads_on : reads_off) = r->ev.s[0].read;
        }
        std::fprintf(stderr, "[read-company] a read that never had company: %s-> %s\n", fmt(reads_off).c_str(),
                     fmt(reads_on).c_str());
        CHECK((reads_off == V{4096, 6143, 6144}));   // (the whole chunk, then to the checkpoint and its last token)
        CHECK(reads_on == reads_off);
    }
    {   // 4. two long reads at once: each had the other as company, and the rule is for a read ALONE again -
         // both keep their whole chunks, the same calls as the switch off
        for (const bool on : {false, true}) {
            toy::faults().read_hold_ms = 0;
            auto r = std::make_unique<Rig>(device, 2, 0, 8, 64, "", (int) kChunk, -1, 8192, nullptr, 2048,
                  [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.read_company = on; }, 1, 1);
            const auto p0 = prompt_of(77, 6144), p1 = prompt_of(78, 6144);
            r->submit(0, p0, 3);
            r->submit(1, p1, 3);
            r->run();
            CHECK(r->ev.s[0].toks == toy::toy_greedy(p0, 3) && r->ev.s[1].toks == toy::toy_greedy(p1, 3));
            CHECK(r->ev.s[0].error.empty() && r->ev.s[1].error.empty());
            std::fprintf(stderr, "[read-company] two long reads (%s): s0 %s s1 %s\n", on ? "on" : "off",
                         fmt(r->ev.s[0].read).c_str(), fmt(r->ev.s[1].read).c_str());
            CHECK((r->ev.s[0].read == V{4096, 6143, 6144} && r->ev.s[1].read == V{4096, 6143, 6144}));
        }
    }
    {   // 5. (item 4) lone_chunk (Ling's, Model::lone_read): no lone call within the company's window - a family
         // that says it can (reads_yield, the "toy-join" pack).  The read that had company takes the company
         // chunk; the switch off takes the lone one (max(4096, 8192) asked, the 5120 left)
        V reads_off, reads_on;
        for (const bool on : {false, true}) {
            toy::faults().read_hold_ms = 600;
            auto r = std::make_unique<Rig>(device, 2, 0, 8, 64, "", (int) kChunk, -1, 8192, nullptr, 2048,
                  [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.read_company = on, hc.lone_chunk = 8192, hc.beside_ms = 250; },
                  1, 1, "toy-join");
            const auto p1 = prompt_of(79, 20), long_p = prompt_of(80, 6144);
            r->submit(1, p1, 300);
            while (r->ev.s[1].toks.empty() && r->ev.s[1].error.empty()) r->loop->step();
            CHECK(!r->ev.s[1].toks.empty());
            r->submit(0, long_p, 3);
            for (int i = 0; i < 20 && r->ev.s[0].read.size() < 2; ++i) r->loop->step();
            CHECK(r->ev.s[0].read.size() == 2 && r->ev.s[0].error.empty());
            r->loop->cancel(1);
            r->loop->step();
            CHECK(r->ev.s[0].read.size() == 3 && r->ev.s[0].error.empty());
            r->run();
            toy::faults().read_hold_ms = 0;
            CHECK(r->ev.s[0].toks == toy::toy_greedy(long_p, 3));
            (on ? reads_on : reads_off) = r->ev.s[0].read;
        }
        std::fprintf(stderr, "[read-company] lone_chunk after a cancel: %s-> %s\n", fmt(reads_off).c_str(),
                     fmt(reads_on).c_str());
        CHECK((reads_off == V{512, 1024, 6143, 6144}));   // (off: the lone call - max(4096, 8192), to the
                                                          //  checkpoint in one go)
         CHECK((reads_on == V{512, 1024, 4352, 6143, 6144}));   // (on: no lone call within the window - the
                                                                //  company's 3328, then the rest)
    }
}

// (PLAN-slow-read-chat-145 step 1) the shape measured on the two T4s (ref/small-ram-saguaro-nemochonk-nano-c-server.out):
// a 24,650-token read at 14-21 tok/s (most experts in RAM) and a 28-token chat sent 2 s into it - no words at the
// client after 300 s (the server counted 26 tokens at 290 s).  This case is the diagnosis: the same shape on the toy,
// the read's chunks made slow by the sleeping hook (read_hold_ms), and it prints WHERE THE CHAT'S TIME GOES - when
// its own prompt is read, when its first step runs, when its tokens go out - beside the read's own chunk plan.  The
// two causes the plan names are both here: the chunk is too long (every gap between the chat's tokens is a whole read
// chunk) and the chat gets one step per chunk (read_rows takes one chunk and returns, decode_turn steps the chat once).
// (The toy's prefill is one blocking call, so - unlike NemoChonk's passes - a chunk under way cannot be cut: the chat
// is sent between chunks here, its own 28-token read goes in at once; on the card the chat's read waited the chunk
// under way, the 26 s of the log.  What the toy pins is the spacing after that: one step per chunk.)
void slow_read_chat_case(bool device) {
    g_seat = device ? "device seat (gpu::fake), a chat beside a slow read" : "host seat, a chat beside a slow read";
    using MS = std::chrono::steady_clock;
    const auto now_ms = [] {
        return std::chrono::duration_cast<std::chrono::milliseconds>(MS::now().time_since_epoch()).count();
    };
    // NemoChonk's chunk is 2048 (read_chunk = max_chunk * 4) and two rows let the chat decode beside the read
    // (--parallel 2).  read_hold_ms 600: a 2048-token chunk takes ~600 ms, the measured rate ~3.4 tok/ms - slow
    // enough for the chunk's length to show in the chat's gaps, fast enough for the case to stay inside its time.
    toy::faults().read_hold_ms = 600;
    auto r = std::make_unique<Rig>(device, 2, 0, 8, 64, "", 2048, -1, 16384, nullptr, 2048, nullptr, 1, 1);
    const auto long_p = prompt_of(90, 12288), chat_p = prompt_of(91, 28);
    r->submit(0, long_p, 3);
    // the read has begun (its first chunk done): the chat goes in, as the gate's (c) sends it 2 s into the read
    while (r->ev.s[0].read.empty() && r->ev.s[0].error.empty()) r->loop->step();
    CHECK(!r->ev.s[0].read.empty() && r->ev.s[0].error.empty());
    const int64_t t_send = now_ms();
    r->submit(1, chat_p, 32);
    int64_t t_prompt = 0, t_first = 0;
    std::vector<int64_t> tok_at;   // each chat token's ms after the chat was sent
    for (int i = 0; i < 200000 && !r->loop->idle(); ++i) {
        const size_t pr = r->ev.s[1].read.size(), nt = r->ev.s[1].toks.size();
        if (!r->loop->step()) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            continue;
        }
        const int64_t now = now_ms() - t_send;
        if (!t_prompt && r->ev.s[1].read.size() > pr) t_prompt = now;
        if (r->ev.s[1].toks.size() > nt) {
            for (size_t k = nt; k < r->ev.s[1].toks.size(); ++k) tok_at.push_back(now);
            if (!t_first) t_first = now;
        }
    }
    r->run();
    toy::faults().read_hold_ms = 0;
    CHECK(r->ev.s[0].toks == toy::toy_greedy(long_p, 3) && r->ev.s[0].error.empty());
    CHECK(r->ev.s[1].toks == toy::toy_greedy(chat_p, 32) && r->ev.s[1].error.empty());
    std::string chunks, gaps;
    for (int64_t c : r->ev.s[0].read) chunks += std::to_string(c) + " ";
    for (int64_t g : tok_at) gaps += std::to_string(g) + " ";
    std::fprintf(stderr, "[slow-read-chat] the read's chunk ends: %s\n", chunks.c_str());
    std::fprintf(stderr, "[slow-read-chat] the chat: its prompt read done %lld ms after it was sent, its first token "
                         "%lld ms after, its tokens at %s ms\n",
                 (long long) t_prompt, (long long) t_first, gaps.c_str());
    std::fprintf(stderr, "[slow-read-chat] the interleaving (a read chunk end: its slot, a token: -1):");
    for (int s : r->ev.reads) std::fprintf(stderr, " %d", s);
    std::fprintf(stderr, "\n");
}

// (PLAN-slow-read-chat-145 step 3) the fix's pin - the toy's slow read with a chat before, during and after it.
// The family declares its smallest good chunk (read_chunk_least 64, the figure NemoChonk declares, nc_model.hpp) and
// the read is made slow by the sleeping hook (read_hold_ms 1100: the read's first 512-token chunk takes ~1.1 s, the
// measured rate ~0.47 tok/ms), so the host's by-time sizing bites: the chunk beside the chat is the measured time's
// (~465 tokens at that rate, rounded down to a pass's 256), and the family's 64 floor lets it stand instead of the
// host lifting it to 512.  256 is under the hold's own 512-token threshold, so the chunks after the read's first are
// not held at all.  Each sub-case pins the two things the plan names: the read's answer is the same (toy_greedy)
// whatever the chat does beside it, and the chat's longest pause is bounded.  (The marks are printed so the bound is
// read off the run, not asserted blind.)
void slow_read_chat_bound_case(bool device) {
    g_seat = device ? "device seat (gpu::fake), the chat's bounded pause" : "host seat, the chat's bounded pause";
    using MS = std::chrono::steady_clock;
    const auto now_ms = [] {
        return std::chrono::duration_cast<std::chrono::milliseconds>(MS::now().time_since_epoch()).count();
    };
    toy::faults().read_chunk_least = 64;
    toy::faults().read_hold_ms = 1100;
    const auto long_p = prompt_of(90, 1024), chat_p = prompt_of(91, 28), after_p = prompt_of(92, 512);
    struct Out { std::vector<int64_t> chunks, tok_at; };
    // read_wait_chunk ON is the deterministic seat for this pin: it sizes a read's chunk by time whether the chat
    // WAITS (queue not empty) or RUNS (decoding) - host_loop.cpp:547 - so the marks below are the fix's and not the
    // scheduler's.  NemoChonk's production runs the switch off (SAGUARO_HOST_READ_WAIT_CHUNK unset, host_main.cpp:
    // 1382) and takes its beside-a-RUNNING-chat chunk from read_chunk's beside path (host_loop.cpp:557), which applies
    // the very same rule this case pins - by_time_tokens at the measured rate over the family's read_chunk_least floor;
    // a waiting chat there falls to the whole chunk, which is why the off path is not the seat for a clean pin.
    auto mk = [&] {
        return std::make_unique<Rig>(device, 2, 0, 8, 64, "", 512, -1, 16384, nullptr, 2048,
              [](conv::StoreConfig&, sched::HostConfig& hc) { hc.read_wait_chunk = true; }, 1, 1);
    };
    // steps the loop to idle, recording the chat's (slot 1) each token's ms after t_send; the read's chunk ends come
    // with it.  (A read chunk's hold is inside the model's prefill, so a step() blocks for it - the loop just waits.)
    auto drain = [&](Rig& r, int64_t t_send, Out& out) {
        size_t seen = r.ev.s[1].toks.size();
        for (int i = 0; i < 400000 && !r.loop->idle(); ++i) {
            if (!r.loop->step()) { std::this_thread::sleep_for(std::chrono::microseconds(100)); continue; }
            if (r.ev.s[1].toks.size() > seen) {
                const int64_t now = now_ms() - t_send;
                while (seen < r.ev.s[1].toks.size()) { out.tok_at.push_back(now); ++seen; }
            }
        }
        out.chunks = r.ev.s[0].read;
    };
    auto longest = [](const Out& o) {
        int64_t mx = 0, prev = 0;
        for (int64_t t : o.tok_at) { mx = std::max(mx, t - prev); prev = t; }
        return mx;
    };
    auto gaps_of = [](const Out& o) {
        std::string s;
        for (int64_t g : o.tok_at) s += std::to_string(g) + " ";
        return s;
    };
    {   // (a) the chat DURING the read - sent once its first chunk is done and the rate measured: the plan's shape,
        // and the gate's (c) sends it 2 s into the read.
        Out o;
        auto r = mk();
        r->submit(0, long_p, 3);
        while (r->ev.s[0].read.empty() && r->ev.s[0].error.empty()) r->loop->step();
        CHECK(!r->ev.s[0].read.empty() && r->ev.s[0].error.empty());
        const int64_t t_send = now_ms();
        r->submit(1, chat_p, 32);
        drain(*r, t_send, o);
        CHECK(r->ev.s[0].toks == toy::toy_greedy(long_p, 3) && r->ev.s[0].error.empty());
        CHECK(r->ev.s[1].toks == toy::toy_greedy(chat_p, 32) && r->ev.s[1].error.empty());
        // the fix's pins on the read's own chunk plan: every chunk after the first is the by-time chunk the measured
        // rate and the family's floor sized (256 here), never the whole 512 - and 256 is under the hold's 512-token
        // threshold, so those chunks are not held and the chat's pause is bounded.  (Without the fix the floor was
        // max(beside_least, read_chunk_least) = 512, the chunk stayed the whole 512, the hold applied to it, and the
        // chat's pause was the ~1100 ms hold per token - the starvation this plan is about.)
        int64_t prev = 0;
        for (size_t i = 0; i < o.chunks.size(); ++i) {
            if (i > 0) CHECK(o.chunks[i] - prev <= 256);
            prev = o.chunks[i];
        }
        const int64_t lp = longest(o);
        CHECK(lp < 1000);
        std::string chunks;
        for (int64_t c : o.chunks) chunks += std::to_string(c) + " ";
        std::fprintf(stderr, "[slow-read-bound] chat DURING: the read's chunk ends %s| the chat's tokens at %s ms| "
                             "its longest pause %lld ms\n",
                     chunks.c_str(), gaps_of(o).c_str(), (long long) lp);
    }
    {   // (b) the chat BEFORE the read - sent first, the read right behind it: both stand in the queue, the chat's
        // decode pacing against the read's chunks from the start.
        Out o;
        auto r = mk();
        r->submit(1, chat_p, 32);
        const int64_t t_send = now_ms();
        r->submit(0, long_p, 3);
        drain(*r, t_send, o);
        CHECK(r->ev.s[0].toks == toy::toy_greedy(long_p, 3) && r->ev.s[0].error.empty());
        CHECK(r->ev.s[1].toks == toy::toy_greedy(chat_p, 32) && r->ev.s[1].error.empty());
        // the chat sent before the read waits the read's FIRST chunk - sized before any rate is measured, and the
        // plain toy's read does not yield mid-chunk the way NemoChonk's reads_yield does (nc_model.cpp:2625) - then
        // runs at the read's fast by-time chunks.  What this pins is that the pause is bounded by that one chunk (the
        // hold, a few seconds) and not the log's starvation: the chat is answered, and the chunks after it are small.
        const int64_t lp = longest(o);
        CHECK(lp < 5000);
        std::fprintf(stderr, "[slow-read-bound] chat BEFORE: the chat's tokens at %s ms| its longest pause %lld ms\n",
                     gaps_of(o).c_str(), (long long) lp);
    }
    {   // (c) the chat AFTER the read - sent once the read is done: the chat runs alone, at the read's full speed
        // gone, so its pause is the toy's own step time.
        Out o;
        auto r = mk();
        r->submit(0, after_p, 3);
        r->run();
        CHECK(r->ev.s[0].toks == toy::toy_greedy(after_p, 3) && r->ev.s[0].error.empty());
        const int64_t t_send = now_ms();
        r->submit(1, chat_p, 32);
        drain(*r, t_send, o);
        CHECK(r->ev.s[1].toks == toy::toy_greedy(chat_p, 32) && r->ev.s[1].error.empty());
        // the chat sent after the read runs alone - no read beside it - so its pause is the toy's own step time
        const int64_t lp = longest(o);
        CHECK(lp < 1000);
        std::fprintf(stderr, "[slow-read-bound] chat AFTER: the chat's tokens at %s ms| its longest pause %lld ms\n",
                     gaps_of(o).c_str(), (long long) lp);
    }
    toy::faults().read_chunk_least = 0;
    toy::faults().read_hold_ms = 0;
}

// (PLAN-first-word-rank-145) The request's rank orders the READS too: of the waiting and running reads the
// highest effective rank goes first, then today's order (least left, starvation guard).  Here the shorter read
// (32 tokens - least left first today) against the higher rank's longer one (48): off, today's order reads the
// shorter (admitted first, row 0) first; on, the rank-8 read's pieces go first.  The aging's lift is at most 3
// (aged_rank), so an aged 2 reaches 5 and never overtakes an 8.
void rank_read_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), reads by rank" : "host seat, reads by rank";
    const auto first_of = [](const std::vector<int>& reads, int slot) {
        return (int) (std::find(reads.begin(), reads.end(), slot) - reads.begin());
    };
    {   // the order: the higher rank's read goes first, the lower's after (its state kept - nothing read twice)
        int after[2][2];   // [read slot][0: off, 1: on] -> its first read call AFTER the rank-8 one arrived
        for (const bool on : {false, true}) {
            auto r = std::make_unique<Rig>(device, 2, 0, 8, 64, "", 8, -1, toy::kContext, nullptr, 0,
                  [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.rank_reads = on; }, 1, 1);
            const auto pa = prompt_of(61, 32), pb = prompt_of(62, 48);
            r->submit(0, pa, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 2);   // (rank 2, the shorter)
            while (r->ev.s[0].read.empty() && r->ev.s[0].error.empty()) r->loop->step();
            CHECK(!r->ev.s[0].read.empty());
            r->submit(1, pb, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 8);   // (rank 8, the longer)
            const int at = (int) r->ev.reads.size();
            r->run();
            CHECK(r->ev.s[0].finish == "length" && r->ev.s[1].finish == "length");
            CHECK(r->ev.s[0].toks == toy::toy_greedy(pa, 2));
            CHECK(r->ev.s[1].toks == toy::toy_greedy(pb, 2));
            const auto tail = std::vector<int>(r->ev.reads.begin() + at, r->ev.reads.end());
            after[0][on] = first_of(tail, 0);
            after[1][on] = first_of(tail, 1);
        }
        std::fprintf(stderr, "[rank-reads] after the rank-8 one arrived, the shorter read's first call at %d, the "
                     "rank-8 read's at %d (off); %d and %d (on)\n", after[0][0], after[1][0], after[0][1], after[1][1]);
        CHECK(after[0][0] < after[1][0]);   // (off: today's order - the shorter, admitted first, reads first)
        CHECK(after[1][1] < after[0][1]);   // (on: the highest effective rank's read goes first)
    }
    {   // the pause: while the rank-8 one reads, the rank-5 read stops at its next piece and goes on after the
        // rank-8 one's first token (its state kept - nothing read twice); off: both read on as today
        bool clean[2] = {true, true}, paused_only_up[2] = {false, false};
        for (const bool on : {false, true}) {
            auto r = std::make_unique<Rig>(device, 2, 0, 8, 64, "", 8, -1, toy::kContext, nullptr, 0,
                  [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.rank_reads = on; }, 1, 1);
            const auto pa = prompt_of(71, 64), pb = prompt_of(72, 64);
            r->submit(0, pa, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5);
            while (r->ev.s[0].read.empty() && r->ev.s[0].error.empty()) r->loop->step();
            CHECK(!r->ev.s[0].read.empty());
            r->submit(1, pb, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 8);   // (rank 8, the longer one now)
            const int at = (int) r->ev.reads.size();
            r->run();
            CHECK(r->ev.s[0].finish == "length" && r->ev.s[1].finish == "length");
            CHECK(r->ev.s[0].toks == toy::toy_greedy(pa, 2));   // (nothing read twice: both answers right)
            CHECK(r->ev.s[1].toks == toy::toy_greedy(pb, 2));
            for (const int slot : {0, 1}) {   // (no read twice: each slot's read positions grow)
                int64_t last = -1;
                for (const auto& e : r->ev.order) {
                    if (e.first != slot || e.second < 0) continue;
                    if (e.second <= last) clean[on] = false;
                    last = e.second;
                }
            }
            // on: between the rank-8 one's arrival and its first token only its reads go - the rank-5 read is paused
            const auto tail = std::vector<int>(r->ev.reads.begin() + at, r->ev.reads.end());
            const auto tok = std::find(tail.begin(), tail.end(), -1);
            paused_only_up[on] = tok != tail.end() && std::none_of(tail.begin(), tok, [](int s) { return s == 0; });
        }
        CHECK(clean[0] && clean[1]);
        std::fprintf(stderr, "[rank-reads] the paused read's pieces all after the higher one's first token: %s (on); "
                     "nothing read twice: %s %s\n", paused_only_up[1] ? "yes" : "no", clean[0] ? "yes" : "no",
                     clean[1] ? "yes" : "no");
        CHECK(paused_only_up[1]);
        CHECK(!paused_only_up[0]);   // (off: today - the lower read goes on beside the higher one)
    }
    {   // the starvation guard: the rank-8 one waits in the queue (one row only) - the lower read never stops for
        // more than read_starve_s without a piece: it gets one at least every read_starve_s and goes on, then the
        // higher one is admitted (off: today's path, both answer as before)
        for (const bool on : {false, true}) {
            auto r = std::make_unique<Rig>(device, 1, 0, 8, 64, "", 8, -1, toy::kContext, nullptr, 0,
                  [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.rank_reads = on; hc.read_starve_s = 0.05; }, 1, 1);
            const auto pa = prompt_of(73, 32), pb = prompt_of(74, 8);
            r->submit(0, pa, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5);
            while (r->ev.s[0].read.empty() && r->ev.s[0].error.empty()) r->loop->step();
            CHECK(!r->ev.s[0].read.empty());
            r->submit(1, pb, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 8);
            r->run(200000);
            CHECK(r->ev.s[0].finish == "length" && r->ev.s[1].finish == "length");
            CHECK(r->ev.s[0].toks == toy::toy_greedy(pa, 2));
            CHECK(r->ev.s[1].toks == toy::toy_greedy(pb, 2));
        }
    }
    {   // equal ranks unchanged: with all ranks equal the switch changes nothing - each read's chunk order and
        // the tokens are exactly as today (off vs on), the new request arriving mid-read and all
        std::vector<int64_t> rd[2][2];   // [slot][0: off, 1: on]
        std::vector<int32_t> tk[2];
        for (const bool on : {false, true}) {
            auto r = std::make_unique<Rig>(device, 2, 0, 8, 64, "", 8, -1, toy::kContext, nullptr, 0,
                  [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.rank_reads = on; }, 1, 1);
            const auto pa = prompt_of(81, 32), pb = prompt_of(82, 48);
            r->submit(0, pa, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5);
            while (r->ev.s[0].read.empty() && r->ev.s[0].error.empty()) r->loop->step();
            r->submit(1, pb, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5);   // (rank 5 like the first)
            r->run();
            CHECK(r->ev.s[0].finish == "length" && r->ev.s[1].finish == "length");
            CHECK(r->ev.s[0].toks == toy::toy_greedy(pa, 2));
            CHECK(r->ev.s[1].toks == toy::toy_greedy(pb, 2));
            rd[0][on] = r->ev.s[0].read, rd[1][on] = r->ev.s[1].read;
            tk[on].insert(tk[on].end(), r->ev.s[0].toks.begin(), r->ev.s[0].toks.end());
            tk[on].insert(tk[on].end(), r->ev.s[1].toks.begin(), r->ev.s[1].toks.end());
        }
        std::fprintf(stderr, "[rank-reads] equal ranks: the reads and the tokens %s (on vs off)\n",
                     rd[0][0] == rd[0][1] && rd[1][0] == rd[1][1] && tk[0] == tk[1] ? "exactly as today" : "CHANGED");
        CHECK(rd[0][0] == rd[0][1] && rd[1][0] == rd[1][1]);
        CHECK(tk[0] == tk[1]);
    }
    {   // (PLAN step 3) the guard's piece is sized by time while the higher one waits: the rank-5 read's chunk
        // that starts after the rank-8 one's arrival is about a second at the measured rate (read_hold_ms 1200:
        // a 1024-token chunk measures 0.853 tok/ms, the by-time chunk is 768), not the whole chunk - and the
        // answer is the same either way
        using V = std::vector<int64_t>;
        V a_reads[2];
        for (const bool on : {false, true}) {
            toy::faults().read_hold_ms = 1200;
            auto r = std::make_unique<Rig>(device, 1, 0, 8, 64, "", 1024, -1, 4096, nullptr, 2048,
                  [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.rank_reads = on; hc.read_starve_s = 0.05; }, 1, 1);
            const auto pa = prompt_of(83, 2048), pb = prompt_of(84, 29);
            r->submit(0, pa, 3, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5);
            while (r->ev.s[0].read.empty() && r->ev.s[0].error.empty()) r->loop->step();   // (the read has begun)
            CHECK(!r->ev.s[0].read.empty());
            r->submit(1, pb, 3, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 8);   // (rows=1: it waits in the queue)
            r->run(200000);
            toy::faults().read_hold_ms = 0;
            CHECK(r->ev.s[0].finish == "length" && r->ev.s[1].finish == "length");
            CHECK(r->ev.s[0].toks == toy::toy_greedy(pa, 3));
            CHECK(r->ev.s[1].toks == toy::toy_greedy(pb, 3));
            a_reads[on] = r->ev.s[0].read;
        }
        std::string fmt;
        for (int64_t x : a_reads[1]) fmt += std::to_string(x) + " ";
        std::string fmt0;
        for (int64_t x : a_reads[0]) fmt0 += std::to_string(x) + " ";
        std::fprintf(stderr, "[rank-reads] the lower read's chunks while the higher one waits: %s-> %s\n",
                     fmt0.c_str(), fmt.c_str());
        CHECK(!a_reads[0].empty() && !a_reads[1].empty());
        CHECK(a_reads[0].back() == 2048 && a_reads[1].back() == 2048);   // (both read the whole prompt)
        CHECK(a_reads[1].size() > 1 && a_reads[1][1] < a_reads[0][1]);   // (on: the piece after the arrival is
                                                                          //  the by-time 768, not the whole chunk)
    }
    {   // (PLAN step 4) the only high one takes up to 2 pieces in a row: with a long answer decoding beside, the
        // rank-8 read reaches its first word in fewer steps than the off run (a decode step - 16 rows a step on
        // the card - between its pieces costs it); the lower answer goes on all the same and answers right
        int steps[2] = {0, 0};
        for (const bool on : {false, true}) {
            auto r = std::make_unique<Rig>(device, 3, 0, 8, 64, "", 8, -1, toy::kContext, nullptr, 0,
                  [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.rank_reads = on; }, 1, 1);
            const auto pa = prompt_of(91, 64), pb = prompt_of(92, 32), pc = prompt_of(93, 8);
            r->submit(2, pc, 300, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 2);   // (the long answer)
            r->submit(0, pa, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 8);
            r->submit(1, pb, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5);
            int n = 0;
            while (r->ev.s[0].toks.empty() && r->ev.s[0].error.empty() && n < 100000) {
                if (!r->loop->step()) std::this_thread::sleep_for(std::chrono::microseconds(100));
                ++n;
            }
            steps[on] = n;
            r->run();
            CHECK(r->ev.s[0].finish == "length" && r->ev.s[1].finish == "length" && r->ev.s[2].finish == "length");
            CHECK(r->ev.s[0].toks == toy::toy_greedy(pa, 2));
            CHECK(r->ev.s[1].toks == toy::toy_greedy(pb, 2));
            CHECK(r->ev.s[2].toks == toy::toy_greedy(pc, 300));   // (the lower answer went on and answered right)
        }
        std::fprintf(stderr, "[rank-reads] steps to the rank-8 read's first word beside a decoding answer: %d (off), "
                     "%d (on)\n", steps[0], steps[1]);
        CHECK(steps[1] < steps[0]);   // (on: two pieces in a row - fewer decode steps between them)
    }
    {   // (PLAN step 5) four high reads at once (four voice questions): read together where the family can
        // (toy-join's reads_together 4), not one after the other - with the switch on every read call is a
        // shared one taking all four (4 parts a call); off: one part a call, one after the other
        int calls[2] = {0, 0}, parts[2] = {0, 0}, per_conv[2] = {0, 0};
        for (const bool on : {false, true}) {
            auto r = std::make_unique<Rig>(device, 4, 0, 8, 64, "", 8, -1, toy::kContext, nullptr, 0,
                  [on](conv::StoreConfig&, sched::HostConfig& hc) { hc.rank_reads = on; }, 1, 1, "toy-join");
            const auto p0 = prompt_of(101, 32), p1 = prompt_of(102, 32), p2 = prompt_of(103, 32), p3 = prompt_of(104, 32);
            r->submit(0, p0, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 8);
            r->submit(1, p1, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 8);
            r->submit(2, p2, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 8);
            r->submit(3, p3, 2, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 8);
            r->run();
            const std::vector<int32_t> ps[4] = {p0, p1, p2, p3};
            for (const int s : {0, 1, 2, 3}) {
                CHECK(r->ev.s[s].finish == "length");
                CHECK(r->ev.s[s].toks == toy::toy_greedy(ps[s], 2));
            }
            auto& c = toy::read_counts_of(*r->model);
            calls[on] = c.calls, parts[on] = c.parts;
            per_conv[on] = c.by_conv.empty() ? 0 : (int) c.by_conv.begin()->second;
        }
        std::fprintf(stderr, "[rank-reads] four high reads at once: read calls %d (off), %d (on); parts %d/%d; "
                     "one conversation's parts %d/%d\n", calls[0], calls[1], parts[0], parts[1], per_conv[0], per_conv[1]);
        CHECK(parts[0] == calls[0]);                   // (off: one part a call - the lone path, one after the other)
        CHECK(calls[1] > 0 && parts[1] == 4 * calls[1]);   // (on: every call is shared by all four - together)
        CHECK(per_conv[1] * 4 == parts[1]);            // (each of the four read the same number of chunks)
    }
}

// chat-tags-145: the request's chat tags (the wire's bgen k=v `ctag=`) ride into open() beside the record's
// hint - display only, never the match.  They are kept (the newest first), pruned when the record goes back
// past them (an edit), and two chats keep their own.  (The file round-trip and the 4-tag cap are conv::Store's,
// tested in store_test; here the wiring through open() is what stands.)
void chat_tags_cases(bool device) {
    g_seat = device ? "device seat (gpu::fake), chat tags" : "host seat, chat tags";
    auto by_hint = [](conv::Store& s, int64_t hint) -> conv::Record* {
        for (conv::Record* r : s.records())
            if (r->hint == hint) return r;
        return nullptr;
    };
    {   // a tag stands where its prompt ended; a continuing turn's tags lead in their sent order, the older follows
        Rig r(device, 2, 3);
        const auto p1 = prompt_of(31, 23);
        r.submit(0, p1, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5, {0x11}, 5);
        r.run();
        auto* rec = by_hint(*r.store, 5);
        CHECK(rec && rec->tags.size() == 1 && rec->tags[0].tag == 0x11 && rec->tags[0].pos == (int64_t) p1.size());
        const auto t2 = cat(cat(p1, r.ev.s[0].toks), prompt_of(4, 5));
        r.submit(1, t2, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5, {0x22, 0x33}, 5);
        r.run();
        rec = by_hint(*r.store, 5);
        CHECK(rec && rec->tags.size() == 3 && rec->tags[0].tag == 0x22 && rec->tags[1].tag == 0x33 &&
              rec->tags[2].tag == 0x11);
        CHECK(rec && rec->tags[0].pos == (int64_t) t2.size() && rec->tags[2].pos == (int64_t) p1.size());
    }
    {   // an edit rolls the record back to its checkpoint: the tag past it goes, the earlier ones stand
        Rig r(device, 2, 3);
        const auto p1 = prompt_of(31, 23);
        r.submit(0, p1, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5, {0xAA}, 5);
        r.run();
        const auto t2 = cat(cat(p1, r.ev.s[0].toks), prompt_of(4, 5));
        r.submit(1, t2, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5, {0xBB}, 5);
        r.run();
        auto edited = r.ev.s[1].toks;
        edited[2] = (edited[2] + 5) % toy::kVocab;
        const auto t3 = cat(cat(t2, edited), prompt_of(5, 4));
        r.submit(2, t3, 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5, {0xCC}, 5);
        r.run();
        auto* rec = by_hint(*r.store, 5);
        CHECK(rec && rec->tags.size() == 2 && rec->tags[0].tag == 0xCC && rec->tags[1].tag == 0xAA);
    }
    {   // two chats keep their own tags
        Rig r(device, 2, 3);
        r.submit(0, prompt_of(31, 23), 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5, {0x11}, 5);
        r.run();
        r.submit(1, prompt_of(32, 23), 12, -1, 0, 0, -1, 0, 1.0f, 0.0f, 0.0f, -1, 0.95f, 5, {0x22}, 6);
        r.run();
        auto* a = by_hint(*r.store, 5);
        auto* b = by_hint(*r.store, 6);
        CHECK(a && a->tags.size() == 1 && a->tags[0].tag == 0x11);
        CHECK(b && b->tags.size() == 1 && b->tags[0].tag == 0x22);
    }
}

int main() {
    sweep_stale_temp_dirs();
#ifndef _WIN32
    reader_ends_with_the_loop();
#endif
    quit_cases(false);
    quit_cases(true);
    quit_between_pieces_case(false);
    quit_between_pieces_case(true);
    cancel_between_pieces_case(false);
    cancel_between_pieces_case(true);
    quit_beside_read_case(false);
    quit_beside_read_case(true);
    watchdog_rule_case();
    lone_read_case(false);
    late_prompt_case(false);
    late_prompt_case(true);
    lone_call_case(false);
    lone_points_case();
    window_points_case(false);
    window_points_case(true);
    windowed_direct_case(false);
    windowed_direct_case(true);
    thinking_stop_cases(false);
    thinking_stop_cases(true);
    lone_read_case(true);
    lone_call_case(true);
    quiet_memory_case(false);
    quiet_memory_case(true);
    watchdog_case(false);
    watchdog_case(true);
    gather_case(false);
    gather_case(true);
    for (const bool d : {false, true}) window_where_case(d, false), window_where_case(d, true);
    cases(false);
    cases(true);
    beside_cases(false);
    beside_cases(true);
    for (const bool d : {false, true}) beside_read_cases(d), recover_cases(d), recover_beside_cases(d), memory_cases(d), wait_shortfall_cases(d), refused_cases(d), rest_cases(d), disk_cases(d), move_cases(d), adopt_room_cases(d), lp_cases(d), root_doc_cases(d), giveway_table_cases(d), giveway_family_cases(d), chat_tags_cases(d);
    sampling_parse_case();
    read_join_cases(false);
    read_join_cases(true);
    read_join_fault_cases(false);
    read_join_fault_cases(true);
    read_wait_cases(false);
    read_wait_cases(true);
    read_company_cases(false);
    read_company_cases(true);
    rank_read_cases(false);
    rank_read_cases(true);
    slow_read_chat_case(false);
    slow_read_chat_case(true);
    slow_read_chat_bound_case(false);
    slow_read_chat_bound_case(true);
    if (g_fail) {
        std::fprintf(stderr, "host_loop_test: %d failures\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "host_loop_test: OK\n");
    return 0;
}
