// models/ds4/tests/ds4_giveway_test.cpp - the seat's give-way (DS4_HOST_GIVE_WAY unit 2) over a fake engine:
// give_way()'s / take_back()'s contract - the engine's card answered only, CacheRoom first then the engine's
// experts on the give, the engine's experts first then CacheRoom on the take, the bytes accounted for - and that
// both run under the engine's mutex (Impl::engine_mu, ds4-pictures-144 unit 6), the gap
// docs/design/DS4-ON-HOST.md "The mutex, and the gap beside it" names closed (ds4-elastic-arena-145 step 3).
// And (ds4-layer-split-145 F1) the seat's multi-card path over the same fake: a 2-card describe_host spec
// driven through regions()/attach() (prefill's attach), each layer's window ring and compressor rows pinned
// against ITS card's rings part at the offset within that part - host_state_multi's per-card shape, the part
// order the F1 bug consumed wrong - and the ckv / ik / tail / drafter parts in its order.
// The engine's objects are the model host's (models/ds4/CMakeLists.txt), so the test compiles the seat
// (ds4_runtime.cpp, its tower ds4_tower.cpp) over a fake maya::ds4::Model defined here: every method the seat's
// translation unit references, the two the give-way drives recording what they were asked and holding a gate
// while it stands - two entries into the engine at once can only mean a call that did not take engine_mu.
// CacheRoom's own arithmetic is ds4_pack_test's; the room here is the unbound one (slot 0: give/take answer 0),
// the seat's state before bind() and after a refused one.  The pair's card test - the give-way's switch measured
// with a picture chat beside it (DS4-ON-HOST.md) - is owed when the switch is measured; what that run adds over
// this test is the real engine's streams and the encode's borrow, not the seat's ordering or its mutex.
// CPU only: no GPU, no engine.
#include "ds4/ds4_runtime.hpp"

#include "ds4/ds4_pack.hpp"
#include "ds4_model.hpp"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace saguaro::model;
using namespace saguaro::model::ds4;

static int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);   \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

// --------------------------------------------------------------------------- the fake engine's observable state

namespace {

// What the seat's give-way reached.  `gate` > 0 holds host_give/host_take inside the engine section, so a call
// that did not take the seat's mutex shows as two `inside` at once; the accounting fields record the bytes and
// the card each call was asked for and what it answered.
std::mutex g_m;
std::condition_variable g_cv;
int g_gate = 0;
int g_inside = 0;
int g_max_inside = 0;
int g_calls = 0;
uint64_t g_gave = 0, g_took = 0;             // bytes the engine answered
uint64_t g_give_want = 0, g_take_want = 0;   // bytes the seat asked for
int g_give_dev = -1, g_take_dev = -1;
bool g_give_all = true, g_take_all = true;   // false: answer the partial below instead
uint64_t g_give_partial = 0, g_take_partial = 0;

// The multi-card regions test's (ds4-layer-split-145 F1) engine-side state: the load's Options, the layout the
// fake's host_layout() answers (the test's own StateLayout - the pack's, which the seat's bind() compares
// against the engine's), the context and fed counts, and the last seq_attach()'s HostState and arguments.
bool g_loaded = false;
maya::ds4::Options g_opts;
int64_t g_max_context = 0;
int64_t g_fed = 0;
int g_feed_calls = 0;
int g_attach_calls = 0;
const saguaro::model::ds4::StateLayout* g_lay = nullptr;
maya::ds4::HostState g_att;
int64_t g_att_pos = -1;
const int32_t* g_att_tail = nullptr;
int g_att_n = -1;

void reset() {
    std::lock_guard<std::mutex> lk(g_m);
    g_gate = 0; g_inside = 0; g_max_inside = 0; g_calls = 0;
    g_gave = g_took = 0; g_give_want = g_take_want = 0; g_give_dev = g_take_dev = -1;
    g_give_all = g_take_all = true; g_give_partial = g_take_partial = 0;
    g_loaded = false; g_opts = maya::ds4::Options{}; g_max_context = 0; g_fed = 0;
    g_feed_calls = 0; g_attach_calls = 0; g_lay = nullptr;
    g_att = maya::ds4::HostState{}; g_att_pos = -1; g_att_tail = nullptr; g_att_n = -1;
}

void enter() {
    std::lock_guard<std::mutex> lk(g_m);
    ++g_inside;
    ++g_calls;
    if (g_inside > g_max_inside) g_max_inside = g_inside;
}

void hold() {   // the engine section in flight: wait while the gate stands
    std::unique_lock<std::mutex> lk(g_m);
    g_cv.wait(lk, [] { return g_gate == 0; });
}

void leave() {
    std::lock_guard<std::mutex> lk(g_m);
    --g_inside;
}

int in_flight() {
    std::lock_guard<std::mutex> lk(g_m);
    return g_inside;
}

void open() {
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_gate = 0;
    }
    g_cv.notify_all();
}

// The seat under test: a pack that reads as nothing, so the seat is unbound with a why - the give-way's state
// before bind() (CacheRoom's slot 0) and after a refused one.  One card, the engine's device 0.
ModelConfig seat_cfg() {
    ModelConfig cfg;
    cfg.pack = "no-such-pack";
    cfg.devices = {0};
    return cfg;
}

bool await_in_flight(int want, int ms = 2000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (in_flight() != want) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::yield();
    }
    return true;
}

}  // namespace

// --------------------------------------------------------------------------- the fake engine itself

namespace maya::ds4 {

// The fake's engine has no state of its own: the seat's give-way reaches none of it.  The multi-card regions
// test (ds4-layer-split-145 F1) drives the load and the attach over it - load() succeeds keeping the Options,
// host_layout() answers the layout the test set (g_lay), seq_attach() records the HostState the seat computed -
// and every method the seat's translation unit references but neither test drives refuses by name.  The Impl
// the Pimpl's destructor needs, empty: the fake's p_ is always null.
struct Model::Impl {};

Model::Model() = default;
Model::~Model() = default;

bool Model::load(const Options& o, std::string&) { g_loaded = true; g_opts = o; return true; }
bool Model::step(int, bool, std::string& err) { err = "fake engine: no step"; return false; }
bool Model::feed(const int*, int, int, std::string&, int) { ++g_feed_calls; return true; }
bool Model::draft(int, std::vector<int>&, std::vector<float>&, std::string& err, float, float, int, float, uint64_t,
                  uint64_t, int, float, float, int) { err = "fake engine: no draft"; return false; }
int Model::draft_block() const { return 0; }
int Model::verify_max() const { return 0; }
int Model::prompt_chunk() const { return 0; }
void Model::set_yield(std::function<bool()>) {}
int Model::fed() const { return (int) g_fed; }
int64_t Model::max_context() const { return g_max_context; }
int Model::dim() const { return 0; }
int Model::seq_count() const { return 0; }
void Model::seq_bind(int) {}
bool Model::seq_attach(int, const HostState& h, int64_t at, const int32_t* tail, int n, std::string&) {
    ++g_attach_calls;
    g_att = h;
    g_att_pos = at;
    g_att_tail = tail;
    g_att_n = n;
    return true;
}
int Model::seq_tail(int, int32_t*, int) const { return 0; }
HostLayout Model::host_layout() const {
    HostLayout h;
    if (g_lay == nullptr) return h;
    h.win_bytes = g_lay->win_bytes;
    for (uint64_t b : g_lay->comp_bytes) h.comp_bytes.push_back((size_t) b);
    h.ckv_row = g_lay->ckv_row;
    h.ik_row = g_lay->ik_row;
    h.tail = g_lay->tail;
    for (const auto& s : g_lay->sources) h.sources.push_back({s.layer, s.ratio, s.ik});
    h.drafter_rings = g_lay->drafter_rings;
    h.drafter_ring_bytes = g_lay->drafter_ring_bytes;
    return h;
}
Model::HostUse Model::host_use() const { return {}; }
bool Model::host_settle(bool, std::string&) { return true; }
bool Model::logits_row(int, float*, bool, std::string& err) { err = "fake engine: no logits_row"; return false; }
bool Model::step_multi(const int*, const int*, int, std::string& err) { err = "fake engine: no step_multi"; return false; }
bool Model::step_multi_spec(const int*, const int* const*, const int*, int, std::string& err) { err = "fake engine: no step_multi_spec"; return false; }
bool Model::spec_commit(int, int, std::string& err) { err = "fake engine: no spec_commit"; return false; }
int Model::image_token() const { return -1; }
void Model::set_images(std::vector<Image>) {}
size_t Model::vision_room() const { return 0; }
int Model::vision_device() const { return -1; }
Model::Tiers Model::tiers() const { return {}; }
bool Model::encode_image(const uint8_t*, int, int, std::vector<uint16_t>&, std::string& err) { err = "fake engine: no encode"; return false; }

uint64_t Model::host_give(int dev, uint64_t bytes) {
    enter();
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_give_want += bytes;
        g_give_dev = dev;
    }
    hold();   // the gate: the engine section in flight
    const uint64_t answered = g_give_all ? bytes : std::min<uint64_t>(g_give_partial, bytes);
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_gave += answered;
    }
    leave();
    return answered;
}

uint64_t Model::host_take(int dev, uint64_t bytes) {
    enter();
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_take_want += bytes;
        g_take_dev = dev;
    }
    hold();   // the gate: the engine section in flight
    const uint64_t answered = g_take_all ? bytes : std::min<uint64_t>(g_take_partial, bytes);
    {
        std::lock_guard<std::mutex> lk(g_m);
        g_took += answered;
    }
    leave();
    return answered;
}

void startup_env() {}
void startup_profile(Options&, const char*) {}
void startup_arch_defaults() {}
void startup_reserve(Options&) {}

}  // namespace maya::ds4

// --------------------------------------------------------------------------- the tests

// The give-way answers the engine's card only: another card's give-way moves nothing and touches no engine call,
// and a zero-byte give-way moves nothing either (the room's give covers it; the engine is not asked).  The
// zero-byte take-back is the seat asking the engine with 0 (its answer 0) - pinned as it stands.
static void test_first_card_only() {
    reset();
    Ds4Model m(seat_cfg());
    CHECK(m.give_way(1, 4096) == 0);
    CHECK(m.take_back(1, 4096) == 0);
    CHECK(g_calls == 0);
    CHECK(m.give_way(0, 0) == 0);
    CHECK(g_calls == 0);
    CHECK(m.take_back(0, 0) == 0);
    CHECK(g_calls == 1);   // host_take(0, 0): the engine is asked with 0, answers 0, the room's take is not reached
}

// The give: CacheRoom first (its 0 unbound), the engine's experts for the whole remainder, the answer accounted.
static void test_give_accounting() {
    reset();
    Ds4Model m(seat_cfg());
    CHECK(m.give_way(0, 8192) == 8192);
    CHECK(g_give_dev == 0);
    CHECK(g_give_want == 8192);
    CHECK(g_gave == 8192);
    reset();
    g_give_all = false;
    g_give_partial = 3072;
    CHECK(m.give_way(0, 8192) == 3072);   // what the engine cannot cover is CacheRoom's (0 unbound)
    CHECK(g_give_want == 8192);           // the room's 0 came first: the engine was asked for the whole remainder
}

// The take: the engine's experts first (the whole ask), then CacheRoom for the remainder (its 0 unbound).
static void test_take_accounting() {
    reset();
    Ds4Model m(seat_cfg());
    CHECK(m.take_back(0, 8192) == 8192);
    CHECK(g_take_dev == 0);
    CHECK(g_take_want == 8192);
    CHECK(g_took == 8192);
    reset();
    g_take_all = false;
    g_take_partial = 3072;
    CHECK(m.take_back(0, 8192) == 3072);
    CHECK(g_take_want == 8192);   // the engine was asked for the whole first
}

// The mutex, the gap closed: a give-way in flight holds engine_mu for its whole engine section, so a second
// give-way waits for the mutex - it is not inside the engine (one entry at once) until the first is through.
static void test_give_way_waits_for_the_engine_section() {
    reset();
    Ds4Model m(seat_cfg());
    g_gate = 1;   // the engine section in flight: host_give holds here until the test opens it
    std::atomic<bool> b_done{false};
    std::thread a([&] { m.give_way(0, 8192); });
    CHECK(await_in_flight(1));   // A is inside the fake's host_give, holding engine_mu
    std::thread b([&] { m.give_way(0, 8192); b_done = true; });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(in_flight() == 1);   // B waits for the mutex: a call without it would be inside host_give too
    CHECK(!b_done.load());
    open();
    a.join();
    b.join();
    CHECK(g_max_inside == 1);
    CHECK(g_calls == 2);
    CHECK(g_gave == 16384);
}

// The same mutex over the pair: a take-back's engine section serializes a give-way beside it, as it serializes
// the seat's encoder and every other engine call site.
static void test_take_back_serializes_with_give_way() {
    reset();
    Ds4Model m(seat_cfg());
    g_gate = 1;
    std::atomic<bool> b_done{false};
    std::thread a([&] { m.take_back(0, 8192); });
    CHECK(await_in_flight(1));
    std::thread b([&] { m.give_way(0, 8192); b_done = true; });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(in_flight() == 1);
    CHECK(!b_done.load());
    open();
    a.join();
    b.join();
    CHECK(g_max_inside == 1);
    CHECK(g_took == 8192);
    CHECK(g_gave == 8192);
}

// --------------------------------------------------------------------------- the seat's multi-card path
// (ds4-layer-split-145 F1) A made-up pack's sizes, as ds4_pack_test writes its own: six layers, KV sources at
// layers 1 (ratio 2, the indexer's keys) and 3 (ratio 1), the Engram's look-back, and the DSpark blocks (the
// drafter's rings part with SAGUARO_DS4_HOST_DRAFT on).
static void write_regions_pack(const std::string& dir) {
    std::filesystem::create_directories(dir);
    std::ofstream g(dir + "/ds4.txt");
    g << "vocab_size 1000\nhidden_size 1024\nnum_hidden_layers 6\nhead_dim 512\nindex_head_dim 128\nsliding_window 128\n"
         "n_routed_experts 4\nnum_experts_per_tok 2\ncompress_ratios 0,2,2,1,1,0\nkv_source_layer_ids 1,3\n"
         "index_source_layer_ids 2\nrope_scaling.original_max_position_embeddings 65536\nrope_scaling.factor 16\n"
         "dspark_block_size 5\nengram_layer_ids 1\n";
    std::ofstream t(dir + "/tensors.txt");
    unsigned long long off = 0;
    auto put = [&](const std::string& n, unsigned long long bytes) {
        t << "t " << n << " Q8_0 0 " << off << " " << bytes << " 1 " << bytes << "\n";
        off += bytes;
    };
    t << "file 0 made-up.gguf\n";
    put("embed.weight", 5000);
    put("layers.1.engram.embed.weight", 7000);
    put("head.weight", 9000);
    for (int il = 0; il < 6; ++il) {
        put("layers." + std::to_string(il) + ".attn.wq_a.weight", 1u << 20);
        for (int e = 0; e < 4; ++e)
            for (int w = 1; w <= 3; ++w)
                put("layers." + std::to_string(il) + ".ffn.experts." + std::to_string(e) + ".w" + std::to_string(w) +
                        ".weight",
                    1u << 20);
    }
    put("mtp.0.attn.wq_a.weight", 3000);
    put("mtp.0.ffn.experts.0.w1.weight", 500);
    std::ofstream b(dir + "/engram.bin", std::ios::binary);
    const int32_t hdr[6] = {1000, 1, 4, 1, 8, 0};
    b.write("DSE1", 4);
    b.write((const char*) hdr, sizeof hdr);
}

// One row's parts as the runtime's Store would hand them: every part's region a real buffer of the part's own
// bytes (host memory standing in for the cards' regions - the seat only computes pointers over them, nothing
// here dereferences one).  Fixed parts get their fixed_bytes, per-cell parts `cells` cells.
struct RowParts {
    std::vector<std::vector<char>> bufs;   // the memory, kept alive for the views' pointers
    std::vector<PartView> views;           // ModelSpec::state's order
};

static RowParts make_parts(const ModelSpec& s, int64_t cells) {
    RowParts r;
    for (const StatePart& q : s.state) {
        PartView v;
        if (q.fixed_bytes > 0) {
            r.bufs.emplace_back((size_t) q.fixed_bytes, 0);
            PartRegion& reg = q.tiers == Tier::host ? v.host : v.vram;
            reg.base = r.bufs.back().data();
            reg.bytes = q.fixed_bytes;
        } else {
            r.bufs.emplace_back((size_t) cells * (size_t) q.bytes_per_cell, 0);
            v.vram.base = r.bufs.back().data();
            v.vram.bytes = (uint64_t) cells * q.bytes_per_cell;
            v.vram.cells = cells;
        }
        r.views.push_back(v);
    }
    return r;
}

// The pins over the HostState the fake engine's seq_attach recorded, for a row at `pos` fed a 4-token chunk:
// every pointer against the part it belongs to, at the offset within that part - each layer's window ring and
// compressor rows against ITS card's rings part (host_state_multi's per-card shape; the F1 bug consumed one
// rings part and read the second card's rings as the first kv), the sources' rows and index keys and the
// Engram's tail in host_state_multi's order after the rings, and - with the drafter on - the blocks' rings
// last.  The expectations come from the shared parts (describe_host's placement, state_layout's offsets), not
// from regions()'s own arithmetic.
static void pin_attached(const ModelSpec& s, const StateLayout& lay, const RowParts& rp, int64_t pos) {
    CHECK(s.placement && s.placement->devices.size() == 2);
    if (!s.placement || s.placement->devices.size() != 2) return;
    CHECK(g_att_pos == pos);
    CHECK(g_att_n == std::min<int64_t>(lay.tail, pos));
    // the state's order, as host_state_multi emits it: the rings a card, the sources' kv rows, the index keys,
    // the Engram's tail (host), - with the drafter on - the blocks' rings last
    std::vector<std::string> names, want = {"rings", "rings", "kv.1", "kv.3", "index_keys.1", "engram_tail"};
    if (lay.drafter_rings > 0) want.push_back("drafter_rings");
    for (const StatePart& q : s.state) names.push_back(q.name);
    CHECK(names == want);
    // the card running each layer, and each card's rings part
    const size_t ncards = s.placement->devices.size();
    std::vector<int> card_of(lay.win_at.size(), -1);
    for (size_t c = 0; c < ncards; ++c) {
        const LayerRange& lr = s.placement->devices[c].layers;
        for (int il = lr.begin; il < lr.end && il < (int) lay.win_at.size(); ++il) card_of[(size_t) il] = (int) c;
    }
    std::vector<int> rings_at(ncards, -1);
    for (size_t k = 0; k < s.state.size(); ++k) {
        if (s.state[k].name != "rings") continue;
        for (size_t c = 0; c < ncards; ++c) {
            const LayerRange& lr = s.placement->devices[c].layers;
            if (s.state[k].layers.begin == lr.begin && s.state[k].layers.end == lr.end) rings_at[c] = (int) k;
        }
    }
    for (size_t c = 0; c < ncards; ++c) CHECK(rings_at[c] >= 0);
    // each layer's ring and the compressor's rows: its card's rings part, at the offset within that part
    CHECK(g_att.win.size() == lay.win_at.size());
    CHECK(g_att.c_kv.size() == lay.win_at.size());
    CHECK(g_att.c_score.size() == lay.win_at.size());
    for (size_t i = 0; i < lay.win_at.size() && i < g_att.win.size(); ++i) {
        const int c = card_of[i];
        CHECK(c >= 0);
        if (c < 0 || rings_at[(size_t) c] < 0) continue;
        const size_t k = (size_t) rings_at[(size_t) c];
        uint8_t* const base = (uint8_t*) rp.views[k].vram.base;
        CHECK(base != nullptr);
        if (base == nullptr) continue;
        const uint64_t first = (uint64_t) s.placement->devices[(size_t) c].layers.begin;
        CHECK(g_att.win[i] == base + (lay.win_at[i] - lay.win_at[(size_t) first]));
        if (lay.comp_bytes[i] > 0) {
            CHECK(g_att.c_kv[i] == (float*) (base + (lay.kv_at[i] - lay.win_at[(size_t) first])));
            CHECK(g_att.c_score[i] == (float*) (base + (lay.score_at[i] - lay.win_at[(size_t) first])));
        } else {
            CHECK(g_att.c_kv[i] == nullptr);
            CHECK(g_att.c_score[i] == nullptr);
        }
    }
    // the sources' rows and index keys, in the sources' order, each part on the card running its source layer
    CHECK(g_att.ckv.size() == lay.sources.size());
    CHECK(g_att.ik.size() == lay.sources.size());
    for (size_t j = 0; j < lay.sources.size() && j < g_att.ckv.size(); ++j) {
        uint8_t* kv_base = nullptr;
        uint8_t* ik_base = nullptr;
        int kv_dev = -1;
        for (size_t k = 0; k < s.state.size(); ++k) {
            const StatePart& q = s.state[k];
            if (q.name == "kv." + std::to_string(lay.sources[j].layer)) {
                kv_base = (uint8_t*) rp.views[k].vram.base;
                kv_dev = q.dev;
            }
            if (lay.sources[j].ik && q.name == "index_keys." + std::to_string(lay.sources[j].layer))
                ik_base = (uint8_t*) rp.views[k].vram.base;
        }
        CHECK(kv_base != nullptr);
        CHECK(g_att.ckv[j] == kv_base);
        CHECK(kv_dev == card_of[(size_t) lay.sources[j].layer]);
        if (lay.sources[j].ik) {
            CHECK(ik_base != nullptr);
            CHECK(g_att.ik[j] == ik_base);
        } else {
            CHECK(g_att.ik[j] == nullptr);
        }
    }
    // the Engram's tail: the host part's own base, the tokens the seat asked the engine to keep
    int32_t* tail_base = nullptr;
    for (size_t k = 0; k < s.state.size(); ++k)
        if (s.state[k].name == "engram_tail") tail_base = (int32_t*) rp.views[k].host.base;
    CHECK(tail_base != nullptr);
    CHECK(g_att_tail == tail_base);
    // the drafter's rings: with the switch on and the pack's blocks, the last part (the first card's), one
    // window ring a block; empty without
    if (lay.drafter_rings > 0) {
        CHECK(g_att.dwin.size() == (size_t) lay.drafter_rings);
        uint8_t* dr_base = nullptr;
        for (size_t k = 0; k < s.state.size(); ++k)
            if (s.state[k].name == "drafter_rings") dr_base = (uint8_t*) rp.views[k].vram.base;
        CHECK(dr_base != nullptr);
        for (int i = 0; i < lay.drafter_rings && i < (int) g_att.dwin.size(); ++i)
            CHECK(g_att.dwin[(size_t) i] == dr_base + (size_t) i * lay.drafter_ring_bytes);
        for (size_t k = 0; k < s.state.size(); ++k)
            if (s.state[k].name == "drafter_rings") CHECK(s.state[k].dev == s.placement->devices[0].dev);
    } else {
        CHECK(g_att.dwin.empty());
    }
}

// (ds4-layer-split-145 F1) The seat's multi-card path over the fake engine: a 2-card describe_host spec (the
// layer split over unequal cards) driven through regions()/attach() - prefill's attach - and the HostState
// seq_attach was handed pinned pointer by pointer.  The F1 bug is what this pins against: the seat consuming
// host_state()'s single-rings-part shape while host_state_multi emits one rings part a card handed the engine
// out-of-bounds ring pointers for every layer past the first card and every ckv/ik/tail part off by one.
// No card, no engine: the buffers are host memory standing in for the cards' regions.
static void test_multi_card_regions() {
    const std::string root =
        (std::filesystem::temp_directory_path() / ("ds4_giveway_regions_" + std::to_string((long) ::getpid()))).string();
    const std::string dir = root + "/Made-Up/maya-ds4";
    std::filesystem::remove_all(root);
    write_regions_pack(dir);

    // Two cards, unequal rooms (8 against 24 GiB): the split is exec's rule's over the family's per-layer
    // costs, and the test takes it as it comes - both cards run at least one layer, contiguously, in order
    ModelConfig cfg;
    cfg.pack = dir;
    cfg.devices = {0, 1};
    cfg.max_context = 512;
    saguaro::exec::DeviceFact f0, f1;
    f0.id = 0, f0.vram_bytes = 8ull << 30;
    f1.id = 1, f1.vram_bytes = 24ull << 30;
    cfg.topology.devices = {f0, f1};

    const ModelSpec s = describe_host(cfg);
    CHECK(s.placement && s.placement->devices.size() == 2);
    CHECK(s.placement && s.placement->layout == "layer-split");
    if (!s.placement || s.placement->devices.size() != 2) {
        std::filesystem::remove_all(root);
        return;
    }
    CHECK(s.placement->devices[0].layers.begin == 0);
    CHECK(s.placement->devices[1].layers.end == 6);
    CHECK(s.placement->devices[0].layers.end > s.placement->devices[0].layers.begin);
    CHECK(s.placement->devices[1].layers.end > s.placement->devices[1].layers.begin);
    CHECK(s.placement->devices[1].layers.begin == s.placement->devices[0].layers.end);

    Pack p;
    StateLayout lay;
    std::string err;
    CHECK(read_pack(dir, p, err) && err.empty());
    CHECK(state_layout(p, lay, err) && err.empty());
    CHECK(lay.sources.size() == 2);
    CHECK(lay.tail > 0);

    // The seat over the fake engine, the drafter off: the load succeeds, the layout the fake answers is the
    // pack's own (bind() compares the two), and seq_attach records what the seat computed
    unsetenv("SAGUARO_DS4_HOST_DRAFT");
    {
        reset();
        g_lay = &lay;
        g_max_context = cfg.max_context;
        g_fed = 4;
        Ds4Model m(cfg);
        const Status st = m.bind({});
        CHECK(st.ok);
        if (!st.ok) {
            std::fprintf(stderr, "  bind said: %s\n", st.message.c_str());
            std::filesystem::remove_all(root);
            return;
        }
        CHECK(g_loaded);
        // the plan's split rides the load: tp 1, the per-card layer counts in the order of the cards
        CHECK(g_opts.host_state);
        CHECK(g_opts.tp == 1);
        CHECK(g_opts.split.size() == 2);
        if (g_opts.split.size() == 2) {
            CHECK(g_opts.split[0] == s.placement->devices[0].layers.end - s.placement->devices[0].layers.begin);
            CHECK(g_opts.split[1] == s.placement->devices[1].layers.end - s.placement->devices[1].layers.begin);
        }
        const RowParts rp = make_parts(s, 16);
        SeqView row;
        row.conv = 1;
        row.pos = 5;
        row.kv.parts = std::span<const PartView>(rp.views);
        ReadCtx ctx;   // no logits window: the chunk's logits are not sampled here
        const std::vector<int32_t> chunk = {1, 2, 3, 4};
        const Status st2 = m.prefill(row, chunk, ctx);
        CHECK(st2.ok);
        CHECK(g_attach_calls == 1);
        CHECK(g_feed_calls == 1);
        pin_attached(s, lay, rp, 5);
    }

    // The same over the drafter on: the blocks' rings part last (host_state_multi's order), on the first card
    setenv("SAGUARO_DS4_HOST_DRAFT", "1", 1);
    const ModelSpec s2 = describe_host(cfg);
    StateLayout lay2;
    CHECK(state_layout(p, lay2, err));
    CHECK(lay2.drafter_rings == 1 && lay2.drafter_ring_bytes > 0);
    CHECK(!s2.state.empty() && s2.state.back().name == "drafter_rings");
    {
        reset();
        g_lay = &lay2;
        g_max_context = cfg.max_context;
        g_fed = 4;
        Ds4Model m2(cfg);
        const Status st = m2.bind({});
        CHECK(st.ok);
        if (!st.ok) {
            std::fprintf(stderr, "  bind (drafter on) said: %s\n", st.message.c_str());
            unsetenv("SAGUARO_DS4_HOST_DRAFT");
            std::filesystem::remove_all(root);
            return;
        }
        CHECK(g_opts.dspark);   // the blocks load with the drafter on, as the pack declared them
        const RowParts rp = make_parts(s2, 16);
        SeqView row;
        row.conv = 2;
        row.pos = 5;
        row.kv.parts = std::span<const PartView>(rp.views);
        ReadCtx ctx;
        const std::vector<int32_t> chunk = {1, 2, 3, 4};
        const Status st2 = m2.prefill(row, chunk, ctx);
        CHECK(st2.ok);
        CHECK(g_attach_calls == 1);
        pin_attached(s2, lay2, rp, 5);
    }
    unsetenv("SAGUARO_DS4_HOST_DRAFT");
    g_lay = nullptr;
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
}

int main() {
    test_first_card_only();
    test_give_accounting();
    test_take_accounting();
    test_give_way_waits_for_the_engine_section();
    test_take_back_serializes_with_give_way();
    test_multi_card_regions();
    if (g_failures != 0) {
        std::fprintf(stderr, "ds4_giveway_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ds4_giveway_test: ok\n");
    return 0;
}