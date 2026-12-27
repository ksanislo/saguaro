// sm61_batch_attn: one launch each for the block scores, the K/V fetch and the attention of a window of several slots,
// against today's launches a row at a time, bit for bit.  Exit 77 off a Pascal card.
//
//   sm61_batch_attn_test            synthetic windows of Qwen4-35B-A3B's shape
//   sm61_batch_attn_test FILE...    windows an engine wrote (one layer a file), against its own output too, then timed
//
// A case is a run of windows over the same slots, so blocks are fetched, found again and evicted, and a slot can join and
// come back.  Every call is recorded into a CUDA graph, as the engine records it, and its kernel nodes are counted: the
// output would be the same too if the new path never ran.  A slot's rows fetched together leave another residency map than
// rows fetched one by one, so the maps are not compared: every block a row chose must be resident, with the host's bytes.
//
// Then the same cases run on versions with one mistake each, built from today's launches; each must fail the check named
// beside it, or the test fails.
#include "saguaro_qfn/core/compiled_geo.hpp"
#include "saguaro_qfn/core/kernel_settings.hpp"
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/kernels/kv_stream.hpp"
#include "saguaro_qfn/kernels/qsa.hpp"
#include "saguaro_qfn/kernels/qsa_decode_attn.hpp"
#include "saguaro_qfn/kernels/qsa_select.hpp"
#include "saguaro_qfn/kernels/sm61_batch_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace ba = strata::kernels::batch_attn;

namespace {

constexpr int64_t RING = 5120;          // the smallest window of blocks the engine streams with (qsa_kv_resident_min)
constexpr int64_t SWEEP = 1024;         // kv_stream_resolve takes no fewer
constexpr int64_t MAGIC = 0x4e545441;   // a captured window: MAGIC, 12 numbers, layer, card, 0
cudaStream_t g_st;
k::QsaShapes S;
int64_t CAP, MB;                        // the selection's capacity, the scores' blocks a row

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "sm61_batch_attn_test: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
std::vector<void*> g_dev, g_host;
template <typename T> T* room(size_t n) {
    T* p = nullptr;
    ck(strata::mem_route::routed_cudaMalloc((void**) &p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    g_dev.push_back(p);
    return p;
}
template <typename T> T* pinned(size_t n) {
    void* p = nullptr;
    ck(strata::mem_route::routed_cudaHostAlloc(&p, n * sizeof(T) + 64, cudaHostAllocMapped), "host");
    g_host.push_back(p);
    return (T*) p;
}
void free_all() {
    for (void* p : g_dev) ck(strata::mem_route::routed_cudaFree(p), "free");
    for (void* p : g_host) ck(strata::mem_route::routed_cudaFreeHost(p), "free");
    g_dev.clear(); g_host.clear();
}
template <typename T> void put(T* d, const std::vector<T>& v) { ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "copy"); }
template <typename T> std::vector<T> get(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "copy");
    return v;
}
bool same(const float* a, const float* b, size_t n) { return std::memcmp(get(a, n).data(), get(b, n).data(), n * 4) == 0; }

// `f` recorded into a graph and the graph run once: its kernel launches, or -1 when `f` refused the window
int launches(const std::function<bool()>& f) {
    ck(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal), "begin capture");
    const bool took = f();
    cudaGraph_t g = nullptr;
    ck(cudaStreamEndCapture(g_st, &g), "end capture");
    size_t n = 0;
    ck(cudaGraphGetNodes(g, nullptr, &n), "nodes");
    std::vector<cudaGraphNode_t> nodes(n);
    if (n) ck(cudaGraphGetNodes(g, nodes.data(), &n), "nodes");
    int kernels = 0;
    for (cudaGraphNode_t x : nodes) {
        cudaGraphNodeType t;
        ck(cudaGraphNodeGetType(x, &t), "node type");
        kernels += t == cudaGraphNodeTypeKernel;
    }
    if (n) {
        cudaGraphExec_t ex = nullptr;
        ck(cudaGraphInstantiate(&ex, g, 0), "instantiate");
        ck(cudaGraphLaunch(ex, g_st), "launch");
        ck(cudaStreamSynchronize(g_st), "sync");
        ck(cudaGraphExecDestroy(ex), "destroy");
    }
    ck(cudaGraphDestroy(g), "destroy");
    if (!took && kernels) return 1000 + kernels;   // refused, and launched all the same
    return took ? kernels : -1;
}

struct Chat { const float *pooled, *dead; k::KvHostPools host; int64_t blocks; };   // a slot's keys and its whole K/V
size_t cells() { return (size_t) (S.n_head_kv * S.page_size); }
size_t groups() { return (size_t) S.head_dim / 64; }
size_t iq() { return (size_t) (S.idx_n_head * S.idx_dim); }
size_t hq() { return (size_t) (S.n_head * S.head_dim); }
size_t scratch_row() { return (size_t) k::qsa_decode_attn_scratch_floats(CAP, S); }

struct Side {   // one side's residency maps, blocks in VRAM and outputs
    std::vector<k::KvStreamMap> map;
    std::vector<k::QsaAttnPools> pools;
    float *scores, *scratch, *attn;
    int32_t* sel;
};
struct Inputs { const float *qidx, *qcur; const int32_t* steps; };

Side make_side(size_t chats) {
    Side d;
    d.scores = room<float>(8 * (size_t) MB); d.scratch = room<float>(8 * scratch_row()); d.attn = room<float>(8 * hq());
    d.sel = room<int32_t>(8 * (size_t) CAP);
    for (size_t i = 0; i < chats; ++i) {
        k::KvStreamMap m;
        m.n_blocks = MB; m.n_slots = RING;
        m.page_table = room<int32_t>((size_t) MB);
        for (int32_t** a : {&m.slot_block, &m.slot_stamp, &m.slot_ref, &m.miss_block, &m.miss_slot}) *a = room<int32_t>(RING);
        m.ctl = room<int32_t>(k::kKvCtlInts);
        k::QsaAttnPools p;
        p.page_table = m.page_table;
        p.k_q = room<int8_t>(RING * cells() * S.head_dim); p.v_q = room<int8_t>(RING * cells() * S.head_dim);
        p.k_scale = room<uint16_t>(RING * cells() * groups()); p.v_scale = room<uint16_t>(RING * cells() * groups());
        d.map.push_back(m);
        d.pools.push_back(p);
    }
    return d;
}

// today's launches, a row at a time (verify.cpp's loop); the parts apart for the versions with a mistake
void scores_row(const ba::Slots& w, int i, int t, const Inputs& in, Side& d) {
    k::qsa_block_scores(w.pooled[i], w.dead[i], in.qidx + t * iq(), in.steps + t * k::kStepCount, 1, MB, S, d.scores + (size_t) t * MB, g_st);
}
void topk_row(int t, const Inputs& in, Side& d) {
    k::qsa_block_topk(d.scores + (size_t) t * MB, in.steps + t * k::kStepCount, 1, MB, CAP, S, d.sel + (size_t) t * CAP, g_st);
}
void fetch_rows(const ba::Slots& w, int i, int t, int n, const Inputs& in, Side& d) {
    if (w.map[i].n_slots) k::kv_stream_resolve(w.map[i], w.pools[i], w.host[i], k::kKvInt8, d.sel + (size_t) t * CAP, in.steps + t * k::kStepCount, n, CAP, S, g_st);
}
void attend_row(const ba::Slots& w, int i, int t, const Inputs& in, Side& d) {
    k::qsa_decode_attn_batch(in.qcur + t * hq(), w.pools[i], d.sel + (size_t) t * CAP, in.steps + t * k::kStepCount, CAP, S, d.scratch + t * scratch_row(), d.attn + t * hq(), 1, g_st);
}
template <class F> bool each_row(const ba::Slots& w, F f) { for (int i = 0; i < w.n; ++i) for (int t = w.first[i]; t < w.first[i] + w.ntok[i]; ++t) f(i, t); return true; }
bool today(const ba::Slots& w, const Inputs& in, Side& d) { return each_row(w, [&](int i, int t) { scores_row(w, i, t, in, d); topk_row(t, in, d); fetch_rows(w, i, t, 1, in, d); attend_row(w, i, t, in, d); }); }

using Part = std::function<bool(const ba::Slots&, const Inputs&, Side&)>;
struct Arm { Part scores, fetch, attend; bool engine = false; };
bool scores_now(const ba::Slots& w, const Inputs& in, Side& d) { return each_row(w, [&](int i, int t) { scores_row(w, i, t, in, d); }); }
bool fetch_now(const ba::Slots& w, const Inputs& in, Side& d) { for (int i = 0; i < w.n; ++i) fetch_rows(w, i, w.first[i], w.ntok[i], in, d); return true; }
bool attend_now(const ba::Slots& w, const Inputs& in, Side& d) { return each_row(w, [&](int i, int t) { attend_row(w, i, t, in, d); }); }

struct Rows { int chat; int64_t pos; int n; };   // a slot of a window: its first new cell, its rows
using Window = std::vector<Rows>;
using Fails = std::map<std::string, std::set<std::string>>;   // check -> the cases it failed in

ba::Slots slots_of(const Window& win, const std::vector<Chat>& chats, const Side& d) {
    ba::Slots w;
    int first = 0;
    for (const Rows& r : win) {
        const int i = w.n++;
        w.first[i] = first; w.ntok[i] = r.n; first += r.n;
        w.pooled[i] = chats[r.chat].pooled; w.dead[i] = chats[r.chat].dead; w.host[i] = chats[r.chat].host;
        w.pools[i] = d.pools[r.chat]; w.map[i] = d.map[r.chat];
    }
    return w;
}

// the window through today's launches on `now` and through `arm` on `one`, and everything that must hold after it
void compare(const Arm& arm, const Window& win, const std::vector<Chat>& chats, const Inputs& in, Side& now, Side& one, const std::string& name, Fails& bad) {
    auto want = [&](bool ok, const char* what) { if (!ok) bad[what].insert(name); };
    const ba::Slots wn = slots_of(win, chats, now), wo = slots_of(win, chats, one);
    const int R = wn.first[wn.n - 1] + wn.ntok[wn.n - 1];
    bool streams = false;
    for (int i = 0; i < wo.n; ++i) streams = streams || wo.map[i].n_slots;
    for (Side* d : {&now, &one}) {   // what no row writes must stay as it is
        ck(cudaMemset(d->scores, 0x5a, 8 * (size_t) MB * 4), "memset");
        ck(cudaMemset(d->sel, 0, 8 * (size_t) CAP * 4), "memset");
        ck(cudaMemset(d->attn, 0x5a, 8 * hq() * 4), "memset");
    }
    std::vector<int32_t> epoch;
    for (const auto& m : one.map) epoch.push_back(get(m.ctl, 1)[0]);
    want(!arm.engine || ba::refusal(wo, CAP, S) == ba::Refusal::kNone, "refusal: none for a window that is taken");
    launches([&] { return today(wn, in, now); });
    want(launches([&] { return arm.scores(wo, in, one); }) == 1, "scores: one launch");
    want(same(now.scores, one.scores, 8 * (size_t) MB), "scores: the bits");
    launches([&] { k::qsa_block_topk(one.scores, in.steps, R, MB, CAP, S, one.sel, g_st); return true; });
    const std::vector<int32_t> ids = get(one.sel, 8 * (size_t) CAP), steps = get(in.steps, (size_t) R * k::kStepCount);
    want(ids == get(now.sel, ids.size()), "the chosen cells");
    want(launches([&] { return arm.fetch(wo, in, one); }) == (streams ? 2 : 0), "fetch: two launches, none without a streamed slot");
    bool there = true, bytes = true, over = false;
    for (int i = 0; i < wo.n; ++i) {
        const k::KvStreamMap& m = wo.map[i];
        if (!m.n_slots) continue;
        const auto table = get(m.page_table, (size_t) MB), back = get(m.slot_block, (size_t) m.n_slots);
        const auto kq = get(wo.pools[i].k_q, RING * cells() * S.head_dim), vq = get(wo.pools[i].v_q, RING * cells() * S.head_dim);
        const auto ks = get(wo.pools[i].k_scale, RING * cells() * groups()), vs = get(wo.pools[i].v_scale, RING * cells() * groups());
        over = over || get(m.ctl, 4)[3];
        std::set<int> blocks;
        for (int t = wo.first[i]; t < wo.first[i] + wo.ntok[i]; ++t)
            for (int c = 0; c < steps[(size_t) t * k::kStepCount + k::kStepWidth]; ++c) blocks.insert(ids[(size_t) t * CAP + c] / (int) S.page_size);
        const size_t q = cells() * S.head_dim, g = cells() * groups();
        for (int b : blocks) {
            const int sl = table[(size_t) b];
            if (sl < 0 || sl >= m.n_slots || back[(size_t) sl] != b) { there = false; continue; }
            const k::KvHostPools& h = wo.host[i];
            bytes = bytes && !std::memcmp(&kq[sl * q], h.k_q + b * q, q) && !std::memcmp(&vq[sl * q], h.v_q + b * q, q) &&
                    !std::memcmp(&ks[sl * g], h.k_scale + b * g, g * 2) && !std::memcmp(&vs[sl * g], h.v_scale + b * g, g * 2);
        }
    }
    want(there, "fetch: every chosen block resident");
    want(bytes, "fetch: the blocks' bytes");
    want(!over, "fetch: no overflow");
    for (size_t c = 0; c < one.map.size(); ++c)
        if (std::none_of(win.begin(), win.end(), [&](const Rows& r) { return r.chat == (int) c; })) want(get(one.map[c].ctl, 1)[0] == epoch[c], "fetch: the other slots left alone");
    want(launches([&] { return arm.attend(wo, in, one); }) == 2, "attention: two launches");
    want(same(now.attn, one.attn, 8 * hq()), "attention: the bits");
}

// every map emptied; `tight`: the smallest window of blocks that holds what `most` rows can name
void empty_maps(std::vector<Side*> sides, const std::vector<int>& most, bool tight) {
    for (Side* d : sides)
        for (size_t c = 0; c < d->map.size(); ++c) {
            if (!d->map[c].n_slots) continue;   // resident
            d->map[c].n_slots = tight ? std::min(RING, std::max(SWEEP, most[c] * (CAP / S.page_size + 2))) : RING;
            k::kv_stream_reset(d->map[c], nullptr);
        }
    ck(cudaDeviceSynchronize(), "sync");
}

struct Case { std::string name; bool tight; std::vector<Window> windows; };
const int64_t LENGTHS[8] = {36000, 400, 2500, 34000, 900, 2060, 5000, 40};   // cells a chat has room for; 0 and 3 stream
constexpr int RESIDENT = 8;   // chat 8: chat 2's K/V, fully resident

const std::vector<Case>& cases() {
    static const std::vector<Case> c = {
        {"eight slots, a row each", false, {{{0, 35000, 1}, {1, 300, 1}, {2, 2400, 1}, {3, 33000, 1}, {4, 800, 1}, {5, 2050, 1}, {6, 4900, 1}, {7, 3, 1}}}},
        {"a streamed chat's 5 rows beside three short ones", false, {{{0, 35000, 5}, {1, 300, 1}, {4, 800, 1}, {7, 20, 1}}, {{0, 35003, 5}, {1, 301, 1}, {4, 801, 1}, {7, 21, 1}}}},
        {"rows 1, 2, 1, 4, out of slot order", false, {{{6, 4000, 1}, {2, 2047, 2}, {7, 0, 1}, {3, 32766, 4}}}},
        {"around a block's end and the width of the selection", false, {{{5, 2049, 4}, {1, 3, 4}}, {{7, 0, 1}, {5, 2047, 4}, {1, 7, 3}}}},
        {"smallest window of blocks: two streamed chats, 4 rows each", true, {{{0, 35000, 4}, {3, 33000, 4}}, {{0, 35001, 4}, {3, 33004, 4}}, {{3, 33005, 4}, {0, 35005, 4}}, {{0, 20000, 4}, {3, 15000, 4}}}},
        {"slots join and finish", true, {{{0, 34000, 2}, {1, 100, 2}}, {{1, 101, 1}, {0, 34002, 3}, {4, 10, 3}}, {{4, 13, 2}, {1, 102, 4}}, {{4, 15, 1}, {0, 34004, 3}, {6, 3000, 3}}}},
        {"a resident chat beside streamed ones", false, {{{RESIDENT, 2400, 3}, {0, 35000, 3}, {1, 200, 1}}}},
        {"resident chats only", false, {{{RESIDENT, 2300, 2}, {RESIDENT + 1, 4000, 2}}}},
    };
    return c;
}

struct Synthetic { std::vector<Chat> chats; Side now, one; float *qidx, *qcur; int32_t* steps; };
Synthetic& synthetic() {
    static Synthetic w;
    if (!w.chats.empty()) return w;
    std::mt19937 rng(1224);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto half = [&] { const uint32_t x = rng(); return (uint16_t) (((10u + (x >> 1) % 7u) << 10) | ((x >> 4) & 0x3ffu)); };   // 2^-5 .. 2^2
    for (int64_t len : LENGTHS) {
        Chat c;
        c.blocks = (len + 8) / S.page_size + 1;
        std::vector<float> pooled((size_t) (c.blocks * S.idx_dim)), dead((size_t) S.idx_dim);
        for (float& x : pooled) x = nd(rng);
        for (float& x : dead) x = nd(rng);
        float* p = room<float>(pooled.size());
        float* e = room<float>(dead.size());
        put(p, pooled); put(e, dead);
        c.pooled = p; c.dead = e;
        const size_t q = c.blocks * cells() * S.head_dim, g = c.blocks * cells() * groups();
        c.host.k_q = pinned<int8_t>(q); c.host.v_q = pinned<int8_t>(q); c.host.k_scale = pinned<uint16_t>(g); c.host.v_scale = pinned<uint16_t>(g);
        for (size_t i = 0; i + 4 <= q; i += 4) { const uint32_t a = rng(), b = rng(); std::memcpy(c.host.k_q + i, &a, 4); std::memcpy(c.host.v_q + i, &b, 4); }
        for (size_t i = 0; i < g; ++i) { c.host.k_scale[i] = half(); c.host.v_scale[i] = half(); }
        w.chats.push_back(c);
    }
    w.chats.push_back(w.chats[2]);
    w.chats.push_back(w.chats[6]);
    w.now = make_side(w.chats.size());
    w.one = make_side(w.chats.size());
    std::vector<int32_t> id((size_t) MB);
    for (Side* d : {&w.now, &w.one})
        for (size_t c = RESIDENT; c < w.chats.size(); ++c) {   // block b in slot b, all of them
            const Chat& h = w.chats[c];
            const size_t q = h.blocks * cells() * S.head_dim, g = h.blocks * cells() * groups();
            for (size_t b = 0; b < id.size(); ++b) id[b] = b < (size_t) h.blocks ? (int32_t) b : -1;   // (a wrong version may ask for another chat's)
            put(d->map[c].page_table, id);
            ck(cudaMemcpy((void*) d->pools[c].k_q, h.host.k_q, q, cudaMemcpyHostToDevice), "copy"); ck(cudaMemcpy((void*) d->pools[c].v_q, h.host.v_q, q, cudaMemcpyHostToDevice), "copy");
            ck(cudaMemcpy((void*) d->pools[c].k_scale, h.host.k_scale, g * 2, cudaMemcpyHostToDevice), "copy"); ck(cudaMemcpy((void*) d->pools[c].v_scale, h.host.v_scale, g * 2, cudaMemcpyHostToDevice), "copy");
            d->map[c].n_slots = 0;
        }
    w.qidx = room<float>(8 * iq()); w.qcur = room<float>(8 * hq()); w.steps = room<int32_t>(8 * k::kStepCount);
    return w;
}

Fails run(const Arm& arm) {
    Synthetic& w = synthetic();
    std::mt19937 rng(2412);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rnd = [&](size_t n, float s) { std::vector<float> v(n); for (float& x : v) x = s * nd(rng); return v; };
    const Inputs in{w.qidx, w.qcur, w.steps};
    Fails bad;
    for (const Case& c : cases()) {
        std::vector<int> most(w.chats.size(), 1);
        for (const Window& win : c.windows) for (const Rows& r : win) most[(size_t) r.chat] = std::max(most[(size_t) r.chat], r.n);
        empty_maps({&w.now, &w.one}, most, c.tight);
        for (const Window& win : c.windows) {
            put(w.qidx, rnd(8 * iq(), 1.f)); put(w.qcur, rnd(8 * hq(), 0.3f));
            std::vector<int32_t> steps(8 * k::kStepCount);
            int t = 0;
            for (const Rows& r : win) for (int i = 0; i < r.n; ++i) k::qsa_step_fill(steps.data() + (t++) * k::kStepCount, r.pos + i, S);
            put(w.steps, steps);
            compare(arm, win, w.chats, in, w.now, w.one, c.name, bad);
        }
    }
    // refused, and nothing launched
    const std::vector<int> five(w.chats.size(), 5);
    auto refused = [&](const ba::Slots& s, const char* what, const std::string& where, bool fetch_only) {
        const bool ok = launches([&] { return arm.fetch(s, in, w.one); }) == -1 &&
                        (fetch_only || (launches([&] { return arm.scores(s, in, w.one); }) == -1 && launches([&] { return arm.attend(s, in, w.one); }) == -1));
        if (!ok) bad[what].insert(where);
    };
    empty_maps({&w.one}, five, false);
    for (int n : {1, 3, 8}) refused(slots_of({{0, 100, n}}, w.chats, w.one), "one slot alone: refused", std::to_string(n) + " rows", false);
    ba::Slots mixed = slots_of({{0, 100, 2}, {1, 100, 1}}, w.chats, w.one);
    mixed.pools[1].v_q4 = (const uint8_t*) mixed.pools[1].v_q;   // int8 K, q4_0 V, as attn_kv_mode reads it
    if (launches([&] { return arm.attend(mixed, in, w.one); }) != -1 || launches([&] { return arm.fetch(mixed, in, w.one); }) != -1) bad["another K/V format: refused"].insert("one slot of two");
    ba::Slots small = slots_of({{0, 100, 5}, {1, 100, 1}}, w.chats, w.one);
    small.map[0].n_slots = 5 * (CAP / S.page_size + 2) - 1;
    refused(small, "a window of blocks too small for the rows: refused", "5 rows", true);
    if (arm.engine) {   // the engine counts a refused window by its reason, and one it cannot name as a window left behind
        const ba::Slots lone = slots_of({{0, 100, 3}}, w.chats, w.one);
        if (ba::refusal(lone, CAP, S) != ba::Refusal::kRows) bad["refusal: its reason"].insert("one slot alone");
        const ba::Slots twice = slots_of({{0, 100, 1}, {1, 100, 1}, {0, 101, 1}}, w.chats, w.one);
        if (ba::refusal(twice, CAP, S) != ba::Refusal::kRows || launches([&] { return arm.fetch(twice, in, w.one); }) != -1) bad["refusal: its reason"].insert("one slot in two places");
        if (ba::refusal(mixed, CAP, S) != ba::Refusal::kKv) bad["refusal: its reason"].insert("another K/V format");
        if (ba::refusal(small, CAP, S) != ba::Refusal::kBlocks) bad["refusal: its reason"].insert("too few blocks");
        small.map[0].n_slots += 1;
        if (ba::refusal(small, CAP, S) != ba::Refusal::kNone) bad["refusal: its reason"].insert("just enough blocks");
    }
    return bad;
}

// ---- windows an engine wrote
double timed(const std::function<void()>& f) {
    std::vector<float> us;
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event"); ck(cudaEventCreate(&b), "event");
    for (int i = 0; i < 22; ++i) {
        ck(cudaEventRecord(a, g_st), "event"); f(); ck(cudaEventRecord(b, g_st), "event");
        ck(cudaEventSynchronize(b), "event");
        float t = 0;
        ck(cudaEventElapsedTime(&t, a, b), "event");
        if (i) us.push_back(1000.f * t);
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}
struct Captured { bool ok; int layer, card; };
Captured replay(const char* path, const Arm& arm, Fails& bad) {
    FILE* f = std::fopen(path, "rb");
    int64_t h[16] = {};
    if (!f || std::fread(h, 8, 16, f) != 16 || h[0] != MAGIC || h[12] != k::kStepCount || h[1] > 8 || h[2] < 2 || h[2] > 8 || h[5] != 16) {
        std::printf("FAIL %s: not a captured window of several slots of Qwen4-35B-A3B\n", path);
        if (f) std::fclose(f);
        return {false, 0, 0};
    }
    const int R = (int) h[1], G = (int) h[2];
    CAP = h[3]; MB = h[4];
    S.n_head = h[5]; S.n_head_kv = h[6]; S.head_dim = h[7]; S.page_size = h[8]; S.idx_n_head = h[9]; S.idx_dim = h[10]; S.idx_block = h[11];
    std::vector<int64_t> gr((size_t) G * 3);   // first row, rows, blocks
    bool ok = std::fread(gr.data(), 8, gr.size(), f) == gr.size();
    auto dev = [&](size_t n) { std::vector<char> v(n); ok = ok && std::fread(v.data(), 1, n, f) == n; char* d = room<char>(n); put(d, v); return d; };
    auto host = [&](size_t n) { char* p = pinned<char>(n); ok = ok && std::fread(p, 1, n, f) == n; return p; };
    Inputs in;
    in.steps = (const int32_t*) dev((size_t) R * k::kStepCount * 4);
    in.qidx = (const float*) dev(R * iq() * 4);
    in.qcur = (const float*) dev(R * hq() * 4);
    const float* engine = (const float*) dev(R * hq() * 4);
    std::vector<Chat> chats;
    Window win;
    std::vector<int> most;
    for (int i = 0; i < G; ++i) {
        Chat c;
        c.blocks = gr[3 * i + 2];
        c.dead = (const float*) dev((size_t) S.idx_dim * 4);
        c.pooled = (const float*) dev((size_t) (c.blocks * S.idx_dim) * 4);
        const size_t q = c.blocks * cells() * S.head_dim, g = c.blocks * cells() * groups();
        c.host.k_q = (int8_t*) host(q); c.host.v_q = (int8_t*) host(q); c.host.k_scale = (uint16_t*) host(g * 2); c.host.v_scale = (uint16_t*) host(g * 2);
        chats.push_back(c);
        win.push_back({i, 0, (int) gr[3 * i + 1]});
        most.push_back((int) gr[3 * i + 1]);
    }
    ok = ok && std::fgetc(f) == EOF;
    std::fclose(f);
    std::printf("%s: card %d, layer %d, rows@cells", path, (int) h[14], (int) h[13]);
    for (int i = 0; i < G; ++i) std::printf(" %d@%lld", most[i], (long long) (chats[i].blocks * S.page_size));
    std::printf("\n");
    if (!ok) { std::printf("FAIL the file is cut short or too long\n"); free_all(); return {false, 0, 0}; }
    Side now = make_side(chats.size()), one = make_side(chats.size());
    for (bool tight : {false, true}) {
        empty_maps({&now, &one}, most, tight);
        for (const char* again : {"", ", blocks resident"}) {
            const std::string name = std::string(path) + (tight ? ", smallest window of blocks" : "") + again;
            compare(arm, win, chats, in, now, one, name, bad);
            if (!same(one.attn, engine, R * hq())) bad["attention: the engine's own output"].insert(name);
        }
    }
    empty_maps({&now, &one}, most, false);
    const ba::Slots wn = slots_of(win, chats, now), wo = slots_of(win, chats, one);
    today(wn, in, now); arm.scores(wo, in, one); k::qsa_block_topk(one.scores, in.steps, R, MB, CAP, S, one.sel, g_st);
    const bool took = arm.fetch(wo, in, one) && arm.attend(wo, in, one);
    if (took) {
        const double t = timed([&] { today(wn, in, now); });
        const double o = timed([&] { arm.scores(wo, in, one); k::qsa_block_topk(one.scores, in.steps, R, MB, CAP, S, one.sel, g_st); arm.fetch(wo, in, one); arm.attend(wo, in, one); });
        std::printf("  us a layer, blocks resident: %.0f today, %.0f in one launch each\n", t, o);
    }
    ck(cudaStreamSynchronize(g_st), "sync");
    free_all();
    return {true, (int) h[13], (int) h[14]};
}

int say(const Fails& f) {
    for (const auto& [what, where] : f) {
        std::printf("FAIL %s:", what.c_str());
        for (const std::string& w : where) std::printf(" [%s]", w.c_str());
        std::printf("\n");
    }
    return (int) f.size();
}

}  // namespace

int main(int argc, char** argv) {
    cudaDeviceProp prop;
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd <= 0 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 6) {
        std::printf("sm61_batch_attn_test: SKIP (no Pascal card)\n");
        return 77;
    }
    ck(cudaStreamCreate(&g_st), "stream");
    strata::geo::select(true);
    auto sw = strata::core::kernel_switches();
    sw.sm61_batch_attn = true;
    strata::core::publish_kernel_switches(sw);
    S = k::qsa_real_shapes();
    S.n_head = strata::geo::kNHead;
    CAP = k::qsa_selection_width(k::kTopkMaxCells, S);
    MB = 40000 / S.idx_block + 2;

    const Arm engine{
        [](const ba::Slots& w, const Inputs& in, Side& d) { return ba::scores(w, in.qidx, in.steps, MB, S, d.scores, g_st); },
        [](const ba::Slots& w, const Inputs& in, Side& d) { return ba::fetch(w, d.sel, in.steps, CAP, S, g_st); },
        [](const ba::Slots& w, const Inputs& in, Side& d) { return ba::attend(w, in.qcur, d.sel, in.steps, CAP, S, d.scratch, d.attn, g_st); }, true};
    std::printf("the setting is %s on this card\n", ba::on() ? "on" : "off");
    if (argc > 1) {
        Fails f;
        std::map<int, std::set<int>> layers;   // card -> its captured layers
        int broken = 0;
        for (int i = 1; i < argc; ++i) {
            const Captured c = replay(argv[i], engine, f);
            if (c.ok) layers[c.card].insert(c.layer); else ++broken;
        }
        int bad = say(f) + broken;
        for (const auto& [card, l] : layers) {
            std::printf("card %d: windows of %zu layers\n", card, l.size());
            if (l.size() < 2) { std::printf("FAIL card %d: one layer only\n", card); ++bad; }   // a card's last layer alone says little of the others
        }
        std::printf("sm61_batch_attn_test: %s (%d captured windows)\n", bad ? "FAIL" : "OK", argc - 1);
        return bad != 0;
    }
    const Fails f = run(engine);
    say(f);

    // ---- versions with one mistake, and the check that must see it
    static ba::Slots held;
    static k::KvHostPools blank;
    auto first_only = [](const ba::Slots& w) { ba::Slots x = w; for (int i = 0; i < x.n; ++i) { x.pooled[i] = w.pooled[0]; x.dead[i] = w.dead[0]; x.pools[i] = w.pools[0]; } return x; };
    synthetic();
    {   // a host copy nobody wrote
        const size_t q = (size_t) MB * cells() * S.head_dim, g = (size_t) MB * cells() * groups();
        blank.k_q = pinned<int8_t>(q); blank.v_q = pinned<int8_t>(q); blank.k_scale = pinned<uint16_t>(g); blank.v_scale = pinned<uint16_t>(g);
        std::memset(blank.k_q, 0, q); std::memset(blank.v_q, 0, q); std::memset(blank.k_scale, 0, g * 2); std::memset(blank.v_scale, 0, g * 2);
    }
    struct { const char* what; const char* check; Arm a; } mistakes[] = {
        {"never runs, and says it did", "scores: one launch", {[](auto&, auto&, Side&) { return true; }, fetch_now, attend_now}},
        {"runs today's attention row by row", "attention: two launches", {scores_now, fetch_now, attend_now}},
        {"fetches slot by slot", "fetch: two launches, none without a streamed slot", {scores_now, fetch_now, attend_now}},
        {"scores every row against the first slot's keys", "scores: the bits", {[&](const ba::Slots& w, const Inputs& in, Side& d) { return scores_now(first_only(w), in, d); }, fetch_now, attend_now}},
        {"scores a slot's first row only", "scores: the bits", {[](const ba::Slots& w, const Inputs& in, Side& d) { ba::Slots x = w; for (int i = 0; i < x.n; ++i) x.ntok[i] = 1; return scores_now(x, in, d); }, fetch_now, attend_now}},
        {"attends every row over the first slot's K/V", "attention: the bits", {scores_now, fetch_now, [&](const ba::Slots& w, const Inputs& in, Side& d) { return attend_now(first_only(w), in, d); }}},
        {"reads slot i's rows at row i", "attention: the bits", {scores_now, fetch_now, [](const ba::Slots& w, const Inputs& in, Side& d) { ba::Slots x = w; for (int i = 0; i < x.n; ++i) x.first[i] = i; return attend_now(x, in, d); }}},
        {"fetches a slot's first row only", "fetch: every chosen block resident", {scores_now, [](const ba::Slots& w, const Inputs& in, Side& d) { ba::Slots x = w; for (int i = 0; i < x.n; ++i) x.ntok[i] = 1; return fetch_now(x, in, d); }, attend_now}},
        {"fetches for the first slot only", "fetch: every chosen block resident", {scores_now, [](const ba::Slots& w, const Inputs& in, Side& d) { ba::Slots x = w; x.n = 1; return fetch_now(x, in, d); }, attend_now}},
        {"fetches a slot's rows one after another, a later one over an earlier one's blocks", "fetch: every chosen block resident",
         {scores_now, [](const ba::Slots& w, const Inputs& in, Side& d) { return each_row(w, [&](int i, int t) { fetch_rows(w, i, t, 1, in, d); }); }, attend_now}},
        {"points the table at blocks it never copied", "fetch: the blocks' bytes", {scores_now, [](const ba::Slots& w, const Inputs& in, Side& d) { ba::Slots x = w; for (int i = 0; i < x.n; ++i) x.host[i] = blank; return fetch_now(x, in, d); }, attend_now}},
        {"keeps the slots of the first window recorded", "attention: the bits",
         {scores_now, fetch_now, [](const ba::Slots& w, const Inputs& in, Side& d) { if (!held.n) held = w; ba::Slots x = w; for (int i = 0; i < w.n && i < held.n; ++i) x.pools[i] = held.pools[i]; return attend_now(x, in, d); }}},
        {"takes one slot alone", "one slot alone: refused", {scores_now, fetch_now, attend_now}},
        {"takes a window of blocks too small for the rows", "a window of blocks too small for the rows: refused", {scores_now, fetch_now, attend_now}},
    };
    int missed = 0;
    for (const auto& m : mistakes) {
        held = {};
        const Fails w = run(m.a);
        const auto it = w.find(m.check);
        std::printf("a version that %s: %s \"%s\"%s\n", m.what, it == w.end() ? "MISSED by" : "caught by", m.check,
                    it == w.end() ? "" : (" in " + std::to_string(it->second.size()) + " of its cases, e.g. [" + *it->second.begin() + "]").c_str());
        missed += it == w.end();
    }
    std::printf("sm61_batch_attn_test: %s (%zu checks failed, %d mistakes missed)\n", f.empty() && !missed ? "OK" : "FAIL", f.size(), missed);
    return f.empty() && !missed ? 0 : 1;
}
