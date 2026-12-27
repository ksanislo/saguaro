// sm61_batch_gdn: the one-launch convolution, recurrence and commit of a window of several slots against today's launches,
// bit for bit, on synthetic windows of Qwen4-35B-A3B's shape.  Exit 77 off a Pascal card.
//
// A case is a run of windows over the same eight slots, so that a slot can join, finish and come back with the state its
// last commit left.  Every call is recorded into a CUDA graph, as the engine records it, and the graph's kernel nodes are
// counted: replies would be identical too if the new path never ran.
//
// Then the same cases run on versions with one mistake each, built from today's launches; each must fail the check named
// beside it, or the test fails.
#include "saguaro_qfn/core/kernel_settings.hpp"
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/kernels/sm61_batch_gdn.hpp"
#include "saguaro_qfn/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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
namespace bg = strata::kernels::batch_gdn;

namespace {

constexpr int S = 128, HK = 16, HV = 32, C = S * (2 * HK + HV), VD = S * HV;   // Qwen4-35B-A3B
constexpr int L = 3, SLOTS = 8, ROWS = 8;                                      // layers, slots, a window's rows
constexpr size_t CONV = (size_t) S * HV * S, SF = CONV + (size_t) C * 3;       // a layer's state: recurrence, then history
constexpr float EPS = 1e-6f;

cudaStream_t g_st;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "sm61_batch_gdn_test: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
float* alloc(size_t n) {
    float* p = nullptr;
    ck(strata::mem_route::routed_cudaMalloc((void**) &p, n * 4), "malloc");
    return p;
}
void put(float* d, const std::vector<float>& v) { ck(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "copy"); }
bool same(const float* a, const float* b, size_t n) {
    std::vector<float> x(n), y(n);
    ck(cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost), "copy");
    return std::memcmp(x.data(), y.data(), n * 4) == 0;
}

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

struct Rows { int slot, n, keep; };           // a slot of a window: its rows, and how many the commit keeps
using Window = std::vector<Rows>;
struct Case { std::string name; std::vector<Window> windows; };

const std::vector<Case>& cases() {
    static const std::vector<Case> c = {
        {"eight slots, a row each", {{{0, 1, 1}, {1, 1, 1}, {2, 1, 1}, {3, 1, 1}, {4, 1, 1}, {5, 1, 1}, {6, 1, 1}, {7, 1, 1}}}},
        {"rows 5, 1, 1, 1", {{{0, 5, 5}, {1, 1, 1}, {2, 1, 1}, {3, 1, 1}}}},
        {"rows 1, 2, 1, 4, out of slot order", {{{6, 1, 1}, {2, 2, 2}, {7, 1, 1}, {0, 4, 4}}}},
        {"drafts rejected: 5 rows keep 2, 2 keep 1", {{{0, 5, 2}, {1, 2, 1}, {2, 1, 1}}, {{0, 3, 1}, {1, 2, 2}, {2, 3, 3}}}},
        {"a slot that keeps nothing", {{{3, 3, 0}, {4, 3, 3}, {5, 1, 0}}}},
        {"slots join and finish", {{{0, 2, 2}, {1, 2, 1}}, {{0, 1, 1}, {1, 2, 2}, {4, 3, 2}}, {{1, 4, 3}, {4, 2, 2}}, {{4, 1, 1}, {0, 3, 3}, {6, 3, 1}}}},
        {"two slots, 4 rows each", {{{2, 4, 4}, {5, 4, 1}}}},
    };
    return c;
}

// the arrays a window reads and writes, laid out as verify.cpp's: per layer 8 rows, per slot all layers' states
struct World {
    std::vector<float*> state;                  // [slot]
    float *qkv, *w, *gate, *beta, *z, *gamma;   // inputs, shared by both worlds
    float *h, *y;
    int32_t* keep;
};

struct Arm {   // one way to run a window's three parts; false: refused
    std::function<bool(const k::GdnGroups&, int l, World&)> conv, step;
    std::function<bool(const k::GdnGroups&, World&)> commit;
};

k::GdnGroups layer(const k::GdnGroups& g, int l) {
    k::GdnGroups r = g;
    for (int i = 0; i < g.n; ++i) r.state[i] += (size_t) l * SF;
    return r;
}
size_t qrow(int l, int r) { return (size_t) (l * ROWS + r) * C; }
size_t brow(int l, int r) { return (size_t) (l * ROWS + r) * HV; }

// today's launches: one per slot (verify.cpp's loops)
bool conv_now(const k::GdnGroups& g0, int l, World& d) {
    const k::GdnGroups g = layer(g0, l);
    for (int i = 0; i < g.n; ++i)
        k::gdn_conv_l2_multi(g.state[i] + CONV, d.qkv + qrow(l, g.first[i]), d.w + (size_t) l * C * 4, d.h + qrow(l, g.first[i]), C, 2 * HK, EPS,
                             g.ntok[i], g_st, 0, false);
    return true;
}
bool step_now(const k::GdnGroups& g0, int l, World& d) {
    const k::GdnGroups g = layer(g0, l);
    for (int i = 0; i < g.n; ++i) {
        const int f = g.first[i];
        k::gdn_step_norm_multi(g.state[i], d.h + qrow(l, f), C, d.gate + brow(l, f), d.beta + brow(l, f), d.z + (size_t) f * VD, d.gamma + l * S, EPS,
                               d.y + (size_t) (l * ROWS + f) * VD, HK, HV, g.ntok[i], nullptr, g_st, 0);
    }
    return true;
}
float* g_dummy;   // the commit's outputs nobody reads
int32_t* g_counts;   // 0, 1, 2, .. (made before anything is captured)
bool commit_now(const k::GdnGroups& g0, World& d) {
    for (int l = 0; l < L; ++l) {
        const k::GdnGroups g = layer(g0, l);
        for (int i = 0; i < g.n; ++i) {
            const int f = g.first[i], n = g.ntok[i];
            k::gdn_conv_commit(g.state[i] + CONV, d.qkv + qrow(l, f), C, g.keep[i], g_st);
            k::gdn_step_norm_multi(g.state[i], d.h + qrow(l, f), C, d.gate + brow(l, f), d.beta + brow(l, f), d.z + (size_t) f * VD, d.gamma + l * S, EPS,
                                   g_dummy, HK, HV, n, g.keep[i], g_st, n > 1 ? n : 0);
        }
    }
    return true;
}

using Fails = std::map<std::string, std::set<std::string>>;   // check -> the cases it failed in

Fails run(const Arm& arm) {
    static World now, one;
    static std::vector<std::vector<float>> st0;
    static bool made = false;
    std::mt19937 rng(1224);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rnd = [&](size_t n, float s) { std::vector<float> v(n); for (float& x : v) x = s * nd(rng); return v; };
    if (!made) {
        for (int s = 0; s < SLOTS; ++s) { st0.push_back(rnd(L * SF, 0.3f)); now.state.push_back(alloc(L * SF)); one.state.push_back(alloc(L * SF)); }
        now.qkv = alloc((size_t) L * ROWS * C); now.w = alloc((size_t) L * C * 4); now.gate = alloc((size_t) L * ROWS * HV);
        now.beta = alloc((size_t) L * ROWS * HV); now.z = alloc((size_t) ROWS * VD); now.gamma = alloc((size_t) L * S);
        ck(strata::mem_route::routed_cudaMalloc((void**) &now.keep, SLOTS * 4), "malloc");
        std::vector<float*> s = one.state; one = now; one.state = s;
        now.h = alloc((size_t) L * ROWS * C); one.h = alloc((size_t) L * ROWS * C);
        now.y = alloc((size_t) L * ROWS * VD); one.y = alloc((size_t) L * ROWS * VD);
        g_dummy = alloc((size_t) ROWS * VD);
        ck(strata::mem_route::routed_cudaMalloc((void**) &g_counts, (ROWS + 1) * 4), "malloc");
        std::vector<int32_t> n(ROWS + 1);
        for (int i = 0; i <= ROWS; ++i) n[(size_t) i] = i;
        ck(cudaMemcpy(g_counts, n.data(), n.size() * 4, cudaMemcpyHostToDevice), "copy");
        made = true;
    }
    Fails bad;
    for (const Case& c : cases()) {
        auto want = [&](bool ok, const char* what) { if (!ok) bad[what].insert(c.name); };
        for (int s = 0; s < SLOTS; ++s) { put(now.state[s], st0[s]); put(one.state[s], st0[s]); }
        for (const Window& win : c.windows) {
            put(now.qkv, rnd((size_t) L * ROWS * C, 1.f)); put(now.w, rnd((size_t) L * C * 4, 0.5f)); put(now.z, rnd((size_t) ROWS * VD, 1.f));
            std::vector<float> ga((size_t) L * ROWS * HV), be(ga.size()), gm = rnd((size_t) L * S, 0.1f);
            for (float& x : ga) x = -(0.5f + 3.f * (float) (rng() % 1000) / 1000.f);
            for (float& x : be) x = (1.f + (float) (rng() % 100)) / 100.f;
            for (float& x : gm) x += 1.f;
            put(now.gate, ga); put(now.beta, be); put(now.gamma, gm);
            for (World* d : {&now, &one}) {   // what no row writes must stay as it is
                ck(cudaMemset(d->h, 0x5a, (size_t) L * ROWS * C * 4), "memset");
                ck(cudaMemset(d->y, 0x5a, (size_t) L * ROWS * VD * 4), "memset");
            }
            k::GdnGroups gn, go;
            std::vector<int32_t> keep;
            int first = 0;
            for (const Rows& r : win) {
                const int i = gn.n++;
                gn.first[i] = first; gn.ntok[i] = r.n; gn.keep[i] = now.keep + i; gn.state[i] = now.state[r.slot];
                first += r.n;
                keep.push_back(r.keep);
            }
            go = gn;
            for (int i = 0; i < gn.n; ++i) go.state[i] = one.state[win[i].slot];
            ck(cudaMemcpy(now.keep, keep.data(), keep.size() * 4, cudaMemcpyHostToDevice), "copy");
            auto states_same = [&] { bool ok = true; for (int s = 0; s < SLOTS; ++s) ok = ok && same(now.state[s], one.state[s], L * SF); return ok; };
            for (int l = 0; l < L; ++l) {
                launches([&] { return conv_now(gn, l, now); });
                want(launches([&] { return arm.conv(go, l, one); }) == 1, "convolution: one launch");
            }
            want(same(now.h, one.h, (size_t) L * ROWS * C), "convolution: the bits");
            for (int l = 0; l < L; ++l) {
                launches([&] { return step_now(gn, l, now); });
                want(launches([&] { return arm.step(go, l, one); }) == 1, "recurrence: one launch");
            }
            want(same(now.y, one.y, (size_t) L * ROWS * VD), "recurrence: the bits");
            want(states_same(), "before the commit: every state as it was");
            launches([&] { return commit_now(gn, now); });
            want(launches([&] { return arm.commit(go, one); }) == 2, "commit: two launches for all layers and slots");
            want(states_same(), "commit: every slot's state");
        }
    }
    // one slot alone: refused, nothing launched
    k::GdnGroups g;
    g.n = 1; g.state[0] = one.state[0]; g.keep[0] = one.keep; g.first[0] = 0;
    for (int n : {1, 3, 8}) {
        g.ntok[0] = n;
        const bool ok = launches([&] { return arm.conv(g, 0, one); }) == -1 && launches([&] { return arm.step(g, 0, one); }) == -1 &&
                        launches([&] { return arm.commit(g, one); }) == -1;
        if (!ok) bad["one slot alone: refused"].insert(std::to_string(n) + " rows");
    }
    return bad;
}

}  // namespace

int main() {
    cudaDeviceProp prop;
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd <= 0 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 6) {
        std::printf("sm61_batch_gdn_test: SKIP (no Pascal card)\n");
        return 77;
    }
    ck(cudaStreamCreate(&g_st), "stream");
    auto sw = strata::core::kernel_switches();
    sw.sm61_batch_gdn = true;
    strata::core::publish_kernel_switches(sw);

    const Arm engine{
        [](const k::GdnGroups& g, int l, World& d) { return bg::conv(layer(g, l), (int64_t) CONV, d.qkv + qrow(l, 0), d.w + (size_t) l * C * 4, d.h + qrow(l, 0), C, 2 * HK, EPS, g_st); },
        [](const k::GdnGroups& g, int l, World& d) { return bg::step(layer(g, l), d.h + qrow(l, 0), C, d.gate + brow(l, 0), d.beta + brow(l, 0), d.z, d.gamma + l * S, EPS, d.y + (size_t) l * ROWS * VD, HK, HV, g_st); },
        [](const k::GdnGroups& g, World& d) { return bg::commit(g, (int64_t) SF, (int64_t) CONV, d.qkv, (int64_t) ROWS * C, d.h, (int64_t) ROWS * C, d.gate, d.beta, (int64_t) ROWS * HV, C, HK, HV, L, g_st); }};
    std::printf("the setting is %s on this card\n", bg::on() ? "on" : "off");
    const Fails f = run(engine);
    for (const auto& [what, where] : f) {
        std::printf("FAIL %s:", what.c_str());
        for (const std::string& w : where) std::printf(" [%s]", w.c_str());
        std::printf("\n");
    }

    // ---- versions with one mistake, and the check that must see it
    static k::GdnGroups held;
    struct { const char* what; const char* check; Arm a; } mistakes[] = {
        {"never runs, and says it did", "convolution: one launch",
         {[](auto&, int, World&) { return true; }, step_now, commit_now}},
        {"runs today's launches slot by slot", "recurrence: one launch", {conv_now, step_now, commit_now}},
        {"reads slot i's rows at row i", "recurrence: the bits",
         {conv_now, [](const k::GdnGroups& g, int l, World& d) { k::GdnGroups x = g; for (int i = 0; i < x.n; ++i) x.first[i] = i; return step_now(x, l, d); }, commit_now}},
        {"reads the first slot's history for every slot", "convolution: the bits",
         {[](const k::GdnGroups& g, int l, World& d) { k::GdnGroups x = g; for (int i = 0; i < x.n; ++i) x.state[i] = g.state[0]; return conv_now(x, l, d); }, step_now, commit_now}},
        {"gives every slot the first slot's row count", "recurrence: the bits",
         {conv_now, [](const k::GdnGroups& g, int l, World& d) { k::GdnGroups x = g; for (int i = 0; i < x.n; ++i) x.ntok[i] = std::min(g.ntok[0], ROWS - g.first[i]); return step_now(x, l, d); }, commit_now}},
        {"advances the states in the step", "before the commit: every state as it was",
         {conv_now, [](const k::GdnGroups& g, int l, World& d) { step_now(g, l, d); if (l == L - 1) commit_now(g, d); return true; }, [](auto&, World&) { return true; }}},
        {"commits every row, the rejected ones too", "commit: every slot's state",
         {conv_now, step_now, [](const k::GdnGroups& g, World& d) {
              k::GdnGroups x = g; for (int i = 0; i < x.n; ++i) x.keep[i] = g_counts + g.ntok[i];
              return commit_now(x, d); }}},
        {"commits every slot with the first slot's count", "commit: every slot's state",
         {conv_now, step_now, [](const k::GdnGroups& g, World& d) { k::GdnGroups x = g; for (int i = 0; i < x.n; ++i) x.keep[i] = g.keep[0]; return commit_now(x, d); }}},
        {"commits the first layer only", "commit: every slot's state",
         {conv_now, step_now, [](const k::GdnGroups& g, World& d) {
              for (int i = 0; i < g.n; ++i) { const int fr = g.first[i], n = g.ntok[i]; k::gdn_conv_commit(g.state[i] + CONV, d.qkv + qrow(0, fr), C, g.keep[i], g_st);
                  k::gdn_step_norm_multi(g.state[i], d.h + qrow(0, fr), C, d.gate + brow(0, fr), d.beta + brow(0, fr), d.z + (size_t) fr * VD, d.gamma, EPS, g_dummy, HK, HV, n, g.keep[i], g_st, n > 1 ? n : 0); }
              return true; }}},
        {"leaves the convolution's histories where they were", "commit: every slot's state",
         {conv_now, step_now, [](const k::GdnGroups& g, World& d) {
              for (int l = 0; l < L; ++l) { const k::GdnGroups x = layer(g, l); for (int i = 0; i < g.n; ++i) { const int fr = g.first[i], n = g.ntok[i];
                  k::gdn_step_norm_multi(x.state[i], d.h + qrow(l, fr), C, d.gate + brow(l, fr), d.beta + brow(l, fr), d.z + (size_t) fr * VD, d.gamma + l * S, EPS, g_dummy, HK, HV, n, g.keep[i], g_st, n > 1 ? n : 0); } }
              return true; }}},
        {"keeps the slots of the first window recorded", "commit: every slot's state",
         {conv_now, step_now, [](const k::GdnGroups& g, World& d) {
              if (held.n == 0) held = g;
              k::GdnGroups x = g; for (int i = 0; i < g.n && i < held.n; ++i) x.state[i] = held.state[i];
              return commit_now(x, d); }}},
        {"takes one slot alone", "one slot alone: refused", {conv_now, step_now, commit_now}},
    };
    int missed = 0;
    for (const auto& m : mistakes) {
        held = {};
        const Fails w = run(m.a);
        const auto it = w.find(m.check);
        std::printf("a version that %s: %s", m.what, it == w.end() ? "MISSED by" : "caught by");
        std::printf(" \"%s\"%s\n", m.check, it == w.end() ? "" : (" in " + std::to_string(it->second.size()) + " of its cases, e.g. [" + *it->second.begin() + "]").c_str());
        missed += it == w.end();
    }
    std::printf("sm61_batch_gdn_test: %s (%zu checks failed, %d mistakes missed)\n", f.empty() && !missed ? "OK" : "FAIL", f.size(), missed);
    return f.empty() && !missed ? 0 : 1;
}
