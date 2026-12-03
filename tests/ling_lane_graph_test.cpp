// tests/ling_lane_graph_test.cpp - the host half of the decode layer graphs (SAGUARO_LING_DECODE_GRAPH,
// src/ling/ling_lane_graphs.hpp), no GPU: the LaneKey that names a graph (layer, this-layer GPU misses, lane
// branch, who carries the norm) is a strict weak ordering consistent with ==, so one std::map a conversation
// holds never aliases two shapes onto one graph and never splits one shape across two; and the key sequence
// decode_segment_graphed builds (src/ling/ling_model.cu) over a whole 42-layer step - the norm fusion the engine
// does (layer i's fused next_norm leaves layer i+1's norm_out of its graph) and the dense / lane split - names
// exactly one graph per layer, so a full step replays n_layers graphs and a second step adds none. The capture,
// instantiate and replay half is card work (the report's P40 list); this file checks the bookkeeping that
// decides what gets captured. No CUDA runtime symbols: the header's enqueue/clear are never called here.
#include "ling_lane_graphs.hpp"

#include <cstdio>
#include <map>
#include <set>
#include <vector>

static int g_fail = 0;
#define EXPECT(cond, msg, ...)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fail;                                                                         \
        }                                                                                       \
    } while (0)

using ling::fast::LaneKey;

namespace {

LaneKey K(int il, int kg, int lane, int nrm) { return LaneKey{il, kg, lane, nrm}; }   // (braced LaneKey{...}

std::vector<LaneKey> product(int m) {   // literals would split on their commas inside the EXPECT macro)
    std::vector<LaneKey> v;
    for (int il = 0; il < m; ++il)
        for (int lane = 0; lane < m; ++lane)
            for (int k = 0; k < m; ++k)
                for (int nrm = 0; nrm < m; ++nrm) v.push_back(K(il, k, lane, nrm));
    return v;
}

void test_ordering() {
    const LaneKey z{};
    EXPECT(z.il == 0 && z.k_gpu == 0 && z.lane == 0 && z.norm == 0, "default-constructed key is all zeros");

    // the documented precedence: layer first, then the branch, then k_gpu, then who carries the norm
    EXPECT(K(0, 0, 0, 0) < K(1, 9, 9, 9), "il dominates every other field");
    EXPECT(K(1, 9, 9, 9) < K(2, 0, 0, 0), "il dominates every other field (2)");
    EXPECT(K(1, 9, 0, 9) < K(1, 0, 1, 0), "lane beats k_gpu and norm");
    EXPECT(K(1, 0, 1, 9) < K(1, 1, 1, 0), "k_gpu beats norm");
    EXPECT(K(1, 0, 1, 0) < K(1, 0, 1, 1), "norm breaks the last tie");

    const auto v = product(3);
    for (const auto& a : v) {
        EXPECT(!(a < a), "irreflexive");
        EXPECT(a == a, "reflexive ==");
        for (const auto& b : v) {
            const bool lt = a < b, rt = b < a, eq = a == b;
            EXPECT(!(lt && rt), "asymmetric");
            EXPECT(eq == (!lt && !rt), "== agrees with < on both directions");
            for (const auto& c : v) {
                if (a < b && b < c) EXPECT(a < c, "transitive");
                if (a == b && b == c) EXPECT(a == c, "== transitive");
                if (a < b) EXPECT(!(b < a), "strict");
            }
        }
    }

    std::map<LaneKey, int> m;
    int dup = 0;
    for (const auto& k : v)
        if (!m.emplace(k, 1).second) ++dup;
    EXPECT(m.size() == v.size() && dup == 0, "map keyed on LaneKey dedups exactly the == classes");
}

// one lane decode step's worth of keys, built the way decode_segment_graphed builds them (il from l0..l1, dense
// layers as branch 0 with k_gpu 0, lane layers as branch 1 with the layer's k_gpu, the norm field from the
// engine's normed chain: layer il+1 sees normed = (il's next_norm != nullptr), which is set whenever the engine
// is not --repeatable / --lane_parity). Returns the step's keys in order.
std::vector<LaneKey> step_keys(int n_layers, int n_dense_lead, const std::vector<int>& k_gpu_of) {
    std::vector<LaneKey> keys;
    bool normed = false;
    for (int il = 0; il < n_layers; ++il) {
        const bool dense = il < n_dense_lead;
        const int kg = dense ? 0 : k_gpu_of[(size_t) il];
        keys.push_back(LaneKey{il, kg, dense ? 0 : 1, normed ? 1 : 0});
        normed = true;   // (the fused next_norm chain: every layer hands its output norm to the next, so from
                         //  layer 1 on the norm is inside the previous layer's graph - exactly the engine's rule
                         //  when repeatable and lane_parity are off)
    }
    return keys;
}

void test_step_keys() {
    // Ling-3.2-air on one card: 42 layers, 2 leading dense, the lane's k_gpu varies per layer (the pool moves
    // slots between layers but a captured step sees one value a layer).
    std::vector<int> kg(42, 3);
    for (int il = 2; il < 42; ++il) kg[(size_t) il] = (il % 5 == 0) ? 4 : (il % 3 == 0) ? 2 : 3;

    const auto keys = step_keys(42, 2, kg);
    std::set<LaneKey> seen;
    int fresh = 0;
    for (const auto& k : keys)
        if (seen.insert(k).second) ++fresh;
    EXPECT(fresh == 42, "one capture per layer: the step's 42 keys are 42 distinct shapes (got %d)", fresh);

    // the norm field: layer 0 carries its own rmsnorm (nothing fused into it), every later layer's norm was
    // fused by the layer before - and no two layers collide even sharing (lane, k_gpu, norm) triples
    EXPECT(keys[0].norm == 0, "the first layer's graph carries its own rmsnorm");
    for (int il = 1; il < 42; ++il) EXPECT(keys[(size_t) il].norm == 1, "layer %d's norm rides in layer %d's graph",
                                           il, il - 1);

    // a second step replays: every key already exists
    int newkeys = 0;
    for (const auto& k : step_keys(42, 2, kg))
        if (seen.insert(k).second) ++newkeys;
    EXPECT(newkeys == 0, "the second step replays everything: no key names a shape the first step missed");

    // dense layers key with k_gpu 0 and lane 0; a lane layer with k_gpu 0 and a dense layer never alias
    const LaneKey dense0{0, 0, 0, 0}, lane0{0, 0, 1, 0};
    EXPECT(!(dense0 == lane0) && (dense0 < lane0), "a dense layer and a k_gpu-0 lane layer never alias");

    // --repeatable / --lane_parity flips the engine's next_norm off: every layer's graph carries its own norm,
    // still one key a layer
    std::set<LaneKey> seen2;
    int fresh2 = 0;
    bool normed = false;
    for (int il = 0; il < 42; ++il) {
        const bool dense = il < 2;
        if (seen2.insert(LaneKey{il, dense ? 0 : kg[(size_t) il], dense ? 0 : 1, normed ? 1 : 0}).second) ++fresh2;
        // (repeatable: next_norm is null, so normed never turns true)
    }
    EXPECT(fresh2 == 42, "the no-fusion variant also names one graph per layer (got %d)", fresh2);

    // a layer that changes branch (lane k_gpu moves between pool passes) names a new key, so the old graph and
    // the new one never share an exec - while graphs_off clearing the map keeps them from both being live
    LaneKey before{7, 3, 1, 1}, after{7, 4, 1, 1};
    EXPECT(before < after && !(after < before) && !(before == after), "a layer's k_gpu change is a different key");
}

}  // namespace

int main() {
    test_ordering();
    test_step_keys();
    if (g_fail) {
        std::fprintf(stderr, "ling_lane_graph_test: %d FAILures\n", g_fail);
        return 1;
    }
    std::printf("ling_lane_graph_test: OK (LaneKey ordering, == consistency, map dedup, the 42-layer step's keys)\n");
    return 0;
}
