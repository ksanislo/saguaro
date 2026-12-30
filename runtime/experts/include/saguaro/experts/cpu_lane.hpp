// runtime/experts/include/saguaro/experts/cpu_lane.hpp - who computes a layer's routed experts, and how the CPU's part
// is split between its threads.  Decisions only: the kernels and the threads are the engine's.
//
// From QFN: expert_pool_dispatch_multi (engines/qfn/src/core/expert_source.cpp) for the plan, ExpertPool's row split
// and its split by NUMA node (engines/qfn/src/kernels/cpu/pool.cpp) for the rows.
#pragma once

#include "saguaro/experts/pcie_model.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

namespace saguaro::experts {

/// One routed expert and the entries (token * k + rank) that asked for it.
struct RoutedExpert {
    int32_t expert = 0;
    int32_t slot = -1;            ///< the card's slot, for a hit
    std::vector<int32_t> entries;
};

/// Every entry of the layer is in exactly one place: an expert the card has, one the card reads from RAM, one the CPU
/// computes, or `zero` (the same expert a second time within one token: a pick Turbo dropped; its row is zero).
struct LayerPlan {
    std::vector<RoutedExpert> hits, upload, cpu;
    std::vector<int32_t> zero;
};

struct LaneShare {
    PcieModel* model = nullptr;   ///< decides from measured times when it is on and has data
    int fixed_256 = 0;            ///< else this many 256ths of the misses go to the card (QFN's pcie_num)
    int max_upload = 0;           ///< the card's staging slots
};

/// `slot_of(expert)`: the card's slot or -1.  `can_upload(expert)`: its bytes are pinned.  False: an id outside
/// 0..n_expert-1, the plan is then empty.
bool plan_layer(const int32_t* ids, int64_t n_tok, int64_t k, int64_t n_expert, const std::function<int32_t(int32_t)>& slot_of,
                const std::function<bool(int32_t)>& can_upload, const LaneShare& share, LayerPlan& out);

/// The measured times of one PC's CPU lane and staging copy (ms) - the CPU / staging split's inputs, timed at the
/// load (an expert's copy from the pinned pool, the CPU lane's time for one expert and for four) and revised in
/// decode where the start-up's do not hold: `cpu1` an expert on the CPU lane, `cpu_add` each more in the same call,
/// `copy` an expert's copy into a staging slot.  `copy` 0: not measured - no split.
struct LaneCosts {
    double cpu1 = 0, cpu_add = 0, copy = 0;
    /// The CPU lane's time for c of the layer's experts (0: none of them on the lane).
    double cpu(int c) const { return c > 0 ? cpu1 + (c - 1) * cpu_add : 0.0; }
};

/// How many of the m experts the CPU lane would take go to the staging slots instead: the fewest that bring
/// max(CPU lane, copies) down by more than a tenth.  `links` 1: this card's link alone, the copies running s at a
/// time; 2: this card's and the helper's, the copies split between them - (s + 1) / 2 on this card's - and the
/// helper's hand-offs costing `handoff` ms.  0: every expert on the CPU lane (not measured, or none to stage).
inline int lane_stage(const LaneCosts& k, int m, int links = 1, double handoff = 0.0) {
    if (k.copy <= 0 || m <= 0) return 0;
    int best = 0;
    double bt = k.cpu(m);
    for (int s = 1; s <= m; ++s) {
        const double cp = links > 1 ? ((s + 1) / 2) * k.copy + handoff : s * k.copy;
        const double t = std::max(k.cpu(m - s), cp);
        if (t < bt * 0.9) {
            bt = t;
            best = s;
        }
    }
    return best;
}

/// `jobs` experts of `rows` rows each, cut into tasks for the threads of one or two NUMA nodes.  A node's threads take
/// the same share of every expert's rows (the pages with those rows are on that node), and each node's rows are cut
/// into about three tasks a thread.  Boundaries are multiples of `unit` rows (what a kernel computes together).
class RowSplit {
public:
    RowSplit(int jobs, int rows, int unit, std::vector<int> node_threads);
    int nodes() const { return (int) part_.size(); }
    int tasks(int node) const { return part_[(size_t) node].tasks; }
    /// The rows of each expert that belong to the node.
    int row_begin(int node) const { return part_[(size_t) node].r0; }
    int row_end(int node) const { return part_[(size_t) node].r1; }
    /// Calls fn(job, r0, r1) for each piece of the node's task `t`.
    template <class Fn>
    void run(int node, int t, Fn&& fn) const {
        const Part& p = part_[(size_t) node];
        const int64_t h = (p.r1 - p.r0 + unit_ - 1) / unit_;   // the node's row groups in one expert
        const int64_t all = h * jobs_;
        for (int64_t g = all * t / p.tasks, end = all * (t + 1) / p.tasks; g < end;) {
            const int64_t job = g / h, stop = std::min(end, (job + 1) * h);
            fn((int) job, p.r0 + (int) (g - job * h) * unit_, std::min(p.r1, p.r0 + (int) (stop - job * h) * unit_));
            g = stop;
        }
    }

private:
    struct Part { int r0 = 0, r1 = 0, tasks = 0; };
    int jobs_, unit_;
    std::vector<Part> part_;
};

}  // namespace saguaro::experts
