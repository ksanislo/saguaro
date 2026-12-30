// mm3_pool.hpp - the resident region's slot tables (Layer::res_ids / res_slot) as pure host logic: the give-way's
// removal (the top survivor's entry takes the gone slot, the region stays contiguous - the caller moves its bytes)
// and the take-back's append (the expert takes the region's next slot).  No GPU header: the shared residency's
// Mover rides on these, and a CPU test pins them (mm3_spec_test's give-way and take-back).
#pragma once

#include <cstddef>
#include <vector>

namespace mm3 {

/// Expert e takes the region's next slot: false when it already stands or the region is full (`cap` slots).
inline bool res_take_slot(std::vector<int>& res_ids, std::vector<int>& res_slot, int e, size_t cap) {
    if (e < 0 || (size_t) e >= res_slot.size() || res_slot[(size_t) e] >= 0) return false;
    if (res_ids.size() >= cap) return false;
    res_slot[(size_t) e] = (int) res_ids.size();
    res_ids.push_back(e);
    return true;
}

/// Expert e leaves: false when it does not stand or the layer keeps its `keep` (the give-way's floor - a layer
/// keeps a quarter of its load's experts, or one under host_kv).  The top survivor's entry takes the gone slot.
inline bool res_drop_slot(std::vector<int>& res_ids, std::vector<int>& res_slot, int e, size_t keep) {
    if (e < 0 || (size_t) e >= res_slot.size()) return false;
    const int s = res_slot[(size_t) e];
    if (s < 0 || res_ids.size() <= keep) return false;
    const int top = (int) res_ids.size() - 1;
    if (s != top) {
        const int te = res_ids[(size_t) top];
        res_ids[(size_t) s] = te;
        res_slot[(size_t) te] = s;
    }
    res_ids.pop_back();
    res_slot[(size_t) e] = -1;
    return true;
}

}  // namespace mm3