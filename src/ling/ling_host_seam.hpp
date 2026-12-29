// src/ling/ling_host_seam.hpp - the parts of the model host's seat (Options::host_state) that need no GPU; tested in
// tests/ling_unit_test.cpp.
#pragma once

#include <atomic>
#include <cstddef>
#include <string>
#include <vector>

namespace ling::seam {

// The BLAS handle's own workspace under the host, so that it allocates nothing on the way (QFN's size:
// engines/qfn/src/prefill/gemm.cu, Gemm::init).
inline constexpr size_t kBlasWorkspace = (size_t) 32 << 20;

// Why an engine with the host's state cannot start with these options (empty: it can).  The MTP block is not a
// refusal any more: its K/V and its hidden ring are the host's state parts too (ling-draft-144 step 1).
inline std::string refusal(int parallel, bool tp, bool /*mtp*/) {
    if (parallel > 1) return "host_state with parallel " + std::to_string(parallel) + ": the host's chats are host_rows";
    if (tp) return "host_state with tensor parallel: a chat's state is bound per layer split only";
    return {};
}

// Slots [had, now) filled with experts in `order`; load(e, slot) is false when the expert could not be read, and the next
// one takes the slot. The slots filled end at the return value: at most `now`, less after kBadReads failures.
inline constexpr int kBadReads = 8;
template <class Load>
int refill(int had, int now, const std::vector<int>& order, std::vector<int>& slot, std::vector<int>& owner, Load&& load) {
    owner.resize((size_t) had);
    int sl = had, bad = 0;
    for (const int e : order) {
        if (sl >= now || bad >= kBadReads) break;
        if (!load(e, sl)) {
            ++bad;
            continue;
        }
        slot[(size_t) e] = sl++;
        owner.push_back(e);
    }
    return sl;
}

// The blocks of one read through the cards' stages. A stop ends the read where the first card stands: every later card
// still does the blocks fed so far, so that all layers' states end at the same position. One block is always read.
class ReadFeed {
public:
    ReadFeed(int blocks, const std::atomic<bool>* stop, const std::atomic<bool>* yield = nullptr)
        : end_(blocks), stop_(stop), yield_(yield) {}
    // The first stage, before block `blk`: is it to be read?
    bool feed(int blk) {
        if (blk > 0 && blk < end_.load() && (set(stop_) || set(yield_))) end_.store(blk);
        return blk < end_.load();
    }
    bool over(int blk) const { return blk >= end_.load(); }   // a later stage: no such block comes
    int end() const { return end_.load(); }

private:
    std::atomic<int> end_;
    static bool set(const std::atomic<bool>* f) { return f != nullptr && f->load(std::memory_order_relaxed); }
    const std::atomic<bool>* stop_;
    const std::atomic<bool>* yield_;   // (another request came: the call ends here, the host decides who reads next)
};

}  // namespace ling::seam
