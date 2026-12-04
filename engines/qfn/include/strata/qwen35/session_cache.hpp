// src/qwen35 (include side): the q36 engine's rules for keeping conversations past their session - the RAM cache's
// "auto" budget (--conversation-cache-mib auto), the saved-conversation folder's cap from the disk it is on
// (--session-dir-gib, re-evaluated at each eviction) and the work a restore does beside the decode windows (a saved
// conversation read back on a thread of its own).  Pure host code: src/qwen35/q36_session_test.cpp runs it on a CPU.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <utility>

namespace strata::qwen35::sess {

/// --conversation-cache-mib auto, sized once the model is loaded.  `avail_mib`: MemAvailable now; `total_mib`: MemTotal;
/// `live_mib`: what the live sessions' host K/V may still grow by (the spill's pinned copies, 0 without the spill).
/// The floor (RAM a park never goes under, also what the cache gives back under pressure) is the larger of the
/// operator's --conversation-cache-min-free-mib, 4 GiB and 1/16 of the RAM; the budget is 2/3 of what is left above
/// the floor and the live growth (the rest: page cache, other processes).  251 GB box, 159 GB available, 8 sessions
/// of 128K-token growth at 16 KB a token: floor 15.7 GiB, live 16 GiB, budget ~78 GiB.
struct ParkBudget {
    int64_t mib = 0, floor_mib = 0, live_mib = 0, avail_mib = -1, total_mib = -1;
    std::string why() const {
        char b[256];
        if (avail_mib < 0)
            std::snprintf(b, sizeof b, "the host does not say its free RAM: %lld MiB", (long long) mib);
        else
            std::snprintf(b, sizeof b, "2/3 of (%lld MiB available - %lld MiB floor - %lld MiB the live conversations may "
                          "still grow by) of %lld MiB RAM", (long long) avail_mib, (long long) floor_mib, (long long) live_mib,
                          (long long) total_mib);
        return b;
    }
};
inline ParkBudget park_budget_auto(long long avail_mib, long long total_mib, int64_t min_free_mib, int64_t live_mib) {
    ParkBudget b;
    b.avail_mib = avail_mib;
    b.total_mib = total_mib;
    b.live_mib = std::max<int64_t>(0, live_mib);
    if (avail_mib < 0) {
        b.mib = 4096;
        b.floor_mib = std::max<int64_t>(min_free_mib, 4096);
        return b;
    }
    const int64_t tot = total_mib > 0 ? (int64_t) total_mib : (int64_t) avail_mib;
    b.floor_mib = std::max<int64_t>({min_free_mib, 4096, tot / 16});
    const int64_t spare = (int64_t) avail_mib - b.floor_mib - b.live_mib;
    b.mib = std::max<int64_t>(512, spare > 0 ? spare / 3 * 2 : 0);
    return b;
}

/// The saved-conversation folder's cap.  `fixed_bytes` > 0: --session-dir-gib, never above what the disk allows; 0:
/// auto.  What the disk allows: the folder's own bytes + the free space on its disk, less what is kept free - auto:
/// the larger of 16 GiB and 5 % of the disk; a set --session-dir-gib: only the smaller of 1 % and 25 GB (the user chose
/// the size; this only keeps the disk from filling).  Re-evaluated at each eviction, so space freed while running is used.
struct DirCap {
    uint64_t bytes = 0, fixed = 0, free = 0, total = 0, folder = 0, keep = 0;
    bool disk = false;
    std::string why() const {
        char b[320];
        const double G = 1e9;
        if (!disk)
            std::snprintf(b, sizeof b, "%.1f GB (%s; the disk's free space unknown)", (double) bytes / G,
                          fixed ? "--session-dir-gib" : "the default");
        else
            std::snprintf(b, sizeof b, "%.1f GB = %s%.1f GB free on disk + %.1f GB in the folder - %.1f GB kept free "
                          "(%s of %.1f GB)%s", (double) bytes / G, fixed && bytes == fixed ? "--session-dir-gib; disk: " : "",
                          (double) free / G, (double) folder / G, (double) keep / G,
                          fixed ? "1%% at most 25 GB" : "5%%, at least 16 GiB", (double) total / G,
                          fixed && bytes < fixed ? " (under --session-dir-gib)" : "");
        return b;
    }
};
inline DirCap dir_cap(uint64_t fixed_bytes, bool have_disk, uint64_t free_bytes, uint64_t total_bytes, uint64_t folder_bytes) {
    DirCap c;
    c.fixed = fixed_bytes;
    c.disk = have_disk;
    c.free = free_bytes;
    c.total = total_bytes;
    c.folder = folder_bytes;
    const uint64_t floor = 1ull << 30;
    if (!have_disk) {
        c.bytes = fixed_bytes ? fixed_bytes : 64ull << 30;
        return c;
    }
    c.keep = fixed_bytes ? std::min<uint64_t>(25000000000ull, total_bytes / 100)   // (a set size: keep only the disk from filling)
                         : std::max<uint64_t>(16ull << 30, total_bytes / 20);
    const uint64_t room = free_bytes + folder_bytes;
    const uint64_t disk = room > c.keep + floor ? room - c.keep : floor;
    c.bytes = fixed_bytes ? std::min(fixed_bytes, disk) : disk;
    return c;
}

/// Work on a thread of its own while the caller goes on (a saved conversation read back from disk while the decode
/// windows run): done() polls, get() waits for the result.
template <class T>
class Beside {
public:
    template <class F>
    explicit Beside(F f) : th_([this, f]() mutable {
        val_ = f();
        fin_.store(true, std::memory_order_release);
    }) {}
    Beside(const Beside&) = delete;
    Beside& operator=(const Beside&) = delete;
    ~Beside() {
        if (th_.joinable()) th_.join();
    }
    bool done() const { return fin_.load(std::memory_order_acquire); }
    T get() {
        if (th_.joinable()) th_.join();
        return std::move(val_);
    }

private:
    T val_{};
    std::atomic<bool> fin_{false};
    std::thread th_;   // (last: it starts once the others exist)
};

/// Run `step` (one decode window; false: nothing to run) until `job` is done; between steps that had nothing to do,
/// a short sleep.  Returns how many steps ran.
template <class T, class Step>
long long run_beside(Beside<T>& job, Step&& step) {
    long long n = 0;
    while (!job.done()) {
        if (step()) ++n;
        else std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return n;
}

}  // namespace strata::qwen35::sess
