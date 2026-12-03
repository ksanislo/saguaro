// include/strata/core/host_copy.hpp - the threaded host memcpy the conversation snapshot copies run (X3, 12-03).
//
// Moved out of src/core/conversation_snapshot.cpp (host_copy_threaded) unchanged, so a tool can reproduce the
// park/restore host copy off the engine (bench/micro/park_copy_bench.cpp) and a CPU test can run the worker without
// a device.  CUDA-free and GPU-free on purpose: a job whose ends are not host memory never reaches this (the
// caller checks first); these threads only run std::memcpy.
#pragma once

#include "strata/core/progress.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core::conversation_detail {

struct CopyJob {
    void* dst;
    const void* src;
    size_t n;
};

/// One memcpy runs at one core's memory speed, so a bulk host copy runs its jobs on threads (X3: the 11-19
/// park-stall worker, verbatim).  Threads take whole jobs through `next`; a thread that runs out of jobs is done,
/// and the caller keeps beating (watchdog, #2049) while they run.  `wake_on_done`: the last job to land wakes the
/// caller (SAGUARO_PARK_FAST's shape); false: the caller wakes on its own 20 ms ticks.  Returns once every job has
/// been copied and every thread joined.
inline void memcpy_jobs_on_threads(const std::vector<CopyJob>& jobs, int nt, bool wake_on_done) {
    constexpr size_t kStep = (size_t) 1 << 20;   // (#2049: a beat per MiB that lands, as copy_checkpoint_beating)
    std::atomic<size_t> next{0}, done{0}, moved{0};
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> th;
    for (int t = 0; t < (wake_on_done ? std::min<int>(nt, (int) jobs.size()) : nt); ++t)
        th.emplace_back([&] {
            for (size_t i; (i = next.fetch_add(1)) < jobs.size();) {
                const CopyJob& j = jobs[i];
                for (size_t o = 0; o < j.n; o += kStep) {
                    const size_t m = std::min(kStep, j.n - o);
                    std::memcpy(static_cast<uint8_t*>(j.dst) + o, static_cast<const uint8_t*>(j.src) + o, m);
                    moved.fetch_add(m, std::memory_order_relaxed);
                }
                if (done.fetch_add(1) + 1 == jobs.size() && wake_on_done) {
                    std::lock_guard<std::mutex> g(mu);
                    cv.notify_all();
                }
            }
        });
    size_t seen = 0;
    while (done.load() < jobs.size()) {
        if (wake_on_done) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, std::chrono::milliseconds(20), [&] { return done.load() >= jobs.size(); });
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (const size_t d = moved.load(std::memory_order_relaxed); d != seen) { seen = d; core::progress_beat(); }
    }
    for (auto& x : th) x.join();
    core::progress_beat();
}

} // namespace strata::core::conversation_detail
