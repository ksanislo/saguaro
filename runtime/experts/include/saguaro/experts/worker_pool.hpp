// runtime/experts/include/saguaro/experts/worker_pool.hpp - the CPU workers and the file-read queue, moved here
// once (ds4-tiers-145 step 2, map 2.2: from src/ds4/ds4_pool.hpp - the engine's own copy is gone).  What made the
// old engine fast and the shared part lacked is here now: NUMA-pinned worker threads (Pool's `cpus`), spin-then-
// sleep idle (Pool's `spin_us`), and the one 64-bit ticket (generation << 32 | next index) claimed by CAS, so a
// worker that wakes late for an older batch can never take a job of the current one (ds4_pool.hpp:3-6's design -
// the same one saguaro/experts/work_queue.hpp's claim carries, with the threads and the parking around it).
//  - Pool: run(n, fn) runs fn(0..n-1) on the workers and the caller and returns when every job is done; the
//    design is glmfast::Workers' (src/core/glm_fast_state.hpp).  start()/help()/wait() split it for two pools -
//    one a NUMA node - run at once: start both, help one, wait for both.
//  - IoQueue: file reads on threads of their own, in the order they were pushed, the pusher never waiting.  The
//    job's kinds are the queue's (a device copy, a memory copy, a file read); the file read itself is the
//    caller's (ReadFn: its own handles, its O_DIRECT rules, its page-cache check - the DeepSeek engine's are
//    src/ds4/ds4_os.hpp's), and so is dropping a shared range from the page cache at its last count (AdviseFn).
//    The bytes of a file job land at dst + (off % kAlign) either way - the caller's dst is the aligned buffer.
//  - compact_rows: (DS4_FLOW_DOWN_PART) rows [0, rows) of a matrix `pitch` bytes a row: each row's bytes
//    [off, off + len) moved to the front of the same buffer, side by side (row r to r len).
// Host code only (no GPU runtime): the device copy is the caller's function pointer (Job::dcopy), so this header
// needs no GPU runtime either.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif !defined(__APPLE__)   // (macOS binds no thread to a core: pin_thread does nothing there)
#include <pthread.h>
#include <sched.h>
#endif

namespace saguaro::experts {

inline void cpu_relax() {
#if defined(_MSC_VER)
    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

class Pool {
public:
    explicit Pool(int n, const std::vector<int>& cpus = {}, int spin_us = 200) : spin_us_(spin_us) {
        for (int i = 0; i < n; ++i) {
            th_.emplace_back([this] { loop(); });
            if (!cpus.empty()) pin_thread(th_.back(), cpus[(size_t) i % cpus.size()]);
        }
    }
    ~Pool() {
        quit_.store(true);
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return (int) th_.size() + 1; }

    /// One batch at a time: the pool holds one batch's state (fn_, n_, done_), so a second thread's run() waits for the
    /// first's to end (upstream #1421: two threads in run() at once mixed their batches).  Uncontended: one lock.
    void run(int n, const std::function<void(int)>& fn) {
        std::unique_lock<std::mutex> lk(call_mu_, std::try_to_lock);
        if (!lk.owns_lock()) {
            if (!shared_said_.exchange(true))
                std::fprintf(stderr, "saguaro: two threads ran one CPU worker pool at once: the second waits for "
                                     "the first\n");
            lk.lock();
        }
        start(n, fn);
        help();
        wait();
    }
    /// The batch goes to the workers; the caller may help() and must wait() before fn goes out of scope.  (Two pools
    /// - one a NUMA node - run at once this way: start both, help one, wait for both.)
    void start(int n, const std::function<void(int)>& fn) {
        n_ = n;
        if (n <= 0) return;
        const uint64_t g = (gen_.load(std::memory_order_relaxed) + 1) & 0xffffffffu;
        ticket_.store((g << 32) | 0x7fffffffu, std::memory_order_seq_cst);
        fn_ = &fn;
        total_.store(n, std::memory_order_release);
        done_.store(0, std::memory_order_relaxed);
        ticket_.store(g << 32, std::memory_order_release);
        gen_.store(g, std::memory_order_release);
        // (store -> load: without the fence x86 may read sleeping_ before gen_ is visible, and a worker going to sleep
        // at that instant - its fetch_add, then gen_ - misses both the generation and the notify)
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
    }
    void help() {
        if (n_ > 0) work(gen_.load(std::memory_order_acquire));
    }
    void wait() {
        if (n_ <= 0) return;
        while (done_.load(std::memory_order_acquire) < n_) cpu_relax();
        n_ = 0;
    }

private:
    /// The worker on core `cpu` (ds4_os.hpp's pin_thread, here once: the thread's own handle).
    static void pin_thread(std::thread& t, int cpu) {
#if defined(_WIN32)
        if (cpu >= 0 && cpu < 64) SetThreadAffinityMask((HANDLE) t.native_handle(), (DWORD_PTR) 1 << cpu);
#elif !defined(__APPLE__)   // (macOS binds no thread to a core, as src/kernels/cpu/pool.cpp's does not either)
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        pthread_setaffinity_np(t.native_handle(), sizeof(set), &set);
#else
        (void) t;
        (void) cpu;
#endif
    }
    void work(uint64_t g) {
        for (;;) {
            uint64_t t = ticket_.load(std::memory_order_acquire);
            if ((t >> 32) != g) return;
            const int n = total_.load(std::memory_order_acquire);
            if ((int) (t & 0xffffffffu) >= n) return;
            if (!ticket_.compare_exchange_weak(t, t + 1, std::memory_order_acq_rel)) continue;
            (*fn_)((int) (t & 0xffffffffu));
            done_.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    void loop() {
        uint64_t seen = 0;   // (gen_ at construction: a batch start()ed before this thread first ran is still new)
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t g;
            unsigned spin = 0;   // (the clock read every 256 spins only: the loop itself is a few ns, the vDSO
            for (;;) {           //  clock_gettime it made each iteration was a third of the lane's samples)
                g = gen_.load(std::memory_order_acquire);
                if (g != seen || quit_.load(std::memory_order_relaxed)) break;
                cpu_relax();
                if ((++spin & 0xffu) == 0 &&
                    std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us_)) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.fetch_add(1);
                    cv_.wait(lk, [&] { return gen_.load() != seen || quit_.load(); });
                    sleeping_.fetch_sub(1);
                }
            }
            if (quit_.load()) return;
            seen = g;
            work(g);
        }
    }

    std::vector<std::thread> th_;
    int spin_us_;
    int n_ = 0;   // the current batch's size (the caller's side)
    const std::function<void(int)>* fn_ = nullptr;
    alignas(64) std::atomic<uint64_t> ticket_{0};
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int> total_{0};
    alignas(64) std::atomic<int> done_{0};
    std::atomic<int> sleeping_{0};
    std::atomic<bool> quit_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    std::mutex call_mu_;                     // run()'s callers, one at a time
    std::atomic<bool> shared_said_{false};   // (its log line once)
};

/// (DS4_FLOW_DOWN_PART) rows [0, rows) of a matrix `pitch` bytes a row: each row's bytes [off, off + len) moved to the
/// front of the same buffer, side by side (row r to r len).  In place: row r's target ends at (r + 1) len, never past
/// row r + 1's bytes ((r + 1) pitch + off, len <= pitch), and memmove takes a row's overlap with itself
inline void compact_rows(uint8_t* base, size_t rows, size_t pitch, size_t off, size_t len) {
    for (size_t r = 0; r < rows; ++r) std::memmove(base + r * len, base + r * pitch + off, len);
}

/// File reads on threads of their own, in the order they were pushed, the pusher never waiting: the prompt path's
/// streamed experts (each part of an expert a job), unbuffered where the job has a direct descriptor and its range is
/// not all in the page cache already (the disk straight into dst, the cache neither used nor disturbed), buffered
/// otherwise or when the unbuffered read fails - the bytes land at dst + off % kAlign either way.  A job's `left` is
/// counted down when it is done (`bad` set if it failed); wait_any() sleeps until some job finished or the timeout.
class IoQueue {
public:
    /// A file handle's "no handle" (the caller's own bad-handle value: the engine's os::kBadFd is this too).
    static constexpr intptr_t kBadHandle = -1;
    /// An unbuffered read's alignment: a file job's bytes land at dst + (off % kAlign) (the caller's dst is the
    /// aligned buffer; the engine's os::kDirectAlign is this).
    static constexpr uint64_t kAlign = 4096;
    struct Job {
        intptr_t fd = kBadHandle, dfd = kBadHandle;
        uint64_t off = 0, len = 0;
        uint8_t* dst = nullptr;
        std::atomic<int>* left = nullptr;
        std::atomic<bool>* bad = nullptr;
        const uint8_t* mem = nullptr;   // non-null: a copy of len bytes from memory to dst instead of a read
        const void* map = nullptr;      // the range in the file's mapping: all in the page cache, it is read buffered
        uint8_t* keep = nullptr;        // non-null (a read): the len bytes read copied here as well
        // non-null: a copy of len bytes out of device ddev's memory to dst by dcopy (the caller's, so this header
        // needs no GPU runtime) instead of a read - DS4_FLOW_HELPER's experts out of the helper's pool
        const void* dmem = nullptr;
        int ddev = -1;
        bool (*dcopy)(int dev, void* dst, const void* src, size_t n) = nullptr;
        // non-null (a buffered read several readers share - DS4_FLOW_DOWN_SHARE): counted once read (or failed); the
        // share_n-th count drops the range from the page cache (fd, off, len) and starts the count again
        std::atomic<uint8_t>* share = nullptr;
        int share_n = 0;
        // nonzero (DS4_FLOW_DOWN_PART): once read (or copied), the bytes are crows rows cpitch apart, of which each
        // row's [coff, coff + clen) is kept - compacted to the front of where they landed (compact_rows), before
        // `left` counts
        size_t crows = 0, cpitch = 0, coff = 0, clen = 0;
    };
    /// A file job's read is the caller's: its own handles, its O_DIRECT rules, its page-cache check (the engine's:
    /// src/ds4/ds4_os.hpp's pread_direct / pread_par / resident).  `direct`: the read went past the page cache (the
    /// counter's name).  False: the read failed - the job's `bad` is set, as a failed read's is.
    using ReadFn = std::function<bool(const Job&, bool& direct)>;
    /// A shared read's last count (share_n-th) drops the range from the page cache (the engine's: os::advise).
    /// Null: nothing is dropped.
    using AdviseFn = std::function<void(intptr_t fd, uint64_t off, uint64_t len)>;

    IoQueue(int n, ReadFn read, AdviseFn advise = {}) : read_(std::move(read)), advise_(std::move(advise)) {
        for (int i = 0; i < n; ++i) th_.emplace_back([this] { loop(); });
    }
    ~IoQueue() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (std::thread& t : th_) t.join();
    }
    void push(const Job* jobs, int n) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; ++i) q_.push_back(jobs[i]);
        }
        if (n == 1) cv_.notify_one();
        else cv_.notify_all();
    }
    void wait_any(int us) {
        std::unique_lock<std::mutex> lk(done_mu_);
        const uint64_t seen = done_;
        done_cv_.wait_for(lk, std::chrono::microseconds(us), [&] { return done_ != seen; });
    }
    double busy_ms() const { return busy_us_.load(std::memory_order_relaxed) / 1000.0; }
    uint64_t direct_bytes() const { return direct_.load(std::memory_order_relaxed); }
    uint64_t buffered_bytes() const { return buffered_.load(std::memory_order_relaxed); }
    uint64_t device_bytes() const { return device_.load(std::memory_order_relaxed); }

private:
    void loop() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_.empty(); });
                if (quit_ && q_.empty()) return;
                j = q_.front();
                q_.pop_front();
            }
            const auto t0 = std::chrono::steady_clock::now();
            const uint64_t lead = j.off % kAlign;
            bool ok = false;
            if (j.dmem != nullptr) {
                ok = j.dcopy != nullptr && j.dcopy(j.ddev, j.dst, j.dmem, (size_t) j.len);
                if (ok) device_.fetch_add(j.len, std::memory_order_relaxed);
            } else if (j.mem != nullptr) {
                std::memcpy(j.dst, j.mem, (size_t) j.len);
                ok = true;
            } else {
                bool direct = false;
                ok = read_(j, direct);   // (the caller's read: the page cache's ones go buffered there, as before)
                if (ok) {
                    if (direct) direct_.fetch_add(j.len, std::memory_order_relaxed);
                    else buffered_.fetch_add(j.len, std::memory_order_relaxed);
                }
            }
            if (ok && j.keep != nullptr && j.mem == nullptr && j.dmem == nullptr)
                std::memcpy(j.keep, j.dst + lead, (size_t) j.len);
            if (ok && j.crows > 0)   // (a copy's bytes land at dst, a read's at dst + lead)
                compact_rows(j.dst + (j.mem != nullptr || j.dmem != nullptr ? 0 : lead), j.crows, j.cpitch, j.coff,
                             j.clen);
            if (j.share != nullptr && (int) j.share->fetch_add(1, std::memory_order_acq_rel) + 1 >= j.share_n) {
                j.share->store(0, std::memory_order_release);
                if (j.fd != kBadHandle && advise_) advise_(j.fd, j.off, j.len);
            }
            busy_us_.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - t0).count(),
                               std::memory_order_relaxed);
            if (!ok && j.bad != nullptr) j.bad->store(true, std::memory_order_release);
            if (j.left != nullptr) j.left->fetch_sub(1, std::memory_order_acq_rel);
            {
                std::lock_guard<std::mutex> lk(done_mu_);
                ++done_;
            }
            done_cv_.notify_all();
        }
    }
    ReadFn read_;
    AdviseFn advise_;
    std::vector<std::thread> th_;
    std::mutex mu_, done_mu_;
    std::condition_variable cv_, done_cv_;
    std::deque<Job> q_;
    uint64_t done_ = 0;
    bool quit_ = false;
    std::atomic<uint64_t> busy_us_{0}, direct_{0}, buffered_{0}, device_{0};
};

}  // namespace saguaro::experts