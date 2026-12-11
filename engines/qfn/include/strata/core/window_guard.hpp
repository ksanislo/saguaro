#pragma once
// A decode window's graph spins on the GPU until the serving loop answers its doorbells.  A whole-device wait
// (cudaDeviceSynchronize, a free, an unregister) made by another thread meanwhile waits for that window; when the
// loop then needs anything that thread holds (the capture lock, a host pool's gate, the driver's own lock) neither
// moves again and the engine ends 60 s later.  So: the serving thread launches windows through window_begin /
// window_end, every other thread waits for its own work (conversation_detail::narrow_sync) or, where it must have
// the whole device, inside a QuietDevice: no window is in flight there and none starts until it is gone.
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace strata::core {

constexpr int kGuardDevices = 16;
constexpr int64_t kQuietOne = (int64_t) 1 << 32;   // (state: the windows in flight below bit 32, the quiet holds above)

inline std::atomic<int64_t>& window_state(int dev) {
    static std::atomic<int64_t> s[kGuardDevices];
    return s[(unsigned) dev % kGuardDevices];
}
inline int64_t windows_in_flight(int dev) {
    return window_state(dev).load(std::memory_order_seq_cst) & (kQuietOne - 1);
}

/// The serving thread says so once, before its first window; until then nothing is held back.
inline std::atomic<const void*>& window_server() {
    static std::atomic<const void*> t{nullptr};
    return t;
}
inline const void* this_thread_tag() {
    thread_local char tag;
    return &tag;
}
inline void set_window_server() { window_server().store(this_thread_tag(), std::memory_order_release); }
inline bool off_window_server() {
    const void* p = window_server().load(std::memory_order_acquire);
    return p != nullptr && p != this_thread_tag();
}

inline int& quiet_depth(int dev) {
    thread_local int d[kGuardDevices] = {};
    return d[(unsigned) dev % kGuardDevices];
}

/// Before a window's launch.  Waits only while a QuietDevice stands, which is never with a window in flight here.
inline void window_begin(int dev) {
    std::atomic<int64_t>& s = window_state(dev);
    int64_t v = s.load(std::memory_order_seq_cst);
    for (;;) {
        if (v >= kQuietOne && quiet_depth(dev) == 0) {
            std::this_thread::yield();
            v = s.load(std::memory_order_seq_cst);
            continue;
        }
        if (s.compare_exchange_weak(v, v + 1, std::memory_order_seq_cst)) return;
    }
}
inline void window_end(int dev) { window_state(dev).fetch_sub(1, std::memory_order_seq_cst); }

/// One verifier's windows in the count: begun at most once, ended at most once.
class WindowMark {
public:
    void begin(int dev) { if (!on_.exchange(true)) { dev_ = dev; window_begin(dev); } }
    void end() { if (on_.exchange(false)) window_end(dev_); }
    ~WindowMark() { end(); }
private:
    std::atomic<bool> on_{false};
    int dev_ = 0;
};

/// The whole device for another thread: waits for the gap between two windows and keeps the next one back.  Take it
/// before any lock the serving thread can want.  Free on the serving thread and before serving starts.
class QuietDevice {
public:
    explicit QuietDevice(int dev) : dev_(dev) {
        if (!off_window_server()) return;
        on_ = true;
        if (quiet_depth(dev)++ > 0) return;
        std::atomic<int64_t>& s = window_state(dev);
        const auto t0 = std::chrono::steady_clock::now();
        int64_t v = s.load(std::memory_order_seq_cst);
        while ((v & (kQuietOne - 1)) != 0 || !s.compare_exchange_weak(v, v + kQuietOne, std::memory_order_seq_cst)) {
            if ((v & (kQuietOne - 1)) != 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) {
                // windows that overlap leave no gap: go on as before this guard, and say so
                std::fprintf(stderr, "saguaro: CUDA%d had no moment between two windows for 2 s: a whole-device wait "
                                     "goes on beside them\n", dev);
                s.fetch_add(kQuietOne, std::memory_order_seq_cst);
                return;
            }
            std::this_thread::yield();
            v = s.load(std::memory_order_seq_cst);
        }
    }
    ~QuietDevice() {
        if (on_ && --quiet_depth(dev_) == 0) window_state(dev_).fetch_sub(kQuietOne, std::memory_order_seq_cst);
    }
    QuietDevice(const QuietDevice&) = delete;
    QuietDevice& operator=(const QuietDevice&) = delete;
private:
    int dev_;
    bool on_ = false;
};

/// SAGUARO_WAIT_GUARD: 1 ends the process at a wait that breaks the rule, 0 says nothing; unset: a debug build ends,
/// a release build names each place once.
inline int wait_guard_mode() {
    static const int m = [] {
        const char* v = std::getenv("SAGUARO_WAIT_GUARD");
        if (v != nullptr && v[0] != '\0') return v[0] == '0' ? 0 : 2;
#if defined(NDEBUG)
        return 1;
#else
        return 2;
#endif
    }();
    return m;
}
inline bool wait_breaks_rule(int dev) {
    return off_window_server() && quiet_depth(dev) == 0 && windows_in_flight(dev) > 0;
}
inline void guard_device_wait(const char* what, const char* file, int line, std::atomic<bool>& said) {
    if (!off_window_server() || wait_guard_mode() == 0) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    if (!wait_breaks_rule(dev)) return;
    const bool stop = wait_guard_mode() == 2;
    if (said.exchange(true) && !stop) return;
    std::fprintf(stderr, "saguaro WAIT GUARD: %s at %s:%d on another thread than the serving one, with a window in flight "
                         "on CUDA%d\n", what, file, line, dev);
    std::fflush(stderr);
    if (stop) std::abort();
}

}  // namespace strata::core

#define SAGUARO_GUARD_WAIT(what)                                                         \
    do {                                                                                 \
        static std::atomic<bool> said_{false};                                           \
        strata::core::guard_device_wait(what, __FILE__, __LINE__, said_);                \
    } while (0)
