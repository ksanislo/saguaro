// models/nemochonk/model/nc_dev.hpp - the NemoChonk Model's memory seat (N1.1): allocation and copies in the
// pointer space the family's kernel libraries take - host memory in the CPU build (the parity tests' backend),
// device memory under CUDA / HIP (and under gpu::fake's compat shim for the state tests).  One switch,
// NEMOCHONK_MODEL_GPU, set by the family CMake seat; nothing else in the Model branches on the backend.
//
// The Model allocates here today; ARCH 3's "no allocation inside bind" arrives when the planner sizes the
// family's buffers (N1.2 / N1.3) - every allocation goes through this one seat so that move is mechanical.
#pragma once

#include <cstddef>
#include <cstdint>

namespace nemochonk::model::dev {

bool on_device();   // true under CUDA / HIP / gpu::fake: pointers below are device pointers

void* alloc(size_t bytes);   // zero-filled; throws std::runtime_error on failure
void release(void* p);
void zero(void* p, size_t bytes);
void h2d(void* dst, const void* src, size_t bytes);
void d2h(void* dst, const void* src, size_t bytes);
void d2d(void* dst, const void* src, size_t bytes);
// height rows of width bytes, rows dpitch / spitch apart (device to device)
void copy2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height);
void sync();

// An owned buffer (or a borrowed host pointer: the CPU build reads the GGUF's mapped weights in place).
class Buf {
public:
    Buf() = default;
    explicit Buf(size_t bytes) : p_(bytes ? alloc(bytes) : nullptr), n_(bytes), own_(true) {}
    static Buf borrow(const void* p, size_t bytes) {
        Buf b;
        b.p_ = const_cast<void*>(p);
        b.n_ = bytes;
        b.own_ = false;
        return b;
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Buf(Buf&& o) noexcept : p_(o.p_), n_(o.n_), own_(o.own_) { o.p_ = nullptr, o.n_ = 0, o.own_ = false; }
    Buf& operator=(Buf&& o) noexcept {
        if (this != &o) {
            reset();
            p_ = o.p_, n_ = o.n_, own_ = o.own_;
            o.p_ = nullptr, o.n_ = 0, o.own_ = false;
        }
        return *this;
    }
    ~Buf() { reset(); }
    void reset() {
        if (own_ && p_) release(p_);
        p_ = nullptr, n_ = 0, own_ = false;
    }
    // at least `bytes`, contents kept up to the old size (the elastic stores grow by this)
    void grow(size_t bytes);
    void* get() const { return p_; }
    template <class T> T* as() const { return static_cast<T*>(p_); }
    size_t size() const { return n_; }

private:
    void* p_ = nullptr;
    size_t n_ = 0;
    bool own_ = false;
};

// A host weight onto the backend: borrowed in place on the CPU build, uploaded under a GPU backend.
Buf upload(const void* host, size_t bytes);

}  // namespace nemochonk::model::dev
