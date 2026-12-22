// models/nemochonk/model/nc_dev.cpp - the Model's memory seat (nc_dev.hpp): host memory in the CPU build,
// the CUDA runtime's calls under a GPU backend (the real runtime, HIP's compat header, or gpu::fake's shim).
#include "nemochonk/model/nc_dev.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if NEMOCHONK_MODEL_GPU
#include <cuda_runtime.h>
#endif

namespace nemochonk::model::dev {

#if NEMOCHONK_MODEL_GPU
namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk model ") + what + ": " + cudaGetErrorString(e));
}
}  // namespace
bool on_device() { return true; }
void* alloc(size_t bytes) {
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes), "cudaMalloc");
    ck(cudaMemset(p, 0, bytes), "cudaMemset");
    return p;
}
void release(void* p) { cudaFree(p); }
void zero(void* p, size_t bytes) {
    if (bytes) ck(cudaMemset(p, 0, bytes), "cudaMemset");
}
void h2d(void* dst, const void* src, size_t bytes) {
    if (bytes) ck(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "h2d");
}
void d2h(void* dst, const void* src, size_t bytes) {
    if (bytes) ck(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "d2h");
}
void d2d(void* dst, const void* src, size_t bytes) {
    if (bytes) ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, nullptr), "d2d");
}
void copy2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height) {
    if (!width || !height) return;
    if (height == 1 || (dpitch == width && spitch == width)) return d2d(dst, src, width * height);
#if NEMOCHONK_MODEL_FAKE   // gpu::fake has no 2-D copy: its rows one by one (the same bytes)
    for (size_t r = 0; r < height; ++r)
        d2d(static_cast<char*>(dst) + r * dpitch, static_cast<const char*>(src) + r * spitch, width);
    return;
#endif
    ck(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, nullptr), "copy2d");
}
void sync() { ck(cudaDeviceSynchronize(), "sync"); }
int device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}
void set_device(int dev) { ck(cudaSetDevice(dev), "cudaSetDevice"); }
int current_device() {
    int d = 0;
    ck(cudaGetDevice(&d), "cudaGetDevice");
    return d;
}
int ptr_device(const void* p) {
    cudaPointerAttributes a{};
    if (!p || cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return a.type == cudaMemoryTypeDevice ? a.device : -1;
}
void d2d_peer(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) {
    (void) dst_dev;
    (void) src_dev;
    // UVA: the pointers name their cards; the driver copies peer to peer where the pair has P2P
    if (bytes) ck(cudaMemcpy(dst, src, bytes, cudaMemcpyDefault), "d2d_peer");
}
void* host_pinned(size_t bytes) {
    void* p = nullptr;
    ck(cudaHostAlloc(&p, bytes ? bytes : 1, cudaHostAllocPortable), "cudaHostAlloc");
    return p;
}
void free_pinned(void* p) {
    if (p) cudaFreeHost(p);
}
void* stream_new() {
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    return s;
}
void stream_free(void* s) {
    if (s) cudaStreamDestroy((cudaStream_t) s);
}
void h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes) ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t) stream), "h2d_async");
}
void stream_sync(void* stream) { ck(cudaStreamSynchronize((cudaStream_t) stream), "cudaStreamSynchronize"); }
void mem_info(int dev, size_t* free_b, size_t* total_b) {
    OnDevice on(dev);
    *free_b = *total_b = 0;
    ck(cudaMemGetInfo(free_b, total_b), "cudaMemGetInfo");
}
Buf upload(const void* host, size_t bytes) {
    Buf b(bytes);
    h2d(b.get(), host, bytes);
    return b;
}
#else
bool on_device() { return false; }
void* alloc(size_t bytes) {
    void* p = std::calloc(1, bytes ? bytes : 1);
    if (!p) throw std::runtime_error("nemochonk model: out of host memory (" + std::to_string(bytes) + " B)");
    return p;
}
void release(void* p) { std::free(p); }
void zero(void* p, size_t bytes) {
    if (bytes) std::memset(p, 0, bytes);
}
void h2d(void* dst, const void* src, size_t bytes) {
    if (bytes) std::memmove(dst, src, bytes);
}
void d2h(void* dst, const void* src, size_t bytes) {
    if (bytes) std::memmove(dst, src, bytes);
}
void d2d(void* dst, const void* src, size_t bytes) {
    if (bytes) std::memmove(dst, src, bytes);
}
void copy2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height) {
    for (size_t r = 0; r < height; ++r)
        std::memmove(static_cast<char*>(dst) + r * dpitch, static_cast<const char*>(src) + r * spitch, width);
}
void sync() {}
int device_count() { return 1; }
void set_device(int) {}
int current_device() { return 0; }
int ptr_device(const void*) { return -1; }
void d2d_peer(void* dst, int, const void* src, int, size_t bytes) {
    if (bytes) std::memmove(dst, src, bytes);
}
void* host_pinned(size_t bytes) { return alloc(bytes); }
void free_pinned(void* p) { std::free(p); }
void* stream_new() { return nullptr; }
void stream_free(void*) {}
void h2d_async(void* dst, const void* src, size_t bytes, void*) {
    if (bytes) std::memmove(dst, src, bytes);
}
void stream_sync(void*) {}
void mem_info(int, size_t* free_b, size_t* total_b) { *free_b = *total_b = 0; }
Buf upload(const void* host, size_t bytes) { return Buf::borrow(host, bytes); }
#endif

void Buf::grow(size_t bytes) {
    if (bytes <= n_ && own_) return;
    Buf nb(bytes);
    if (p_ && n_) d2d(nb.get(), p_, n_ < bytes ? n_ : bytes);
    *this = std::move(nb);
}

}  // namespace nemochonk::model::dev
