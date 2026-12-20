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
    ck(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, nullptr), "copy2d");
}
void sync() { ck(cudaDeviceSynchronize(), "sync"); }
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
Buf upload(const void* host, size_t bytes) { return Buf::borrow(host, bytes); }
#endif

void Buf::grow(size_t bytes) {
    if (bytes <= n_ && own_) return;
    Buf nb(bytes);
    if (p_ && n_) d2d(nb.get(), p_, n_ < bytes ? n_ : bytes);
    *this = std::move(nb);
}

}  // namespace nemochonk::model::dev
