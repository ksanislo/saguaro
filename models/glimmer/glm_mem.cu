// models/glimmer/glm_mem.cu - glm_mem.hpp on the CUDA runtime (hipcc through the compat header,
// LANGUAGE HIP): device memory, pinned host memory, synchronous copies.
#include "glimmer/glm_mem.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace glimmer::model {
namespace {

void ok(cudaError_t e, const char* what, size_t bytes = 0) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("glimmer model: ") + what + " (" + std::to_string(bytes) +
                                 " B): " + cudaGetErrorString(e));
}

}  // namespace

bool device_backend() { return true; }

void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    ok(cudaMalloc(&p, bytes > 0 ? bytes : 1), "cudaMalloc", bytes);
    return p;
}
void dev_free(void* p) {
    if (p) cudaFree(p);
}
void dev_zero(void* p, size_t bytes) {
    if (bytes) ok(cudaMemset(p, 0, bytes), "cudaMemset", bytes);
}
void h2d(void* dst, const void* src, size_t bytes) {
    if (bytes) ok(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy h2d", bytes);
}
void d2h(void* dst, const void* src, size_t bytes) {
    if (bytes) ok(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy d2h", bytes);
}
void d2d(void* dst, const void* src, size_t bytes) {
    if (bytes) ok(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice), "cudaMemcpy d2d", bytes);
}
void d2d_2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows) {
    if (width && rows)
        ok(cudaMemcpy2D(dst, dpitch, src, spitch, width, rows, cudaMemcpyDeviceToDevice), "cudaMemcpy2D d2d",
           width * rows);
}
void* pinned_alloc(size_t bytes) {
    void* p = nullptr;
    ok(cudaMallocHost(&p, bytes > 0 ? bytes : 1), "cudaMallocHost", bytes);
    return p;
}
void pinned_free(void* p) {
    if (p) cudaFreeHost(p);
}
void sync() { ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }

}  // namespace glimmer::model
