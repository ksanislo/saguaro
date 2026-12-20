// models/glimmer/glm_mem_cpu.cpp - glm_mem.hpp on the CPU backend: host memory, plain copies.
#include "glimmer/glm_mem.hpp"

#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

namespace glimmer::model {

bool device_backend() { return false; }

void* dev_alloc(size_t bytes) {
    void* p = std::malloc(bytes > 0 ? bytes : 1);
    if (!p) throw std::runtime_error("glimmer model: host allocation of " + std::to_string(bytes) + " B refused");
    return p;
}
void dev_free(void* p) { std::free(p); }
void dev_zero(void* p, size_t bytes) {
    if (bytes) std::memset(p, 0, bytes);
}
void h2d(void* dst, const void* src, size_t bytes) {
    if (bytes) std::memcpy(dst, src, bytes);
}
void d2h(void* dst, const void* src, size_t bytes) {
    if (bytes) std::memcpy(dst, src, bytes);
}
void d2d(void* dst, const void* src, size_t bytes) {
    if (bytes) std::memmove(dst, src, bytes);
}
void d2d_2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows) {
    for (size_t r = 0; r < rows; ++r)
        std::memmove((char*) dst + r * dpitch, (const char*) src + r * spitch, width);
}
void* pinned_alloc(size_t bytes) { return dev_alloc(bytes); }
void pinned_free(void* p) { std::free(p); }
void sync() {}

}  // namespace glimmer::model
