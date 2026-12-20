// models/glimmer/glm_mem.hpp - the Model's backend memory: the few calls the Model makes to move
// weights and workspace into the kernels' pointer space (GL1.1).  One API, one implementation per build
// (the family's kernel pattern): glm_mem_cpu.cpp (host memory, plain copies) or glm_mem.cu
// (the CUDA runtime; hipcc through the compat header).  The conversations' state parts are NOT allocated
// here - the runtime owns them (ARCH 3 / 5.5); this is the Model's own weights and step workspace only.
#pragma once

#include <cstddef>

namespace glimmer::model {

/// True when the kernels read device memory (a CUDA / HIP build); false on the CPU backend.
bool device_backend();

/// Device memory (host memory on the CPU backend).  Throws std::runtime_error on a refusal.
void* dev_alloc(size_t bytes);
void dev_free(void* p);
void dev_zero(void* p, size_t bytes);
/// Host -> device, device -> host, device -> device; synchronous.
void h2d(void* dst, const void* src, size_t bytes);
void d2h(void* dst, const void* src, size_t bytes);
void d2d(void* dst, const void* src, size_t bytes);
/// `rows` rows of `width` bytes, device -> device, at the two pitches (the taps' gather).
void d2d_2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t rows);
/// Pinned host memory the device kernels may also read (the positions the attention kernels take on
/// both sides; UVA on CUDA / HIP).  Plain host memory on the CPU backend.
void* pinned_alloc(size_t bytes);
void pinned_free(void* p);
/// Waits for the device's queued work (a no-op on the CPU backend).
void sync();

}  // namespace glimmer::model
