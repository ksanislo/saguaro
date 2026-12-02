// src/ling/ling_vmm.hpp - the driver's virtual-memory calls, taken from the runtime (no link to libcuda), as
// src/core/glm_multi.cu does for GLM's elastic contexts: reserve a context-wide address range for nothing, then
// back it with physical granules as the conversation grows (the growable KV reservation and the give-way expert
// pool of ling_model.cu).  CUDA only: under MAYA_USE_HIP every call reports "unavailable" and the engine keeps the
// static cudaMalloc caches it always had (the same state GLM's SAGUARO_GLM_ELASTIC is in on AMD).
#pragma once

#include <cstdint>
#include <cstddef>

#if !defined(MAYA_USE_HIP)
#include <cuda.h>
#include <cuda_runtime.h>
#endif

namespace ling::vmm {

#if !defined(MAYA_USE_HIP)

struct Api {
    decltype(&::cuMemAddressReserve) reserve = nullptr;
    decltype(&::cuMemAddressFree) addr_free = nullptr;
    decltype(&::cuMemCreate) create = nullptr;
    decltype(&::cuMemRelease) release = nullptr;
    decltype(&::cuMemMap) map = nullptr;
    decltype(&::cuMemUnmap) unmap = nullptr;
    decltype(&::cuMemSetAccess) access = nullptr;
    decltype(&::cuMemGetAllocationGranularity) granularity = nullptr;
    decltype(&::cuDeviceGetAttribute) attribute = nullptr;
    bool ok = false;
};

inline const Api& api() {
    static const Api v = [] {
        Api r;
        const auto get = [](const char* name, void** fn) {
            cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
            return cudaGetDriverEntryPointByVersion(name, fn, 12000, cudaEnableDefault, &q) == cudaSuccess &&
                   q == cudaDriverEntryPointSuccess && *fn != nullptr;
#else
            return cudaGetDriverEntryPoint(name, fn, cudaEnableDefault, &q) == cudaSuccess &&
                   q == cudaDriverEntryPointSuccess && *fn != nullptr;
#endif
        };
        r.ok = get("cuMemAddressReserve", (void**) &r.reserve) && get("cuMemAddressFree", (void**) &r.addr_free) &&
               get("cuMemCreate", (void**) &r.create) && get("cuMemRelease", (void**) &r.release) &&
               get("cuMemMap", (void**) &r.map) && get("cuMemUnmap", (void**) &r.unmap) &&
               get("cuMemSetAccess", (void**) &r.access) &&
               get("cuMemGetAllocationGranularity", (void**) &r.granularity) &&
               get("cuDeviceGetAttribute", (void**) &r.attribute);
        return r;
    }();
    return v;
}

inline CUmemAllocationProp prop(int dev) {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = dev;
    return p;
}

/// The recommended granule of this card, 0 when the card or the driver has no virtual memory management.
inline size_t granule(int dev) {
    const Api& v = api();
    int sup = 0;
    if (!v.ok || v.attribute(&sup, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS ||
        !sup)
        return 0;
    const CUmemAllocationProp p = prop(dev);
    size_t gr = 0;
    if (v.granularity(&gr, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) return 0;
    return gr;
}

inline bool available(int dev) { return granule(dev) != 0; }

inline bool reserve(uint64_t* base, size_t va, size_t gran) {
    return api().reserve((CUdeviceptr*) base, va, gran, 0, 0) == CUDA_SUCCESS;
}
inline void addr_free(uint64_t base, size_t va) { api().addr_free((CUdeviceptr) base, va); }

/// One physical granule-sized chunk of `dev`; the handle is 0 when the driver has nothing to give.  The chunk is
/// HELD unmapped: every chunk a grow needs is taken before any of it is mapped (strata's vmm_grow.hpp order - a
/// granule at a time make/map/refill proved only that ONE granule fits while the card promised more than it had).
inline bool make(int dev, size_t bytes, uint64_t* h) {
    *h = 0;
    const CUmemAllocationProp p = prop(dev);
    CUmemGenericAllocationHandle hd = 0;
    if (api().create(&hd, bytes, &p, 0) != CUDA_SUCCESS) return false;
    *h = (uint64_t) hd;
    return true;
}
inline void release(uint64_t h) {
    if (h != 0) api().release((CUmemGenericAllocationHandle) h);
}

/// Map a held chunk at base+off and make it readable by `dev`; on any failure the mapping is undone and false
/// returned (the chunk itself stays in the caller's hand to release).
inline bool back(int dev, uint64_t base, size_t off, size_t bytes, uint64_t h) {
    const Api& v = api();
    if (v.map((CUdeviceptr) (base + off), bytes, 0, (CUmemGenericAllocationHandle) h, 0) != CUDA_SUCCESS) return false;
    CUmemAccessDesc ad{};
    ad.location = prop(dev).location;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (v.access((CUdeviceptr) (base + off), bytes, &ad, 1) != CUDA_SUCCESS) {
        v.unmap((CUdeviceptr) (base + off), bytes);
        return false;
    }
    return true;
}
inline void unback(uint64_t base, size_t off, size_t bytes) { api().unmap((CUdeviceptr) (base + off), bytes); }

#else  // MAYA_USE_HIP: no VMM here (the engine keeps its static allocations)

// granule() returning 0 is the gate (ling_model.cu's elastic gate reads it), so nothing on the HIP path ever
// reaches these; they exist because ling_model.cu calls them unconditionally and CMake builds saguaro-ling
// from it on HIP too - without the stubs the HIP compile breaks on the call sites, not on the gate.
inline size_t granule(int) { return 0; }
inline bool available(int) { return false; }
inline bool reserve(uint64_t*, size_t, size_t) { return false; }
inline void addr_free(uint64_t, size_t) {}
inline bool make(int, size_t, uint64_t*) { return false; }
inline void release(uint64_t) {}
inline bool back(int, uint64_t, size_t, size_t, uint64_t) { return false; }
inline void unback(uint64_t, size_t, size_t) {}

#endif

}  // namespace ling::vmm
