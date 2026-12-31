#pragma once
// ROCm maps a chunk through a call that neither waits for the page tables nor flushes the card's translations: a
// shader launched within about 1 ms of hipMemSetAccess found "not mapped" and faulted (RX 9070 XT, ROCm 7.1; a device
// sync does not help).  Unmapping a page of host memory goes through the driver's other path, which flushes and waits.
// Call it after every grant, before the card's first use of the range.
#include <hip/hip_runtime.h>

#include <cstdlib>
#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace saguaro::mem {
inline hipError_t hip_settle_maps(int dev) {
#if defined(__linux__)
    // (not hipHostFree: it waits for every stream, and a decode window launched ahead waits for this very thread)
    using Lock = int (*)(void*, size_t, const void*, int, void**);
    using Unlock = int (*)(void*);
    static const Lock lock = (Lock) dlsym(RTLD_DEFAULT, "hsa_amd_memory_lock");
    static const Unlock unlock = (Unlock) dlsym(RTLD_DEFAULT, "hsa_amd_memory_unlock");
    if (lock != nullptr && unlock != nullptr) {
        void* const page = std::aligned_alloc(4096, 4096);
        void* on_card = nullptr;
        if (page == nullptr) return hipErrorOutOfMemory;
        const bool ok = lock(page, 4096, nullptr, 0, &on_card) == 0 && unlock(page) == 0;
        std::free(page);
        return ok ? hipSuccess : hipErrorUnknown;
    }
#endif
    void* p = nullptr;
    hipError_t e = hipSetDevice(dev);
    if (e == hipSuccess) e = hipHostMalloc(&p, 4096, 0);
    return e == hipSuccess ? hipHostFree(p) : e;
}
}  // namespace saguaro::mem
