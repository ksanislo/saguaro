#pragma once
// ROCm maps a chunk through a call that neither waits for the page tables nor flushes the card's translations: a
// shader launched within about 1 ms of hipMemSetAccess found "not mapped" and faulted (RX 9070 XT, ROCm 7.1; a device
// sync does not help).  Unmapping host memory of the runtime's own pool goes through the driver's other path, which
// flushes and waits.  Call it after every grant, before the card's first use of the range.
#include <hip/hip_runtime.h>

#if defined(__linux__)
#include <dlfcn.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <vector>
#endif

namespace saguaro::mem {
#if defined(__linux__)
// What hipHostMalloc and hipHostFree do below HIP, without HIP's wait for every stream: a decode window launched
// ahead waits for the very thread that would stand in that wait.  (dlsym: libamdhip64 brings the library.)
struct HsaPool {
#define SAGUARO_HSA(f) decltype(&::f) f = (decltype(&::f)) dlsym(RTLD_DEFAULT, #f)
    SAGUARO_HSA(hsa_iterate_agents);
    SAGUARO_HSA(hsa_agent_get_info);
    SAGUARO_HSA(hsa_amd_agent_iterate_memory_pools);
    SAGUARO_HSA(hsa_amd_memory_pool_get_info);
    SAGUARO_HSA(hsa_amd_memory_pool_allocate);
    SAGUARO_HSA(hsa_amd_memory_pool_free);
    SAGUARO_HSA(hsa_amd_agents_allow_access);
#undef SAGUARO_HSA
    std::vector<hsa_agent_t> gpus;
    hsa_amd_memory_pool_t pool{};
    bool ok = false;

    HsaPool() {
        if (!hsa_iterate_agents || !hsa_agent_get_info || !hsa_amd_agent_iterate_memory_pools || !hsa_amd_memory_pool_get_info ||
            !hsa_amd_memory_pool_allocate || !hsa_amd_memory_pool_free || !hsa_amd_agents_allow_access)
            return;
        (void) hsa_iterate_agents(
            [](hsa_agent_t a, void* self) {
                HsaPool& me = *(HsaPool*) self;
                hsa_device_type_t t{};
                if (me.hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
                if (t == HSA_DEVICE_TYPE_GPU) me.gpus.push_back(a);
                if (t == HSA_DEVICE_TYPE_CPU && !me.ok)
                    (void) me.hsa_amd_agent_iterate_memory_pools(
                        a,
                        [](hsa_amd_memory_pool_t p, void* s) {
                            HsaPool& m = *(HsaPool*) s;
                            hsa_amd_segment_t seg{};
                            bool may = false;
                            if (!m.ok &&
                                m.hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) == HSA_STATUS_SUCCESS &&
                                seg == HSA_AMD_SEGMENT_GLOBAL &&
                                m.hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &may) == HSA_STATUS_SUCCESS && may)
                                m.pool = p, m.ok = true;
                            return HSA_STATUS_SUCCESS;
                        },
                        self);
                return HSA_STATUS_SUCCESS;
            },
            this);
        ok = ok && !gpus.empty();
    }
    bool settle() const {
        void* p = nullptr;
        if (hsa_amd_memory_pool_allocate(pool, 4096, 0, &p) != HSA_STATUS_SUCCESS) return false;
        const bool mapped = hsa_amd_agents_allow_access((uint32_t) gpus.size(), gpus.data(), nullptr, p) == HSA_STATUS_SUCCESS;
        return hsa_amd_memory_pool_free(p) == HSA_STATUS_SUCCESS && mapped;
    }
};
#endif

inline hipError_t hip_settle_maps(int dev) {
    hipError_t e = hipSetDevice(dev);   // (it starts the runtime where nothing has)
    if (e != hipSuccess) return e;
#if defined(__linux__)
    static const HsaPool hsa;
    if (hsa.ok) return hsa.settle() ? hipSuccess : hipErrorUnknown;
#endif
    void* p = nullptr;
    e = hipHostMalloc(&p, 4096, 0);
    return e == hipSuccess ? hipHostFree(p) : e;
}
}  // namespace saguaro::mem
