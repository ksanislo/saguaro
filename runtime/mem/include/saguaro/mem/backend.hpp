// runtime/mem/backend.hpp - the device-memory backend the Ledger allocates through (p2-ledger-lib,
// ref/ARCH-saguaro.md 5.1 + 14; SPEC MEM-1).
//
// MEM-1: raw allocation calls live ONLY in the backend files (runtime/mem/src/backend_cuda.cpp for CUDA and
// HIP - one source, one hip_compat, ARCH 14 - and the Metal build's copy of it under metal_compat, ARCH 17.1);
// everywhere else goes through this interface. The CPU unit test injects a fake backend (no GPU).
#pragma once

#include <cstddef>
#include <cstdint>

namespace saguaro::mem {

enum class BackendError : uint8_t {
    ok = 0,
    invalid_argument,
    out_of_memory,
    unsupported,
    unknown,
};

const char* backend_error_name(BackendError e);

// The memory primitives the Ledger calls. Every call is synchronous; `ptr` is set only on success.
//   alloc_device   - device (VRAM) bytes on `dev`
//   free_device    - the matching free
//   alloc_host     - host bytes; pinned = the device can reach them without a copy (cudaHostAlloc /
//                    hipHostMalloc; on Metal every buffer is unified and host_alloc returns contents())
//   free_host      - the matching free (the backend knows whether the pointer was pinned or pageable)
//   register_host  - pin an EXISTING host buffer (cudaHostRegister / hipHostRegister)
//   unregister_host- the matching unpin
//   mem_get_info   - free/total bytes of `dev`; the MEM-3 approximate source on the platforms with no
//                    per-process figure (Windows WDDM, HIP on Windows), labelled approximate there
class Backend {
public:
    virtual ~Backend() = default;

    virtual BackendError alloc_device(int dev, size_t bytes, void** ptr) = 0;
    virtual BackendError free_device(void* ptr) = 0;
    virtual BackendError alloc_host(size_t bytes, bool pinned, void** ptr) = 0;
    virtual BackendError free_host(void* ptr) = 0;
    virtual BackendError register_host(void* ptr, size_t bytes) = 0;
    virtual BackendError unregister_host(void* ptr) = 0;
    virtual BackendError mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes) = 0;

    // ---- the VMM family (MANAGER RULING 12-21 Q3; DESIGN-p7-ds4: "mem/ owns VMM") ----------------
    // The virtual-memory shapes the elastic K/V pool rides on (PLAN-ds4-elastic): a VA reservation of
    // a conversation's whole context, backed granule at a time as it writes.  ADDITIVE - every default
    // refuses with BackendError::unsupported, so a backend without virtual memory (the Metal build,
    // gfx906, the DS4 route's rejecting observer, the CPU fakes that do not opt in) is unchanged and
    // compiles exactly as before.  CudaBackend implements them (runtime/mem/src/backend_cuda.cpp): the
    // driver-entry form on CUDA (cuMemAddressReserve / cuMemCreate / cuMemMap / cuMemSetAccess reached
    // through the runtime's entry-point query, no link to libcuda) and hipMem* on HIP - the one source
    // through hip_compat (ARCH 14).  The fakes that answer the driver's VMM calls (gpu::fake's compat
    // shim, which binding_selftest and gpu_fake_unified_test compile against) run the same family on
    // CPU.  The DS4 elastic pool - runtime/mem's ConvArena now (PLAN-ds4-elastic-arena-145 step 2; its
    // engine-side home was src/ds4/ds4_elastic.hpp) - is who calls them; the shapes that lived there
    // moved here, not a second implementation (DESIGN-p7-ds4 piece 1).
    //
    // Handles are opaque uint64_t (a CUmemGenericAllocationHandle / hipMemGenericAllocationHandle_t
    // value; 0 = none); a reservation or mapping is a void* (a CUdeviceptr / hipDeviceptr_t value).
    // Every call is synchronous; the out-parameter is written only on success.  vmm_granularity returns
    // the backend's chosen granule (0 = this device's driver does not manage virtual memory): CUDA the
    // driver's MINIMUM, HIP hy4's G15 2 MiB floor over it.  vmm_granularity_recommended answers the
    // driver's RECOMMENDED granularity (0: not reported) - the VMM range's sizing takes it where it is
    // at least the granule and a power of two, else the granule (vmm_range.hpp).  vmm_set_access grants
    // read-write over the run [base + off, base + off + bytes); the HIP implementation carries hy4's G16
    // ordering (the whole backed prefix from the reservation's base first, the run's own span as the
    // retry, the form the driver takes remembered per process) - the CUDA implementation grants the run's
    // own span.
    // vmm_map / vmm_unmap take the device for the refusal log the HIP implementation writes; CUDA
    // ignores it (the pointer already names the mapping).
    virtual BackendError vmm_supported(int dev, bool* supported) {
        (void) dev;
        if (supported != nullptr) *supported = false;
        return BackendError::unsupported;
    }
    virtual BackendError vmm_granularity(int dev, size_t* gran) {
        (void) dev;
        if (gran != nullptr) *gran = 0;
        return BackendError::unsupported;
    }
    // The driver's RECOMMENDED allocation granularity (0: not reported - a caller that sizes to
    // `gran` falls back to it).  CUDA the CU_MEM_ALLOC_GRANULARITY_RECOMMENDED query, HIP
    // hipMemAllocationGranularityRecommended (backend_cuda.cpp's two branches; the refusing stub
    // and the default answer as the rest of the family does).  Who calls it: the VMM range's
    // sizing (vmm_range.hpp's vmm_sizing - the granularity a unit rounds to and the reservation
    // asks as its alignment on CUDA, the ik2 engine's chunk sizing's figure too; the rule the
    // merge review 11-29's NIT put on both branches)
    virtual BackendError vmm_granularity_recommended(int dev, size_t* rec) {
        (void) dev;
        if (rec != nullptr) *rec = 0;
        return BackendError::unsupported;
    }
    virtual BackendError vmm_reserve(int, size_t, size_t, void**) { return BackendError::unsupported; }
    virtual BackendError vmm_addr_free(void*, size_t) { return BackendError::unsupported; }
    virtual BackendError vmm_create(int, size_t, uint64_t*) { return BackendError::unsupported; }
    virtual BackendError vmm_release(uint64_t) { return BackendError::unsupported; }
    virtual BackendError vmm_map(int, void*, size_t, uint64_t) { return BackendError::unsupported; }
    virtual BackendError vmm_unmap(int, void*, size_t) { return BackendError::unsupported; }
    // The grant, after which the card may use the range at once.
    virtual BackendError vmm_set_access(int, void*, size_t, size_t) { return BackendError::unsupported; }
    // The same in two halves for many pieces: grant each, then one settle BEFORE the card's first use. On ROCm a
    // mapping reaches the card later than the call returns: a shader launched within about 1 ms faulted.
    virtual BackendError vmm_grant(int dev, void* base, size_t off, size_t bytes) { return vmm_set_access(dev, base, off, bytes); }
    virtual BackendError vmm_settle(int) { return BackendError::ok; }
    // true: a range must be mapped in pieces of ONE size. hipMemSetAccess (ROCm 7.1, hip_vm.cpp) adds up the
    // range's pieces in the order of its own objects' addresses and refuses a size no running sum meets, so
    // pieces of mixed sizes are refused or taken by chance.
    virtual bool vmm_equal_pieces() const { return false; }

    virtual const char* name() const = 0;
};

// The CUDA backend (runtime/mem/src/backend_cuda.cpp). The HIP build compiles the SAME source through
// include/saguaro/hip_compat (ARCH 14: "CUDA and HIP from one source"), and the Metal build compiles it
// through engines/qfn/metal/include/metal_compat (ARCH 17.1: "mem:: gets a Metal backend under that
// shim"), so on both of those builds this one function IS their backend.
Backend* make_cuda_backend();

}  // namespace saguaro::mem