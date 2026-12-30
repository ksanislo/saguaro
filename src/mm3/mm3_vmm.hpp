// src/mm3/mm3_vmm.hpp - an address range on one GPU backed by granule-sized pieces of VRAM mapped from its start
// (the runtime's virtual-memory family - saguaro::mem::Backend's vmm_* calls through one Backend* the engine seats
// at the load, the shape src/ds4/ds4_elastic.hpp's pool rides): grow / shrink at its end, the address fixed.
#pragma once

#include "saguaro/mem/backend.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace mm3::vmm {

struct Range {
    saguaro::mem::Backend* be = nullptr;
    int dev = -1;
    size_t gran = 0, cap = 0, mapped = 0;   // bytes: a granule, reserved, mapped from the start
    uintptr_t base = 0;

    uint8_t* ptr() const { return (uint8_t*) base; }
    size_t round(size_t b) const { return (b + gran - 1) / gran * gran; }

    bool open(saguaro::mem::Backend& b, int d, size_t bytes, std::string& err) {
        be = &b;
        dev = d;
        gran = 0;
        b.vmm_granularity(d, &gran);   // 0: this device's driver does not manage virtual memory
        if (gran == 0) {
            err = "device " + std::to_string(d) + ": no virtual memory management";
            return false;
        }
        cap = round(std::max<size_t>(bytes, 1));
        void* va = nullptr;
        if (b.vmm_reserve(d, cap, 0, &va) != saguaro::mem::BackendError::ok || va == nullptr) {
            err = "device " + std::to_string(d) + ": an address range of " + std::to_string(cap >> 20) + " MB not reserved";
            base = 0;
            return false;
        }
        base = (uintptr_t) va;
        return true;
    }
    // map up to `bytes` (rounded to granules, at most cap); false: VRAM short (what fit stays mapped)
    bool grow(size_t bytes, std::string& err) {
        bytes = std::min(round(bytes), cap);
        if (mapped >= bytes) return true;
        const size_t from = mapped;
        bool ok = true;
        while (mapped < bytes) {
            uint64_t h = 0;
            if (be->vmm_create(dev, gran, &h) != saguaro::mem::BackendError::ok || h == 0) {
                err = "device " + std::to_string(dev) + ": out of device memory";
                ok = false;
                break;
            }
            const bool m = be->vmm_map(dev, (void*) (base + mapped), gran, h) == saguaro::mem::BackendError::ok;
            be->vmm_release(h);   // (the mapping holds the memory: unmapping gives it back)
            if (!m) {
                err = "the mapping of a granule failed";
                ok = false;
                break;
            }
            mapped += gran;
        }
        if (mapped > from && !grant(from, mapped - from)) {
            for (size_t o = from; o < mapped; o += gran) be->vmm_unmap(dev, (void*) (base + o), gran);
            mapped = from;
            err = "the access grant failed";
            ok = false;
        }
        cudaGetLastError();
        return ok;
    }
    // this GPU and every GPU that can reach it (as cudaMalloc's memory with peer access on): the family's grant
    // names one device per call, so the list the driver-entry form passed in a single call arrives as one call
    // per device here - the same access state at the end
    bool grant(size_t from, size_t bytes) {
        if (be->vmm_set_access(dev, (void*) base, from, bytes) != saguaro::mem::BackendError::ok) return false;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) return true;
        for (int i = 0; i < n; ++i) {
            if (i == dev) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, i, dev) != cudaSuccess || !can) continue;
            if (be->vmm_set_access(i, (void*) base, from, bytes) != saguaro::mem::BackendError::ok) return false;
        }
        return true;
    }
    // unmap past `bytes` (rounded up to granules) - the GPU must not use that part any more
    void shrink(size_t bytes) {
        bytes = std::min(round(bytes), cap);
        while (mapped > bytes) {
            mapped -= gran;
            be->vmm_unmap(dev, (void*) (base + mapped), gran);
        }
    }
    void close() {
        if (base == 0) return;
        shrink(0);
        be->vmm_addr_free((void*) base, cap);
        base = 0;
        cap = 0;
    }
};

}  // namespace mm3::vmm