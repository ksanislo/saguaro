// runtime/mem/src/vmm_range.cpp - VmmRange's driver-calling half (ik2-vmm-145 step 2, the plan's
// "what lacks goes into runtime/mem once"; src/ik2/ik2_vmm.hpp's Range - the elastic K / V of the
// global layers and the expert pools' reclaimable tails - moved here once, its engine's copy deleted
// in the same step's engine commit).  MEM-1's boundary as the arena family keeps it: the raw calls
// live in runtime/mem (runtime/mem/src/backend_cuda.cpp, the Backend VMM family's one source of the
// CUDA driver-entry and the HIP hipMem* forms), and every driver call goes through the
// saguaro::mem::Backend family (MANAGER RULING 12-21 Q3; DESIGN-p7-ds4 piece 1).  What stays raw
// here is the peer query and the error-state clear - cudaGetDeviceCount / cudaDeviceCanAccessPeer /
// cudaGetLastError, not allocation tokens, and one source for CUDA and HIP through the compat shims
// (include/saguaro/hip_compat's cuda_runtime.h on the AMD build, src/gpu/fake/compat's on the CPU
// test), exactly as conv_arena.cpp's device selection and zeroing are.
//
// The pure books (ptr / round_unit) are inline in the header; this file is everything that touches
// the backend: open's sizing and reservation and grant list, commit's unit lines and its rollback,
// shrink's whole-unit give-back, close, and the sizing helper the engine's chunk arithmetic reads.
#include "saguaro/mem/vmm_range.hpp"

#include <cuda_runtime.h>   // the peer query and the error-state clear; the compat shims map the names

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>   // (std::lcm: the unit % gran pin at each open, ik2's round-4 NIT's pin)
#include <string>

namespace saguaro::mem {

VmmSizing vmm_sizing(Backend* be, int dev) {
    VmmSizing s;
    if (be == nullptr) return s;
    size_t g = 0;
    if (be->vmm_granularity(dev, &g) != BackendError::ok || g == 0) return s;   // 0: no VMM here
    s.gran = g;
    // (the merge review 11-29's NIT's rule, one home: the RECOMMENDED granularity where the driver
    //  reports a usable one - at least the granule and a power of two - else the granule.  ik2's
    //  granule_rounding ran it per branch over the raw minimum; the family's granule is the CUDA
    //  minimum and the HIP G15 floor, the same figure on every driver measured on a card and the
    //  safe one where they differ - vmm_step.hpp:22-26's reason)
    size_t rec = 0;
    if (be->vmm_granularity_recommended(dev, &rec) == BackendError::ok && rec >= g && (rec & (rec - 1)) == 0)
        s.rounding = rec;
    else
        s.rounding = g;
    return s;
}

bool VmmRange::open(Backend* backend, int d, size_t bytes, size_t u, std::string& err) {
    if (backend == nullptr) {
        err = "no memory backend";
        return false;
    }
    be = backend;
    dev = d;
    const VmmSizing sz = vmm_sizing(be, d);
    if (sz.gran == 0) {
        err = "device " + std::to_string(d) + ": no virtual memory management";
        return false;
    }
    gran = sz.gran;
    align = sz.rounding;
    // (the unit the card rows proved: the caller's figure - the K / V chunk, 64 MiB for the pools -
    //  rounded up to the granularity the backing pages agree with, and pinned to a whole number of
    //  the MINIMUM granule too, so one allocation really is a whole number of granules and the
    //  chunk == allocation identity the engine's lines print stands (the round-4 NIT's pin; powers
    //  of two divide each other on every driver today: a pin, not a change of figure there))
    unit = (std::max<size_t>(u == 0 ? align : u, 1) + align - 1) / align * align;
    if (unit % gran != 0) unit = std::lcm(unit, gran);
    cap = (std::max<size_t>(bytes, 1) + unit - 1) / unit * unit;
    void* va = nullptr;
    if (be->vmm_reserve(d, cap, align, &va) != BackendError::ok || va == nullptr) {
        err = "device " + std::to_string(d) + ": an address range of " + std::to_string(cap >> 20) +
              " MiB not reserved";
        base = 0;
        return false;
    }
    base = (uintptr_t) va;
    // (the grants: this GPU, and on CUDA every GPU that can reach it - as cudaMalloc's memory with
    //  peer access on; HIP's grant is this device's alone, the shape ik2's HIP branch ran, the
    //  elastic K / V being one GPU's.  The family's grant names one device per call, so commit
    //  grants once per entry - the mm3 rewiring's shape, the same access state at the end)
    grant_devs.assign(1, d);
#if !defined(MAYA_USE_HIP)
    int n = 0;
    if (cudaGetDeviceCount(&n) == cudaSuccess) {
        for (int i = 0; i < n; ++i) {
            if (i == d) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, i, d) != cudaSuccess || !can) continue;
            grant_devs.push_back(i);
        }
    }
#endif
    cudaGetLastError();
    return true;
}

bool VmmRange::commit(size_t bytes, std::string& err) {
    if (base == 0) {
        err = "the range is not open";
        return false;
    }
    if (bytes >= cap) bytes = cap;
    else bytes = round_unit(bytes);
    if (mapped >= bytes) return true;
    const size_t from = mapped;
    bool ok = true;
    for (size_t i = from / unit; i < bytes / unit; ++i) {
        uint64_t h = 0;
        const BackendError rc = be->vmm_create(dev, unit, &h);
        if (rc != BackendError::ok || h == 0) {
            err = rc == BackendError::out_of_memory
                      ? "device " + std::to_string(dev) + ": out of device memory"
                      : "the " + std::to_string(unit >> 20) + " MiB unit " + std::to_string(i) +
                        " could not be created";
            ok = false;
            break;
        }
        if (be->vmm_map(dev, (void*) (base + i * unit), unit, h) != BackendError::ok) {
            err = "the unit " + std::to_string(i) + " could not be mapped";
            be->vmm_release(h);   // (the map refused: the handle stands for nothing)
            ok = false;
            break;
        }
        // (the handle is KEPT until the give-back - the ConvArena's shape, the one the runtime's
        //  cards proved: the mapping holds the memory, and unmapping the unit and releasing its
        //  handle together give the driver's memory back, which is what the give-back is for.
        //  ik2's released it at the map; the fake's resolve - and every engine memset and kernel
        //  read beside a commit - needs the chunk standing)
        if (units.size() <= i) units.resize(i + 1, 0);
        units[i] = h;
        mapped += unit;   // (the unit landed whole: `mapped` moves on a unit line, never mid-unit)
    }
    if (ok) {
        for (int gd : grant_devs) {
            if (be->vmm_set_access(gd, (void*) base, from, mapped - from) != BackendError::ok) {
                err = "the access grant was refused for " + std::to_string((mapped - from) >> 20) +
                      " MiB at offset " + std::to_string(from >> 20) + " MiB";
                std::fprintf(stderr,
                             "saguaro mem: vmm range: device %d commit refused at unit %zu: the access grant\n", dev,
                             from / unit);
                ok = false;
                break;
            }
        }
    }
    if (!ok) {   // (this call's units only, one by one back down to the unit line `from`; `mapped`
                 //  follows what actually went - a refused unmap leaves the units above it mapped
                 //  and counted, ik2's HIP branch's honesty, and the caller's floor below the stuck
                 //  unit accounts for them.  The earlier commit stands: the ranges that kept up no-op
                 //  on the next ask)
        while (mapped > from) {
            const size_t i = mapped / unit - 1;
            if (be->vmm_unmap(dev, (void*) (base + i * unit), unit) != BackendError::ok) {   // (whole)
                std::fprintf(stderr, "saguaro mem: vmm range: device %d commit rollback unmap refused at unit %zu\n",
                             dev, i);
                break;
            }
            if (i < units.size() && units[i] != 0) {
                be->vmm_release(units[i]);
                units[i] = 0;
            }
            mapped -= unit;
        }
    }
    cudaGetLastError();
    return ok;
}

bool VmmRange::shrink(size_t bytes, std::string& err) {
    if (base == 0) return true;
    if (bytes >= cap) return true;
    bytes = round_unit(bytes);   // (rounded UP: the walk stops at a unit boundary at or above the
                                 //  line - it never gives back a straddling unit's part)
    size_t top = mapped / unit * unit;   // (the unit line: commit holds the invariant, so this floor
                                         //  is dead code - kept as the invariant's witness, as ik2's
                                         //  CUDA shrink kept it)
    mapped = top;
    while (top > bytes) {
        const size_t i = top / unit - 1, u0 = i * unit;
        if (be->vmm_unmap(dev, (void*) (base + u0), unit) != BackendError::ok) {   // (a mapping goes
            err = "the unmap of unit " + std::to_string(i) + " was refused";      //  whole: on ROCm
            std::fprintf(stderr, "saguaro mem: vmm range: device %d unmap refused at unit %zu\n", dev, i);
            mapped = top;   // (the stuck unit and everything above it stay mapped and counted - the
                            //  caller floors below this unit, and the give-back's repair commit reads
                            //  `mapped`, so no counted chunk is left without pages under it)
            cudaGetLastError();
            return false;
        }
        if (i < units.size() && units[i] != 0) {
            be->vmm_release(units[i]);   // (the unmap went: the handle's memory is the driver's again)
            units[i] = 0;
        }
        mapped = top = u0;
        vmm_units_returned().fetch_add(1, std::memory_order_relaxed);
    }
    cudaGetLastError();
    return true;
}

void VmmRange::close() {
    if (base == 0) return;
    std::string err;
    shrink(0, err);
    be->vmm_addr_free((void*) base, cap);
    base = 0; cap = 0; mapped = 0; unit = 0; align = 0;
    grant_devs.clear();
    units.clear();
}

}  // namespace saguaro::mem