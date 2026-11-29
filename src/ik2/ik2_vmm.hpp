// src/ik2/ik2_vmm.hpp - the elastic K / V of the global layers as an address range with physical VRAM behind a
// growing prefix of it (P125o a2 / a3, src/ik2/ik2_plan.hpp): the whole --max-context range is reserved once at the
// load, granule-sized pieces of VRAM stand behind the committed positions, and a request commits more of the range
// (in position order, between its passes - never inside a kernel) before it writes past what is committed.  The
// base pointer never moves, so the kernels' row addressing and the recorded CUDA graphs stay valid.
// CUDA: the driver's virtual memory API through the runtime's entry points (src/mm3/mm3_vmm.hpp's pattern).
// Nothing here bets on what a fresh physical page reads as - cuMemCreate / hipMemCreate document no zeroing
// (cudaMalloc explicitly does not initialize) - the engine memsets each freshly committed span at the commit
// (ik2_main.cu's kv_grow), which is what makes an unwritten row read as zero, as the DEPTH test needs.
// AMD is first-class too: hipMemAddressReserve /
// hipMemCreate / hipMemMap / hipMemSetAccess where this ROCm ships them (SAGUARO_IK2_HIP_VMM, checked at configure
// time); where the HIP build has no piece of it, open() says so and the engine keeps the plain allocation it makes
// today (one stderr line at the load).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if !defined(MAYA_USE_HIP)
#include <cuda.h>
#endif

namespace ik2::vmm {

#if !defined(MAYA_USE_HIP)

struct Api {
    CUresult (*dev_get)(CUdevice*, int) = nullptr;
    CUresult (*attr)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (*gran)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (*reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (*addr_free)(CUdeviceptr, size_t) = nullptr;
    CUresult (*create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
    CUresult (*release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (*map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (*unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (*access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    bool ok = false;
};

template <class F>
inline bool entry(const char* name, F& f) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    if (cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess)
        p = nullptr;
#else
    if (cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q) != cudaSuccess || q != cudaDriverEntryPointSuccess)
        p = nullptr;
#endif
    f = reinterpret_cast<F>(p);
    return p != nullptr;
}

inline const Api& api() {
    static const Api v = [] {
        Api m;
        m.ok = entry("cuDeviceGet", m.dev_get) && entry("cuDeviceGetAttribute", m.attr) &&
               entry("cuMemGetAllocationGranularity", m.gran) && entry("cuMemAddressReserve", m.reserve) &&
               entry("cuMemAddressFree", m.addr_free) && entry("cuMemCreate", m.create) &&
               entry("cuMemRelease", m.release) && entry("cuMemMap", m.map) && entry("cuMemUnmap", m.unmap) &&
               entry("cuMemSetAccess", m.access);
        cudaGetLastError();
        return m;
    }();
    return v;
}

inline const char* api_name() { return "CUDA virtual memory"; }

inline CUmemAllocationProp prop_of(CUdevice cd) {
    CUmemAllocationProp p{};
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id = cd;
    return p;
}

// the GPU's granule (0: no virtual memory API here)
inline size_t granule(int dev) {
    const Api& v = api();
    CUdevice cd = 0;
    int vm = 0;
    if (!v.ok || v.dev_get(&cd, dev) != CUDA_SUCCESS ||
        v.attr(&vm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd) != CUDA_SUCCESS || vm == 0)
        return 0;
    const CUmemAllocationProp p = prop_of(cd);
    size_t g = 0;
    if (v.gran(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) return 0;
    return g;
}

// this GPU and every GPU that can reach it (as cudaMalloc's memory with peer access on)
inline std::vector<CUmemAccessDesc> access_list(int dev) {
    std::vector<CUmemAccessDesc> d;
    int n = 0;
    cudaGetDeviceCount(&n);
    for (int i = 0; i < n; ++i) {
        int can = i == dev ? 1 : 0;
        if (i != dev && cudaDeviceCanAccessPeer(&can, i, dev) != cudaSuccess) can = 0;
        if (!can) continue;
        CUdevice cd = 0;
        if (api().dev_get(&cd, i) != CUDA_SUCCESS) continue;
        CUmemAccessDesc a{};
        a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        a.location.id = cd;
        a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        d.push_back(a);
    }
    cudaGetLastError();
    return d;
}

// the granularity a chunk's bytes round to: the RECOMMENDED one where the driver reports a usable one (the merge
// review's INFO: a chunk rounding finer than the alignment a reservation is asked to keep can land a commit on a
// VA the backing pages disagree with), else the minimum.  The same rule Range::open's reservation alignment uses -
// and the same sanity check the HIP branch has (the merge review 11-29's NIT: recommended only counts when it is
// at least the minimum and a power of two)
inline size_t granule_rounding(int dev) {
    const size_t g = granule(dev);   // (granule(): the API present, the device, and VMM support on it)
    if (g == 0) return 0;
    const Api& v = api();
    CUdevice cd = 0;
    if (v.dev_get(&cd, dev) != CUDA_SUCCESS) return g;
    const CUmemAllocationProp p = prop_of(cd);
    size_t rec = 0;
    if (v.gran(&rec, &p, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) == CUDA_SUCCESS &&
        rec >= g && (rec & (rec - 1)) == 0) return rec;
    return g;
}

struct Range {
    int dev = -1;
    size_t gran = 0, cap = 0, mapped = 0;   // bytes: a granule, the reserved range, what holds VRAM from its start
    CUdeviceptr base = 0;
    std::vector<CUmemAccessDesc> acc;

    uint8_t* ptr() const { return (uint8_t*) (uintptr_t) base; }
    size_t round(size_t b) const { return (b + gran - 1) / gran * gran; }

    bool open(int d, size_t bytes, std::string& err) {
        dev = d;
        gran = granule(d);
        if (gran == 0) {
            err = "CUDA" + std::to_string(d) + ": no virtual memory management";
            return false;
        }
        // (the HIP branch's pairing, now on CUDA too (the merge review 11-29's NIT: 076260270 made the
        //  recommended-alignment reservation HIP-only): the reservation is aligned to the RECOMMENDED
        //  granularity where the driver reports a usable one and the cap rounds to the same alignment, so every
        //  chunk boundary a commit or a give-back works at sits on a VA the reservation and the backing pages
        //  agree with.  On NVIDIA drivers recommended is a multiple of the minimum - usually the same figure -
        //  so this is parity and a tightening, not a change of shape on a working driver)
        size_t align = gran;
        const Api& v = api();
        CUdevice cd = 0;
        if (v.dev_get(&cd, d) == CUDA_SUCCESS) {
            const CUmemAllocationProp pp = prop_of(cd);
            size_t rec = 0;
            if (v.gran(&rec, &pp, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) == CUDA_SUCCESS &&
                rec >= gran && (rec & (rec - 1)) == 0) align = rec;
        }
        cap = (std::max<size_t>(bytes, 1) + align - 1) / align * align;
        const CUresult rs = v.reserve(&base, cap, align, 0, 0);
        if (rs != CUDA_SUCCESS) {
            err = "CUDA" + std::to_string(d) + ": an address range of " + std::to_string(cap >> 20) +
                  " MiB not reserved (cu " + std::to_string((int) rs) + ")";
            base = 0;
            return false;
        }
        acc = access_list(d);
        return true;
    }
    // put VRAM behind [mapped, round(bytes)): ONE physical allocation for the span, granule-sized maps with an
    // offset into it so shrink() can still unmap a chunk at a time; one access grant for the span; a failure
    // gives back what this call mapped (the earlier commit stands) and says why
    bool commit(size_t bytes, std::string& err) {
        const Api& v = api();
        if (bytes >= cap) bytes = cap;
        else bytes = round(bytes);
        if (mapped >= bytes) return true;
        CUdevice cd = 0;
        if (v.dev_get(&cd, dev) != CUDA_SUCCESS) {
            err = "cuDeviceGet failed";
            return false;
        }
        const CUmemAllocationProp p = prop_of(cd);
        const size_t from = mapped;
        bool ok = true;
        // (the card review 11-28: one cuMemCreate / hipMemCreate PER GRANULE made the elastic start's commit
        //  hundreds of physical allocations - and on the tested driver each object cost its own fee of time
        //  and of VRAM above the bytes mapped. One allocation for the committed span, the driver told its
        //  size once; the maps stay one a granule, at increasing offsets into this allocation, because
        //  shrink() / a4's give-back unmaps whole mappings and must keep returning chunks one at a time)
        CUmemGenericAllocationHandle h{};
        const CUresult r = v.create(&h, bytes - from, &p, 0);
        if (r != CUDA_SUCCESS) {
            err = r == CUDA_ERROR_OUT_OF_MEMORY ? "CUDA" + std::to_string(dev) + ": out of device memory"
                                                : "cuMemCreate failed (" + std::to_string((int) r) + ")";
            ok = false;
        } else {
            CUresult rm = CUDA_SUCCESS;
            while (mapped < bytes) {
                rm = v.map(base + mapped, gran, mapped - from, h, 0);
                if (rm != CUDA_SUCCESS) {
                    err = "cuMemMap failed at offset " + std::to_string(mapped >> 20) + " MiB (cu " +
                          std::to_string((int) rm) + ")";
                    ok = false;
                    break;
                }
                mapped += gran;
            }
            v.release(h);   // (the mapping holds the memory: unmapping gives it back)
        }
        if (mapped > from) {
            const CUresult ra = v.access(base + from, mapped - from, acc.data(), acc.size());
            if (ra != CUDA_SUCCESS) {
                err = "cuMemSetAccess failed for " + std::to_string((mapped - from) >> 20) + " MiB at offset " +
                      std::to_string(from >> 20) + " MiB (cu " + std::to_string((int) ra) + ")";
                ok = false;
            }
        }
        if (!ok) {
            for (size_t o = from; o < mapped; o += gran) v.unmap(base + o, gran);
            mapped = from;
        }
        cudaGetLastError();
        return ok;
    }
    // give back the VRAM past round(bytes) (a4: sessions ending, chunks going back); the GPU must not use it then.
    // The merge review 11-28 (the MEDIUM): the driver's answer is not discarded - a refused unmap stops the walk,
    // `mapped` steps back only over what actually went, and the caller gets the driver's code to print: a give-back
    // that did not land must not read as one in the stats.  The failure rollback's unmaps in commit() stay as they
    // were (that path is already dying, and its maps are the freshest in the range)
    bool shrink(size_t bytes, int* code = nullptr) {
        if (bytes >= cap) return true;
        bytes = round(bytes);
        const Api& v = api();
        while (mapped > bytes) {
            mapped -= gran;
            const CUresult r = v.unmap(base + mapped, gran);
            if (r != CUDA_SUCCESS) {
                mapped += gran;   // (this granule is still mapped: say so)
                if (code) *code = (int) r;
                cudaGetLastError();
                return false;
            }
        }
        cudaGetLastError();
        return true;
    }
    void close() {
        if (base == 0) return;
        shrink(0);
        api().addr_free(base, cap);
        base = 0, cap = 0, mapped = 0;
    }
};

#elif defined(SAGUARO_IK2_HIP_VMM)   // (ROCm's own virtual memory API: hipMemAddressReserve / hipMemCreate / hipMemMap)

inline const char* api_name() { return "HIP virtual memory"; }

inline hipMemAllocationProp prop_of(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}

inline size_t granule(int dev) {
    const hipMemAllocationProp p = prop_of(dev);
    int vm = 0;
    if (hipDeviceGetAttribute(&vm, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess || vm == 0)
        return 0;
    size_t g = 0;
    if (hipMemGetAllocationGranularity(&g, &p, hipMemAllocationGranularityMinimum) != hipSuccess) return 0;
    return g;
}

// the granularity a chunk's bytes round to: the RECOMMENDED one where the driver reports a usable one (the merge
// review's INFO: a reservation aligned to the recommended granularity and commits rounded to the minimum split on
// a driver that prefers the coarser backing - the very whole-allocation-map failure d443fd23f is about), else the
// minimum.  The same rule Range::open's reservation alignment uses
inline size_t granule_rounding(int dev) {
    const size_t g = granule(dev);
    if (g == 0) return 0;
    const hipMemAllocationProp p = prop_of(dev);
    size_t rec = 0;
    if (hipMemGetAllocationGranularity(&rec, &p, hipMemAllocationGranularityRecommended) == hipSuccess &&
        rec >= g && (rec & (rec - 1)) == 0) return rec;
    return g;
}

// (the card row 11-29 batch 6's A/B: the driver codes ride every err - a dropped hipError told the mortar row
//  nothing but "hipMemSetAccess failed" while the code that said why went into the void)
inline const char* err_str(int rc) { return hipGetErrorString((hipError_t) rc); }

struct Range {
    int dev = -1;
    size_t gran = 0, cap = 0, mapped = 0;
    uintptr_t base = 0;

    uint8_t* ptr() const { return (uint8_t*) base; }
    size_t round(size_t b) const { return (b + gran - 1) / gran * gran; }

    bool open(int d, size_t bytes, std::string& err) {
        dev = d;
        gran = granule(d);
        if (gran == 0) {
            err = "HIP" + std::to_string(d) + ": no virtual memory management";
            return false;
        }
        // (the card row 11-28 round 2: the reservation is aligned to the RECOMMENDED granularity where the
        //  driver reports one - the minimum can be finer than the pages an allocation is backed with, and a
        //  whole allocation lands only on a VA those pages agree with; the maps below are whole allocations.
        //  The merge review's INFO: and the cap itself rounds to that same alignment, so every chunk boundary
        //  a commit or a give-back works at (rounded to the same figure by granule_rounding at the callers)
        //  sits on a VA the backing pages agree with)
        size_t align = gran;
        const hipMemAllocationProp pp = prop_of(d);
        size_t rec = 0;
        if (hipMemGetAllocationGranularity(&rec, &pp, hipMemAllocationGranularityRecommended) == hipSuccess &&
            rec >= gran && (rec & (rec - 1)) == 0) align = rec;
        cap = (std::max<size_t>(bytes, 1) + align - 1) / align * align;
        hipDeviceptr_t p = 0;
        const int rr = hipMemAddressReserve(&p, cap, align, 0, 0);
        if (rr != hipSuccess) {
            err = "HIP" + std::to_string(d) + ": an address range of " + std::to_string(cap >> 20) +
                  " MiB not reserved (hip " + std::to_string(rr) + " " + err_str(rr) + ")";
            base = 0;
            return false;
        }
        base = (uintptr_t) p;
        return true;
    }
    // put VRAM behind [mapped, round(bytes)): ONE physical allocation for the span, mapped WHOLE at offset 0,
    // one access grant for the span; a failure gives back what this call mapped (the earlier commit stands)
    // and says why.  The elastic K / V is one GPU's (--parallel, --tp and two GPUs keep their own layouts),
    // so the grant is that device's alone.
    bool commit(size_t bytes, std::string& err) {
        if (bytes >= cap) bytes = cap;
        else bytes = round(bytes);
        if (mapped >= bytes) return true;
        const hipMemAllocationProp p = prop_of(dev);
        hipMemAccessDesc a{};
        a.location.type = hipMemLocationTypeDevice;
        a.location.id = dev;
        a.flags = hipMemAccessFlagsProtReadWrite;
        const size_t from = mapped;
        bool ok = true;
        // (the card review 11-28: one hipMemCreate PER GRANULE made the elastic start's commit hundreds of
        //  physical allocations on this driver - the 262144 row spent its five minutes and its free VRAM on
        //  them (ref/card-20261128). One allocation for the committed span - but ONE map for it too, at
        //  offset 0: the round-1 fix kept the maps one a granule at increasing offsets into the allocation,
        //  and this ROCm's hipMemMap failed there (ref/card-mortar-c2 engine-262144.log: "hipMemMap failed"
        //  on the first range's 64 MiB commit, where the same card had landed every offset-0 map of the old
        //  per-granule row). A chunk stays individually unmappable because hipMemUnmap takes a granule-aligned
        //  range, not a whole mapping: shrink() / a4's give-back unmap chunk-aligned spans of the mapping)
        hipMemGenericAllocationHandle_t h = 0;
        const int rc = hipMemCreate(&h, bytes - from, &p, 0);
        if (rc != hipSuccess) {
            err = "hipMemCreate failed for " + std::to_string((bytes - from) >> 20) + " MiB (hip " +
                  std::to_string(rc) + " " + err_str(rc) + ")" +
                  (rc == hipErrorOutOfMemory ? ": HIP" + std::to_string(dev) + " out of device memory" : "");
            ok = false;
        } else {
            const int rm = hipMemMap((hipDeviceptr_t) (base + from), bytes - from, 0, h, 0);
            if (rm != hipSuccess) {
                err = "hipMemMap failed for " + std::to_string((bytes - from) >> 20) + " MiB at offset 0 (hip " +
                      std::to_string(rm) + " " + err_str(rm) + ")";
                ok = false;
            } else mapped = bytes;
            hipMemRelease(h);   // (the mapping holds the memory: unmapping gives it back)
        }
        if (mapped > from) {
            const int ra = hipMemSetAccess((hipDeviceptr_t) (base + from), mapped - from, &a, 1);
            if (ra != hipSuccess) {
                err = "hipMemSetAccess failed for " + std::to_string((mapped - from) >> 20) + " MiB at offset " +
                      std::to_string(from >> 20) + " MiB (hip " + std::to_string(ra) + " " + err_str(ra) + ")";
                ok = false;
            }
        }
        if (!ok) {
            if (mapped > from) hipMemUnmap((hipDeviceptr_t) (base + from), mapped - from);
            mapped = from;
        }
        hipGetLastError();
        return ok;
    }
    // (the merge review 11-28 MEDIUM: the unmap's answer is the give-back's proof - a refused unmap keeps
    //  `mapped` where it stands and reports the driver's code, so a silent no-op cannot read as a give-back;
    //  the card row must see the free VRAM come back, not only the chunk counts move)
    bool shrink(size_t bytes, int* code = nullptr) {
        if (bytes >= cap) return true;
        bytes = round(bytes);
        if (mapped > bytes) {
            // (one unmap for the whole given-back span: it is chunk-aligned, and granule-by-granule unmaps
            //  would cost a driver call per granule for the same pages)
            const int r = hipMemUnmap((hipDeviceptr_t) (base + bytes), mapped - bytes);
            if (r != hipSuccess) {
                if (code) *code = r;
                hipGetLastError();
                return false;
            }
            mapped = bytes;
        }
        hipGetLastError();
        return true;
    }
    void close() {
        if (base == 0) return;
        shrink(0);
        hipMemAddressFree((hipDeviceptr_t) base, cap);
        base = 0, cap = 0, mapped = 0;
    }
};

#else   // (a HIP build whose ROCm has no hipMemCreate / hipMemMap: the engine's fallback commits its K / V as one
        //  plain allocation and says so once at the load)

inline const char* api_name() { return "virtual memory"; }
inline size_t granule(int) { return 0; }
inline size_t granule_rounding(int) { return 0; }

struct Range {
    int dev = -1;
    size_t gran = 0, cap = 0, mapped = 0;
    uint8_t* ptr() const { return nullptr; }
    bool open(int, size_t, std::string& err) {
        err = "a HIP build without the virtual memory API";
        return false;
    }
    bool commit(size_t, std::string& err) {
        err = "a HIP build without the virtual memory API";
        return false;
    }
    bool shrink(size_t, int* = nullptr) { return true; }
    void close() {}
};

#endif

}  // namespace ik2::vmm
