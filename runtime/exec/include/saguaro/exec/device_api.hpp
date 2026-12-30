// runtime/exec/include/saguaro/exec/device_api.hpp - the device layer the Comm implementations call
// (PLAN-migration P9 item 2's "cudaMemcpyPeerAsync/hipMemcpyPeerAsync where cudaDeviceCanAccessPeer says
// yes, host bounce through pinned staging otherwise").  A vtable, so the CPU test's fake device layer
// records every call (comm_test.cpp) and the real layers below are the only code that touches a toolkit:
//
//   SAGUARO_EXEC_CUDA -> <cuda_runtime.h>: cudaMemcpyPeerAsync, cudaDeviceCanAccessPeer, cudaMemcpyAsync,
//                        cudaHostAlloc / cudaFreeHost (the pinned staging), cudaStreamSynchronize;
//   SAGUARO_EXEC_HIP  -> <hip/hip_runtime.h>: the hip* names for the same five (hipMemcpyPeerAsync and
//                        friends - include/saguaro/hip_compat maps the cuda spellings for the tree's shared
//                        sources; this library spells HIP's own, so it needs no compat header).
//
// Neither flag (a CPU-only build): device_api() returns nullptr and the interface, the per-pair pick and
// the bounce path's chunking (comm_impl.hpp) compile and test with no toolkit at all.  The flags are the
// plan's "behind their build flags"; nothing here reads a device at configure time.
//
// Peer access is the probe's to enable: the figures that fill LinkFacts (facts.hpp) come from a load-time
// probe that enables peer access and times the copy (src/kernels/peer_probe.cu's ladder is the measured
// shape; peer_experts.cpp enables it at load today), so a Comm built from those facts finds the pair
// ready.  Errors are the toolkit's own codes as ints - the vtable stays header-only and CUDA/HIP-free.
//
// card_copy.hpp's card-to-card copies (PLAN-card-copies-145: one card-to-card copy for every engine, the
// shape src/mm3/mm3_link.cuh carried) need more than the five the Comms use - the current device, peer
// access enabling, events, the IOMMU's answer, the stream's readiness.  Those verbs carry default answers
// (refusal, or the immediate-stream answer) so every implementer that grew before the copies keeps
// compiling untouched - the other families' layers answer the five and refuse the rest, and the copies'
// setup fails loudly on a refusal rather than run a call it cannot make.  The CUDA and HIP layers below
// answer every one.
#pragma once

#include <cctype>
#include <cstddef>
#include <fstream>
#include <string>

#if defined(__linux__)
#include <unistd.h>
#endif

#include "saguaro/exec/comm.hpp"

// The toolkit headers at global scope (a namespace-scoped <cuda_runtime.h> drags every cuda name into
// saguaro::exec and breaks the toolkit's own ::cudaLaunchKernel forwarders).
#if defined(SAGUARO_EXEC_CUDA) && !defined(MAYA_USE_HIP)
#include <cuda_runtime.h>
#elif (defined(SAGUARO_EXEC_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_EXEC_CUDA)
#include <hip/hip_runtime.h>
#endif

namespace saguaro::exec {

/// The copy's direction (the cudaMemcpyKind the device layer maps).
enum class CopyKind { HostToDevice, DeviceToHost, DeviceToDevice };

/// DeviceApi::stream_query's "the stream's work is not there yet" answer (the verb's 0 / 1 / code
/// convention: 0 done, 1 not yet, the toolkit's code for any other error).
inline constexpr int kStreamNotReady = 1;

namespace detail {

/// The IOMMU's answer for one card's PCI bus id (card_copy.hpp's gate; src/mm3/mm3_link.cuh's probe, the
/// shared part's spelling): Linux's sysfs - the device's IOMMU group of type DMA / DMA-FQ translates the
/// card's DMA (#1100: under a translating IOMMU the peer writes faulted, DMAR "PTE Write access is not
/// set"), identity / the passthrough and no group at all (the IOMMU off) do not; a group whose type
/// cannot be read counts as translated.  Non-Linux: no (mm3_link.cuh's answer there too).
inline bool iommu_group_translates(const char* bus_id) {
#if defined(__linux__)
    std::string b(bus_id);
    for (char& c : b) c = (char) std::tolower((unsigned char) c);
    const size_t c1 = b.find(':');   // (sysfs: a 4-digit domain - "0000:02:00.0"; the driver may give 8)
    if (c1 != std::string::npos && c1 > 4) b = b.substr(c1 - 4);
    const std::string d = "/sys/bus/pci/devices/" + b;
    if (access((d + "/iommu_group").c_str(), F_OK) != 0) return false;
    std::ifstream f(d + "/iommu_group/type");
    std::string t;
    if (!(f >> t)) return true;
    return t == "DMA" || t == "DMA-FQ";
#else
    (void) bus_id;
    return false;
#endif
}

}  // namespace detail

/// The device layer: the five operations the Comms need, then the card-to-card copies' (card_copy.hpp).
struct DeviceApi {
    virtual ~DeviceApi() = default;

    /// cudaDeviceCanAccessPeer / hipDeviceCanAccessPeer: the pair can copy straight between cards.
    virtual bool can_access_peer(int a, int b) = 0;

    /// Copy `bytes`: dst on `dst_dev`, src on `src_dev`, on `s`.  CopyKind::DeviceToDevice is the peer
    /// copy (cudaMemcpyPeerAsync / hipMemcpyPeerAsync) - the two buffers live in the unified address
    /// space peer access gives (the same pointer serves both cards, as peer_experts.cpp's copies do).
    /// 0 on success, the toolkit's error code otherwise.  The host side of a bounce or a card copy's
    /// pinned leg passes device id -1 (the pinned slot, not a card's memory).
    virtual int copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, CopyKind kind,
                     Stream s) = 0;

    /// Pinned host staging (cudaHostAlloc / hipHostMalloc): the bounce path's ring slots.
    virtual int host_pin(void** p, size_t bytes) = 0;
    virtual void host_unpin(void* p) = 0;

    /// Wait for `s`'s queued copies (the fake's immediate streams make it a no-op, as gpu::fake's are).
    virtual void stream_sync(Stream s) = 0;

    // ---- the card-to-card copies' verbs (card_copy.hpp; PLAN-card-copies-145) --------------------------------
    // The defaults refuse (a nonzero code, or the no / immediate answer where a fact is asked), so a layer
    // that grew before the copies only ever refuses them; the copies' setup fails loudly on a refusal.

    /// cudaSetDevice: the current device for the calls that follow.  0 on success.
    virtual int set_device(int dev) { (void) dev; return 1; }
    /// cudaGetDevice: the current device into *dev.  0 on success.
    virtual int get_device(int* dev) { (void) dev; return 1; }
    /// cudaDeviceEnablePeerAccess(peer, 0) on the current device: the peer access the pair's test copy
    /// needs.  The layer answers 0 for cudaErrorPeerAccessAlreadyEnabled too (the copies' own ok - the
    /// pair is ready either way); 0 on success, the toolkit's code otherwise.
    virtual int enable_peer(int peer) { (void) peer; return 1; }
    /// cudaDeviceDisablePeerAccess(peer) on the current device (a tested pair that failed drops back).
    virtual int disable_peer(int peer) { (void) peer; return 1; }

    /// Whether the IOMMU translates this device's DMA (detail::iommu_group_translates over the device's
    /// PCI bus id).  A layer that does not answer says no - the pair's test copy still guards it.
    virtual bool iommu_translates(int dev) { (void) dev; return false; }

    /// cudaStreamQuery: 0 when the stream's queued work is done, 1 when it is not yet, the toolkit's code
    /// otherwise.  A layer that does not answer says done (the fakes' immediate streams).
    virtual int stream_query(Stream s) { (void) s; return 0; }
    /// cudaDeviceSynchronize (the copies' sticky-fault check after the test copies).  0 on success.
    virtual int device_sync() { return 1; }

    /// cudaEventCreateWithFlags(ev, cudaEventDisableTiming): an event handle (void*, the stream's own
    /// opaque type).  0 on success.
    virtual int event_create(void** ev) { (void) ev; return 1; }
    /// cudaEventRecord(ev, s).  0 on success.
    virtual int event_record(void* ev, Stream s) { (void) ev; (void) s; return 1; }
    /// cudaStreamWaitEvent(s, ev, 0): the stream waits for the event's last record.  0 on success.
    virtual int stream_wait(Stream s, void* ev) { (void) s; (void) ev; return 1; }
    /// cudaEventDestroy.
    virtual void event_destroy(void* ev) { (void) ev; }

    /// cudaGetErrorString: the toolkit's words for one of its codes (the copies' messages).
    virtual std::string error_string(int code) { (void) code; return "device error"; }
    /// cudaGetLastError: the toolkit's last-error code, and the flag cleared (the copies' expected
    /// refusals set it; the timed path's failures report it).
    virtual int last_error() { return 1; }
    /// cudaGetLastError, discarding its answer: clears the toolkit's last-error flag.
    virtual void clear_error() { (void) last_error(); }
};

// ---- the CUDA layer (SAGUARO_EXEC_CUDA, never in a HIP build) ----------------------------------------------

#if defined(SAGUARO_EXEC_CUDA) && !defined(MAYA_USE_HIP)

namespace detail {

struct CudaDeviceApi final : DeviceApi {
    bool can_access_peer(int a, int b) override {
        int can = 0;
        return cudaDeviceCanAccessPeer(&can, a, b) == cudaSuccess && can != 0;
    }
    int copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, CopyKind kind, Stream s) override {
        cudaError_t e;
        switch (kind) {
            case CopyKind::HostToDevice:
                e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(s));
                break;
            case CopyKind::DeviceToHost:
                e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(s));
                break;
            case CopyKind::DeviceToDevice:
                e = cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, static_cast<cudaStream_t>(s));
                break;
        }
        return static_cast<int>(e);
    }
    int host_pin(void** p, size_t bytes) override {
        return static_cast<int>(cudaHostAlloc(p, bytes, cudaHostAllocPortable));
    }
    void host_unpin(void* p) override { cudaFreeHost(p); }
    void stream_sync(Stream s) override { cudaStreamSynchronize(static_cast<cudaStream_t>(s)); }

    // (card_copy.hpp's verbs - the card-to-card copies' calls, 1:1 the toolkit's)
    int set_device(int dev) override { return static_cast<int>(cudaSetDevice(dev)); }
    int get_device(int* dev) override { return static_cast<int>(cudaGetDevice(dev)); }
    int enable_peer(int peer) override {
        const cudaError_t e = cudaDeviceEnablePeerAccess(peer, 0);
        return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled ? 0 : static_cast<int>(e);
    }
    int disable_peer(int peer) override { return static_cast<int>(cudaDeviceDisablePeerAccess(peer)); }
    bool iommu_translates(int dev) override {
        char bus[64] = {0};
        if (cudaDeviceGetPCIBusId(bus, (int) sizeof bus, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;   // (the bus id unread: mm3_link.cuh's answer - the test copy still guards the pair)
        }
        return detail::iommu_group_translates(bus);
    }
    int stream_query(Stream s) override {
        const cudaError_t e = cudaStreamQuery(static_cast<cudaStream_t>(s));
        return e == cudaSuccess ? 0 : (e == cudaErrorNotReady ? 1 : static_cast<int>(e));
    }
    int device_sync() override { return static_cast<int>(cudaDeviceSynchronize()); }
    int event_create(void** ev) override {
        return static_cast<int>(cudaEventCreateWithFlags(reinterpret_cast<cudaEvent_t*>(ev), cudaEventDisableTiming));
    }
    int event_record(void* ev, Stream s) override {
        return static_cast<int>(cudaEventRecord(reinterpret_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(s)));
    }
    int stream_wait(Stream s, void* ev) override {
        return static_cast<int>(cudaStreamWaitEvent(static_cast<cudaStream_t>(s), reinterpret_cast<cudaEvent_t>(ev), 0));
    }
    void event_destroy(void* ev) override { cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ev)); }
    std::string error_string(int code) override { return cudaGetErrorString(static_cast<cudaError_t>(code)); }
    int last_error() override { return static_cast<int>(cudaGetLastError()); }   // (and the flag cleared)
};

}  // namespace detail

/// The CUDA device layer (the header's flag note; compile-only until a card runs it).
inline DeviceApi& cuda_device_api() {
    static detail::CudaDeviceApi kApi;
    return kApi;
}

#endif  // SAGUARO_EXEC_CUDA

// ---- the HIP layer (SAGUARO_EXEC_HIP, or the tree's own MAYA_USE_HIP) ---------------------------------------

#if (defined(SAGUARO_EXEC_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_EXEC_CUDA)

namespace detail {

struct HipDeviceApi final : DeviceApi {
    bool can_access_peer(int a, int b) override {
        int can = 0;
        return hipDeviceCanAccessPeer(&can, a, b) == hipSuccess && can != 0;
    }
    int copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, CopyKind kind, Stream s) override {
        hipError_t e;
        switch (kind) {
            case CopyKind::HostToDevice:
                e = hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, static_cast<hipStream_t>(s));
                break;
            case CopyKind::DeviceToHost:
                e = hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, static_cast<hipStream_t>(s));
                break;
            case CopyKind::DeviceToDevice:
                e = hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, static_cast<hipStream_t>(s));
                break;
        }
        return static_cast<int>(e);
    }
    int host_pin(void** p, size_t bytes) override {
        return static_cast<int>(hipHostMalloc(p, bytes, hipHostMallocPortable));
    }
    void host_unpin(void* p) override { hipHostFree(p); }
    void stream_sync(Stream s) override { hipStreamSynchronize(static_cast<hipStream_t>(s)); }

    // (card_copy.hpp's verbs - the card-to-card copies' calls, 1:1 the toolkit's; the HIP names for the
    //  same calls mm3_link.cuh's CUDA spellings mapped through hip_compat)
    int set_device(int dev) override { return static_cast<int>(hipSetDevice(dev)); }
    int get_device(int* dev) override { return static_cast<int>(hipGetDevice(dev)); }
    int enable_peer(int peer) override {
        const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
        return e == hipSuccess || e == hipErrorPeerAccessAlreadyEnabled ? 0 : static_cast<int>(e);
    }
    int disable_peer(int peer) override { return static_cast<int>(hipDeviceDisablePeerAccess(peer)); }
    bool iommu_translates(int dev) override {
        char bus[64] = {0};
        if (hipDeviceGetPCIBusId(bus, (int) sizeof bus, dev) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        return iommu_group_translates(bus);
    }
    int stream_query(Stream s) override {
        const hipError_t e = hipStreamQuery(static_cast<hipStream_t>(s));
        return e == hipSuccess ? 0 : (e == hipErrorNotReady ? 1 : static_cast<int>(e));
    }
    int device_sync() override { return static_cast<int>(hipDeviceSynchronize()); }
    int event_create(void** ev) override {
        return static_cast<int>(hipEventCreateWithFlags(reinterpret_cast<hipEvent_t*>(ev), hipEventDisableTiming));
    }
    int event_record(void* ev, Stream s) override {
        return static_cast<int>(hipEventRecord(reinterpret_cast<hipEvent_t>(ev), static_cast<hipStream_t>(s)));
    }
    int stream_wait(Stream s, void* ev) override {
        return static_cast<int>(hipStreamWaitEvent(static_cast<hipStream_t>(s), reinterpret_cast<hipEvent_t>(ev), 0));
    }
    void event_destroy(void* ev) override { (void) hipEventDestroy(reinterpret_cast<hipEvent_t>(ev)); }
    std::string error_string(int code) override { return hipGetErrorString(static_cast<hipError_t>(code)); }
    int last_error() override { return static_cast<int>(hipGetLastError()); }   // (and the flag cleared)
};

}  // namespace detail

/// The HIP device layer (mortar's 9070 XT builds it; Comm is a no-op there - one card, ARCH 6).
inline DeviceApi& hip_device_api() {
    static detail::HipDeviceApi kApi;
    return kApi;
}

#endif  // SAGUARO_EXEC_HIP || MAYA_USE_HIP

// ---- the pick ---------------------------------------------------------------------------------------------

/// The build's device layer: cuda_device_api() under SAGUARO_EXEC_CUDA, hip_device_api() under
/// SAGUARO_EXEC_HIP / MAYA_USE_HIP, nullptr in a CPU-only build (neither flag - the tests run there).
inline DeviceApi* device_api() {
#if defined(SAGUARO_EXEC_CUDA) && !defined(MAYA_USE_HIP)
    return &cuda_device_api();
#elif (defined(SAGUARO_EXEC_HIP) || defined(MAYA_USE_HIP)) && !defined(SAGUARO_EXEC_CUDA)
    return &hip_device_api();
#else
    return nullptr;
#endif
}

}  // namespace saguaro::exec