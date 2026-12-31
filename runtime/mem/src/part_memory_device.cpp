// runtime/mem/src/part_memory_device.cpp - the device seat of part_memory.hpp. Allocation through the
// mem::Backend (MEM-1: backend_cuda.cpp holds the raw calls); the copies and the zero fill through the device
// runtime. One source for CUDA, HIP (include/saguaro/hip_compat) and gpu::fake (src/gpu/fake/compat).
#include "saguaro/mem/backend.hpp"
#include "saguaro/mem/giveback_refusals.hpp"
#include "saguaro/mem/gpu_queues.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/core/address_range.hpp"   // discard_range / commit_range: the lock AMD needs

#include <cuda_runtime.h>
#if defined(SAGUARO_GPU_METAL)
#include "saguaro_qfn/gpu/metal.hpp"
#endif

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>   // sysconf: mincore's addresses are page multiples, the page size is asked of the OS
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace saguaro::mem {
namespace {

// A refused give-back's line (hip_chat_ram-145 step 2): said once per site, then at most once a minute with
// the bytes since - a run of refusals (a whole chat's pieces) must not drown the log, and a refusal nobody
// hears is mortar's day of 31 GiB of "other".  QFN's trim says its refusals the same way, in one line with
// the errno and the bytes really still held (engines/qfn/src/core/layer.cpp:1100-1143,
// amd-host-trim-keeps-ram; the contract QFN counts a refused discard as still held:
// include/saguaro/core/address_range.hpp:65-68).
enum RefusalSite { kSiteUnregister, kSiteDiscard, kSiteProbe, kSiteResident, kSiteCount };

void refusal_said(RefusalSite site, const char* what, uint64_t bytes, int err) {
    struct State {
        std::chrono::steady_clock::time_point last{};
        uint64_t since = 0;
        int err = 0;
    };
    static State st[kSiteCount];
    State& s = st[site];
    s.since += bytes;
    if (err != 0) s.err = err;
    const auto now = std::chrono::steady_clock::now();
    if (s.last.time_since_epoch().count() != 0 && now - s.last < std::chrono::seconds(60)) return;
    s.last = now;
    char wb[96] = {};
    if (s.err != 0) std::snprintf(wb, sizeof wb, " (error %d: %s)", s.err, std::strerror(s.err));
    std::fprintf(stderr, "[mem] a give-back was refused: %s of %llu bytes%s - that much RAM is really still "
                         "held until it lands\n",
                 what, (unsigned long long) s.since, wb);
    s.since = 0;
    s.err = 0;   // (review N2: the line sums the refusals since the last one; the next line starts clean,
                 //  not carrying this window's errno forever)
}

class DevicePartMemory final : public PartMemory {
public:
    DevicePartMemory() : be_(make_cuda_backend()) {}
    ~DevicePartMemory() override {
        while (!ranges_.empty()) range_close(ranges_.begin()->first);
        for (const auto& [dev, s] : own_)
            if (s.mine && s.s != nullptr && cudaSetDevice(dev) == cudaSuccess) (void) cudaStreamDestroy(s.s);
    }

    void* alloc(int dev, size_t bytes) override {
        retry_refused();
        if (dev < 0) return std::calloc(bytes ? bytes : 1, 1);
        if (cudaSetDevice(dev) != cudaSuccess) return nullptr;
        void* p = nullptr;
        if (be_->alloc_device(dev, bytes ? bytes : 1, &p) != BackendError::ok) return nullptr;
        if (!zero(dev, p, bytes ? bytes : 1)) {
            be_->free_device(p);
            return nullptr;
        }
        return p;
    }
    void release(void* p, int dev) override {
        if (p == nullptr) return;
        retry_refused();
        if (dev < 0) {
            std::free(p);
            return;
        }
        cudaSetDevice(dev);
        be_->free_device(p);
    }
    void* alloc_pinned(size_t bytes) override {
        retry_refused();
        void* p = nullptr;
        if (be_->alloc_host(bytes ? bytes : 1, true, &p) != BackendError::ok || p == nullptr) return nullptr;
        std::memset(p, 0, bytes ? bytes : 1);
        return p;
    }
    void release_pinned(void* p) override {
        if (p == nullptr) return;
        retry_refused();
        be_->free_host(p);
    }
    void* range_open(int dev, int64_t runs, size_t stride) override {
        retry_refused();
        Range r;
        r.dev = dev;
        r.runs = runs;
        r.stride = stride;
        size_t gran = kPiece;
        if (dev >= 0) {
            if (cudaSetDevice(dev) != cudaSuccess || be_->vmm_granularity(dev, &gran) != BackendError::ok || gran == 0) return nullptr;
            gran = (std::max(gran, kPiece) + gran - 1) / gran * gran;
        }
        r.gran = gran;
        const size_t n = ((size_t) runs * stride + gran - 1) / gran;
        if (n == 0) return nullptr;
        r.held.assign(n, 0);
        if (dev >= 0) {
            void* p = nullptr;
            if (be_->vmm_reserve(dev, n * gran, 0, &p) != BackendError::ok || p == nullptr) return nullptr;
            r.base = r.va = p;
            r.va_bytes = n * gran;
        } else {
#if defined(__linux__)
            r.va_bytes = (n + 1) * gran;   // (the pieces lie at whole multiples of their size: the engines' copies split there)
            r.va = mmap(nullptr, r.va_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (r.va == MAP_FAILED) return nullptr;
            r.base = (void*) (((uintptr_t) r.va + gran - 1) / gran * gran);
            if (!same_address(r.base, gran)) {
                drop_refused_in(r.va, r.va_bytes);   // (before the unmap: the last unregister needs the pointer alive - review F2)
                munmap(r.va, r.va_bytes);
                return nullptr;
            }
#else
            return nullptr;
#endif
        }
        void* const base = r.base;
        ranges_.emplace(base, std::move(r));
        return base;
    }
    size_t range_more(void* p, size_t want) override {
        const auto it = ranges_.find(p);
        size_t n = 0;
        if (it != ranges_.end())
            for (const auto& [a, b] : missing(it->second, want)) n += (b - a) * it->second.gran;
        return n;
    }
    size_t range_held(void* p) override {
        const auto it = ranges_.find(p);
        return it == ranges_.end() ? 0 : (size_t) std::count(it->second.held.begin(), it->second.held.end(), (char) 1) * it->second.gran;
    }
    bool range_fit(void* p, size_t want) override {
        retry_refused();
        const auto it = ranges_.find(p);
        if (it == ranges_.end()) return false;
        Range& r = it->second;
        if (r.dev >= 0 && cudaSetDevice(r.dev) != cudaSuccess) return false;
        if (want == 0) {
            for (const Map& m : r.maps) unback(r, m);
            r.maps.clear();
            std::fill(r.held.begin(), r.held.end(), 0);
            return true;
        }
        const size_t had = r.maps.size();
        bool all = true;
        for (const auto& [a, b] : missing(r, want)) {
            Map m{a, b, 0};
            if (!(all = back(r, m))) break;   // (what landed stays: the next try or the close finds it)
            r.maps.push_back(m);
        }
        // a card's pieces are zeroed once all are mapped: the first use waits for the maps (Backend::vmm_settle)
        if (r.dev >= 0 && r.maps.size() > had) {
            bool ok = be_->vmm_settle(r.dev) == BackendError::ok;
            for (size_t i = had; ok && i < r.maps.size(); ++i)
                ok = zero(r.dev, (char*) r.base + r.maps[i].a * r.gran, (r.maps[i].b - r.maps[i].a) * r.gran);
            if (!ok) {
                for (size_t i = had; i < r.maps.size(); ++i) unback(r, r.maps[i]);
                r.maps.resize(had);
                return false;
            }
        }
        for (size_t i = had; i < r.maps.size(); ++i)
            std::fill(r.held.begin() + (std::ptrdiff_t) r.maps[i].a, r.held.begin() + (std::ptrdiff_t) r.maps[i].b, 1);
        return all;
    }
    void range_close(void* p) override {
        const auto it = ranges_.find(p);
        if (it == ranges_.end()) return;
        (void) range_fit(p, 0);
        Range& r = it->second;
        drop_refused_in(r.va, r.va_bytes);   // (before the unmap: the registration dies with the pages - review F2)
        if (r.dev >= 0) (void) be_->vmm_addr_free(r.va, r.va_bytes);
#if defined(__linux__)
        else munmap(r.va, r.va_bytes);
#endif
        ranges_.erase(it);
    }
    bool copy(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) override {
        if (bytes == 0) return true;
        if (dst_dev < 0 && src_dev < 0) {
            std::memmove(dst, src, bytes);
            return true;
        }
        const cudaMemcpyKind k = dst_dev < 0 ? cudaMemcpyDeviceToHost
                                 : src_dev < 0 ? cudaMemcpyHostToDevice
                                               : cudaMemcpyDeviceToDevice;
        if (cudaSetDevice(dst_dev >= 0 ? dst_dev : src_dev) != cudaSuccess) return false;
        // (not cudaMemcpy: its stream may lie behind a step on AMD, and it returns before a card-to-card copy is done)
        cudaStream_t s = own_stream(dst_dev >= 0 ? dst_dev : src_dev);
        return s != nullptr && cudaMemcpyAsync(dst, src, bytes, k, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
    }
    bool zero(void* p, int dev, size_t bytes) override {
        if (dev < 0) return std::memset(p, 0, bytes), true;
        return cudaSetDevice(dev) == cudaSuccess && zero(dev, p, bytes);
    }
    bool device_backed() const override { return true; }
    void mem_info(int dev, size_t* f, size_t* t) override {
        *f = 0, *t = 0;
        if (dev < 0 || cudaSetDevice(dev) != cudaSuccess) return;
        be_->mem_get_info(dev, f, t);
    }
    bool unified() override {
#if defined(MAYA_USE_HIP)
        return false;   // (an APU's carve-out is a region of its own beside the RAM)
#else
        int yes = 0;
        if (cudaDeviceGetAttribute(&yes, cudaDevAttrIntegrated, 0) == cudaSuccess) return yes != 0;
        cudaGetLastError();
        return false;
#endif
    }
    const char* name() const override { return be_->name(); }
#if defined(SAGUARO_GPU_METAL)
    bool recovers() const override { return true; }
    bool recover() override { return strata::gpu::metal::recover(); }
#endif
    // the card's PCI bus id -> sysfs' numa_node (QFN's numa_node_of_pci, engines/qfn/src/platform/numa.cpp:51)
    int numa_node(int dev) override {
#if defined(__linux__)
        char bus[64] = {0};
        if (dev < 0 || cudaDeviceGetPCIBusId(bus, (int) sizeof bus, dev) != cudaSuccess) return -1;
        std::string id;
        for (const char* c = bus; *c; ++c) id += (char) std::tolower((unsigned char) *c);
        const size_t colon = id.find(':');
        if (colon != std::string::npos && colon > 4) id = id.substr(colon - 4);   // CUDA's 8-digit domain -> sysfs' 4
        std::FILE* f = std::fopen(("/sys/bus/pci/devices/" + id + "/numa_node").c_str(), "r");
        if (f == nullptr) return -1;
        int node = -1;
        if (std::fscanf(f, "%d", &node) != 1) node = -1;
        std::fclose(f);
        return node;
#else
        (void) dev;
        return -1;
#endif
    }
    bool can_access_peer(int a, int b) override {
        int can = 0;
        return a >= 0 && b >= 0 && a != b && cudaDeviceCanAccessPeer(&can, a, b) == cudaSuccess && can != 0;
    }
    bool compute_capability(int dev, int* major, int* minor) override {
        int a = 0, b = 0;
        if (dev < 0) return false;
        if (cudaDeviceGetAttribute(&a, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || a <= 0 ||
            cudaDeviceGetAttribute(&b, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        *major = a, *minor = b;
        return true;
    }

private:
    static constexpr size_t kPiece = (size_t) 2 << 20;   // one pinned piece (QFN's kSplitCopyBytes), and a card's least
    struct Map {
        size_t a = 0, b = 0;   // chunks [a, b), one allocation or registration
        uint64_t handle = 0;
    };
    struct Range {
        int dev = -1;
        int64_t runs = 1;
        size_t stride = 0, gran = 0, va_bytes = 0;
        void *base = nullptr, *va = nullptr;
        std::vector<char> held;   // a chunk each
        std::vector<Map> maps;
    };

    cudaStream_t own_stream(int dev) {
        std::lock_guard<std::mutex> lk(own_mu_);   // (the saves copy on their own thread)
        Own& o = own_[dev];
        if (o.s == nullptr) o.s = host_wait_stream(dev, o.mine);
        return o.s;
    }
    // Zeroed on a stream of its own: the card's other work (a step waiting for its experts) is not waited for.
    bool zero(int dev, void* p, size_t bytes) {
        cudaStream_t s = own_stream(dev);
        return s != nullptr && cudaMemsetAsync(p, 0, bytes, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
    }
    // The chunks the first `want` bytes of every run lie in that hold no memory, as spans; a pinned span is one piece,
    // and so is a card's where the driver wants pieces of one size (Backend::vmm_equal_pieces).
    std::vector<std::pair<size_t, size_t>> missing(const Range& r, size_t want) const {
        const bool join = r.dev >= 0 && !be_->vmm_equal_pieces();
        std::vector<std::pair<size_t, size_t>> out;
        want = std::min(want, r.stride);
        size_t next = 0;
        for (int64_t k = 0; k < r.runs && want > 0; ++k) {
            const size_t at = (size_t) k * r.stride;
            for (size_t c = std::max(next, at / r.gran); c < (at + want + r.gran - 1) / r.gran; ++c) {
                next = c + 1;
                if (r.held[c]) continue;
                if (join && !out.empty() && out.back().second == c) ++out.back().second;
                else out.push_back({c, c + 1});
            }
        }
        return out;
    }
    bool back(Range& r, Map& m) {
        char* const at = (char*) r.base + m.a * r.gran;
        const size_t bytes = (m.b - m.a) * r.gran;
        if (r.dev < 0) {
            forget_refused(at, bytes);   // (a later retry must not unregister and discard the piece's next use)
            return strata::platform::commit_range(at, bytes) && pin(at, bytes);
        }
        if (be_->vmm_create(r.dev, bytes, &m.handle) != BackendError::ok || m.handle == 0) return false;
        if (be_->vmm_map(r.dev, at, bytes, m.handle) != BackendError::ok) {
            (void) be_->vmm_release(m.handle);
            return false;
        }
        if (be_->vmm_grant(r.dev, at, 0, bytes) == BackendError::ok) return true;
        unback(r, m);
        return false;
    }
    void unback(Range& r, const Map& m) {
        char* const at = (char*) r.base + m.a * r.gran;
        const size_t bytes = (m.b - m.a) * r.gran;
        if (r.dev >= 0) {
            (void) be_->vmm_unmap(r.dev, at, bytes);
            (void) be_->vmm_release(m.handle);
            return;
        }
        // (hip_chat_ram-145 step 2: the answers are checked - a refusal is said with its size, kept for the
        // retry and counted for the ledger.  Review F1: the entry carries the discard too - the retry
        // madvises only once the unregister lands (the pages are pinned until it lands, and a madvise over
        // them would answer nothing true), but the discard must not be lost when the unregister does land:
        // on the keep-open range paths the address stays for the record's next owner, and a give-back whose
        // pages stay resident while the figure drops is this branch's own silent retention re-introduced)
        if (be_->unregister_host(at) != BackendError::ok) {
            refusal_said(kSiteUnregister, "the unregister of a chat's RAM piece", bytes, 0);
            refuse(at, bytes, true, true);
            return;
        }
#if defined(__linux__)
        // (AMD: discarded AND locked - unlocked, the driver faults every page in again within 2 s, measured on an
        // RX 9070 XT, 20 rounds of 20: tools/card_tests/hip_chat_ram_probe.cpp)
        if (const int e = strata::platform::discard_range(at, bytes); e != 0) {
            refusal_said(kSiteDiscard, "the discard of a chat's RAM piece", bytes, e);
            refuse(at, bytes, false, true);
            return;
        }
        // (hip_chat_ram-145 review MA / the plan's explanation (b)): a "successful" unregister whose
        // registration lives on (deferred, or a neighbour piece's) leaves the pages resident - the driver
        // holds them - and a give-back the code believes landed is mortar's silent retention through the
        // other explanation: the rc's said success, the retry list never sees it, the figure drops and the
        // bytes stay held.  The pages are checked while the pointer is still mapped: still resident ->
        // refused too, and the retry re-attempts both the unregister and the discard (the entry carries
        // both, as the refused unregister's does - review F1).
        if (pages_resident(at, bytes)) {
            refusal_said(kSiteResident, "the unregister that answered success with the pages still resident",
                         bytes, 0);
            refuse(at, bytes, true, true);
        }
#endif
    }
    static bool pin(void* p, size_t bytes) {
        if (cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) return true;
        (void) cudaGetLastError();
        return false;
    }
    // One pointer a run needs a registered page's address on the card to be its own (asked once, with a real piece).
    bool same_address(void* p, size_t bytes) {
        if (same_ < 0) {
            void* d = nullptr;
            same_ = 0;
            if (pin(p, bytes)) {
                same_ = cudaHostGetDevicePointer(&d, p, 0) == cudaSuccess && d == p ? 1 : 0;
                (void) cudaGetLastError();
                // (hip_chat_ram-145 step 2: the probe's unregister is a give-back like any other - a refusal
                // is said, kept for the retry and counted; the piece's address space goes with the range's
                // munmap below, and the registration is what must land)
                if (be_->unregister_host(p) != BackendError::ok) {
                    refusal_said(kSiteProbe, "the unregister of the in-place probe's piece", bytes, 0);
                    refuse(p, bytes, true, false);
                }
            }
            if (same_ == 0) std::fprintf(stderr, "[mem] pinned memory cannot grow in place on this card: a chat's part in RAM moves as it grows\n");
        }
        return same_ == 1;
    }

    // A give-back the driver or the OS refused (hip_chat_ram-145): kept so the retry lands it (step 3) and
    // the ledger can name it (step 2).  No lock of its own: the seat is used off the decode stream, one
    // owner (part_memory.hpp's rule - ranges_ and same_ stand on the same one).
    struct Refused {
        void* p = nullptr;
        size_t bytes = 0;
        bool unreg = false;    // unregister_host was refused
        bool discard = false;  // madvise(MADV_DONTNEED) was refused
    };
    std::vector<Refused> refused_;

    void refuse(void* p, size_t bytes, bool unreg, bool discard) {
        refused_.push_back({p, bytes, unreg, discard});
        refused_giveback_bytes().fetch_add(bytes, std::memory_order_relaxed);
    }

    // (hip_chat_ram-145 review MA / the plan's explanation (b)): the give-back's proof that the pages really
    // went - a few pages of the piece sampled with mincore while the pointer is still mapped (the plan's "a
    // few pages, cheap": at most kProbePages, evenly spaced, the span's ends included - the last sample pinned
    // to the piece's last page).  The sampling is sparse by design - 16 of up to npages pages, 512 for a 2 MiB
    // piece at sysconf's page size - so a piece whose held pages are a sparse subset of its pages can still
    // slip the check; the shape it is for is the plan's named (b): the registration lives on and the driver
    // holds the piece's pages.  A page still resident after the unregister and the discard both answered
    // success means the registration lives on - deferred, or a neighbour piece's - and the driver holds the
    // pages (the measurement: ~40 GiB resident against 26.6 GiB of live chats, ref/mortar-mappings.txt).
    // A range mincore cannot read is no proof of held bytes: false (the give-back lands).
    static constexpr size_t kProbePages = 16;
    bool pages_resident(void* p, size_t bytes) {
#if defined(__linux__)
        const long ps = ::sysconf(_SC_PAGESIZE);
        if (ps <= 0 || bytes < (size_t) ps) return false;
        const size_t pagesz = (size_t) ps;
        const size_t npages = bytes / pagesz;   // (the piece's whole pages: bytes is a whole multiple of gran, >= 2 MiB)
        if (npages == 0) return false;
        const size_t step = npages > kProbePages ? (npages - 1) / (kProbePages - 1) : 1;
        for (size_t i = 0; i < npages; i += step) {
            // (review NB): the piece's own i-th page - the offset was missing, so every iteration asked about
            // the first page - and the last sample pinned to npages - 1, so the span's ends are really
            // sampled, as the comment above claims.
            const size_t at = (i + step >= npages) ? (npages - 1) : i;
            unsigned char v = 0;
            if (::mincore((char*) p + at * pagesz, pagesz, &v) != 0) return false;
            if (v & 1) return true;
        }
        return false;
#else
        (void) p;
        (void) bytes;
        return false;
#endif
    }

    // A refused give-back lands at the next seat call (hip_chat_ram-145 step 3): the driver's refusal is a
    // refusal of the moment, and the bytes are held until it lands - the ledger names them while it stands.
    // A retry still refused says nothing new: the first line named it, and the figure stands until it lands.
    void retry_refused() {
        for (auto it = refused_.begin(); it != refused_.end();) {
            Refused& q = *it;
            bool landed = true;
            if (q.unreg) {
                if (be_->unregister_host(q.p) != BackendError::ok) {
                    landed = false;
                } else {
                    // (review NA): the unregister landed - from here the entry carries the discard alone, so
                    // a refused madvise retries on its own instead of every later retry unregistering a
                    // pointer that is no longer registered (which errors on a real driver and on the fake,
                    // stranding the entry until the range's munmap: a transient madvise failure becoming
                    // permanent retention, the exact failure class this branch fights).
                    q.unreg = false;
                }
            }
            if (landed && q.discard) {
#if defined(__linux__)
                if (strata::platform::discard_range(q.p, q.bytes) != 0) {
                    landed = false;
                } else if (pages_resident(q.p, q.bytes)) {
                    // (review MA): the discard answered success but the pages are still held - the entry
                    // stands and the bytes stay counted as refused until the pages actually go (the plan's
                    // explanation (b): the seat keeps counting a give-back as refused until it is proven
                    // landed, by the pages and not by the calls' answers alone).
                    landed = false;
                }
#else
                q.discard = false;   // (no madvise here: the piece's pages go with its unmap)
#endif
            }
            if (!landed) {
                ++it;
                continue;
            }
            refused_giveback_bytes().fetch_sub(q.bytes, std::memory_order_relaxed);
            it = refused_.erase(it);
        }
    }

    // A piece about to be backed again: its refused give-back ends here, with one last unregister.
    void forget_refused(void* p, size_t bytes) { drop_refused_in(p, bytes); }

    // A range's unmap drops every refused give-back kept inside its span (hip_chat_ram-145 review F2): on a
    // real driver the kernel drops the registration with the pages, so a retry against the dead pointer
    // would fail forever - the figure inflated for the process's life, every seat call retrying a doomed
    // unregister, and a reused address unregistering a later occupant's registration.  The pages go with
    // the unmap: the bytes are not held, so the entry and the figure go with it.  One last unregister
    // while the pointer is still alive gives the refusal of the moment one more chance to land.
    void drop_refused_in(void* va, size_t bytes) {
        const uintptr_t lo = (uintptr_t) va;
        const uintptr_t hi = lo + bytes;
        for (auto it = refused_.begin(); it != refused_.end();) {
            const uintptr_t at = (uintptr_t) it->p;
            if (at >= lo && at < hi) {
                if (it->unreg) (void) be_->unregister_host(it->p);
                refused_giveback_bytes().fetch_sub(it->bytes, std::memory_order_relaxed);
                it = refused_.erase(it);
            } else {
                ++it;
            }
        }
    }

    Backend* be_;
    std::map<void*, Range> ranges_;
    struct Own {
        cudaStream_t s = nullptr;
        bool mine = true;
    };
    std::map<int, Own> own_;
    std::mutex own_mu_;
    int same_ = -1;
};

}  // namespace

std::unique_ptr<PartMemory> make_device_part_memory() { return std::make_unique<DevicePartMemory>(); }

}  // namespace saguaro::mem
