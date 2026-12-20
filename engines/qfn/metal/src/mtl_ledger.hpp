// engines/qfn/metal/src/mtl_ledger.hpp - MU-1 (1.4 P3; ref/DESIGN-metal-unify.md section 6, ref/MU-1-row.md):
// the thin recording route every mtl::Context allocation passes through.
//
// The window's buffers - the dense weights, the arena chunks, the K/V, the prompt buffers, the wraps - are
// made by mtl::Context (src/mtl_rt.mm), the second Metal face beside strata::gpu, and the Ledger could not
// see any of them (DESIGN 1: "The Ledger cannot see the window's K/V, arena, dense weights or prompt
// buffers").  MEM-1 wants the opposite: the Ledger is the one component that knows every allocation, each
// with its owner.  So Context::alloc / alloc_lazy / wrap / rewrap / free / free_lazy record each result
// here - the observe-only half of the route, exactly as strata/core/mem_route.hpp does for the cudaX names
// (P2 records; nothing allocates THROUGH the Ledger yet).
//
// The bytes land in the process Ledger (the one strata::mem_route::ledger() returns) under Where::unified,
// device 0 - one pool, counted once (CTX-3) - with the owner the allocating call site names (the DESIGN 4
// table: weights, experts, kv, drafter, scratch).  The engine wires the two together once, at the window's
// init (window.cpp's `ledger_route::use(&mem_route::ledger())`); until then, and in the standalone kernel
// programs (which link mtl_rt alone), the route records into a fallback Ledger of its own, so nothing is
// lost and nothing changes.
//
// The frees are the one inverted shape, as in mem_route (review F2): a buffer's record is un-tracked BEFORE
// its MTLBuffer is released, and the record travels with the mtl::Buffer (its `owner`), so a rewrap (the
// streamed arena giving way to a K/V and growing back) moves the bytes to the new buffer under the same
// owner.  A note_free for a pointer the route never saw is a pure no-op; the Ledger's own clamps keep the
// table honest against an unpaired un-record.
//
// Pure C++ and header-only like the rest of the runtime's pieces: the host unit test
// (tests/mtl_ledger_test.cpp, a ctest seat beside mem_ledger_test) drives it with a fake context on Linux -
// no GPU, no Metal, no macOS.
#pragma once

#include "saguaro/mem/ledger.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>
#if defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace mtl {
namespace ledger_route {

using saguaro::mem::Backend;
using saguaro::mem::BackendError;
using saguaro::mem::kNoConv;
using saguaro::mem::kNoDevice;
using saguaro::mem::kNoNode;
using saguaro::mem::Ledger;
using saguaro::mem::Owner;
using saguaro::mem::Tag;
using saguaro::mem::Where;

// The one device index the route records under: the process has one Metal device (mtl_rt makes it).
inline constexpr int kDev = 0;

// A backend that refuses everything.  The route never calls the Ledger's backend - note_alloc / note_free
// only count bytes (the ObserverBackend pattern in strata/core/mem_route.hpp, whose header needs the CUDA
// runtime names this file must not pull in) - so the fallback Ledger's backend is only ever a formality.
class NullBackend final : public Backend {
public:
    BackendError alloc_device(int dev, size_t bytes, void** ptr) override {
        (void) dev; (void) bytes; (void) ptr;
        return BackendError::unsupported;
    }
    BackendError free_device(void* ptr) override { (void) ptr; return BackendError::unsupported; }
    BackendError alloc_host(size_t bytes, bool pinned, void** ptr) override {
        (void) bytes; (void) pinned; (void) ptr;
        return BackendError::unsupported;
    }
    BackendError free_host(void* ptr) override { (void) ptr; return BackendError::unsupported; }
    BackendError register_host(void* ptr, size_t bytes) override {
        (void) ptr; (void) bytes;
        return BackendError::unsupported;
    }
    BackendError unregister_host(void* ptr) override { (void) ptr; return BackendError::unsupported; }
    BackendError mem_get_info(int dev, size_t* free_bytes, size_t* total_bytes) override {
        (void) dev;
        *free_bytes = 0;
        *total_bytes = 0;
        return BackendError::unsupported;
    }
    const char* name() const override { return "mtl-null"; }
};

// ---- the Ledger the route records into -------------------------------------------------------------------

// The injected Ledger (the process one, once the engine has wired it), else the fallback's.
inline Ledger*& injected() {
    static Ledger* t = nullptr;
    return t;
}
inline Ledger& fallback() {
    static Ledger* l = new Ledger(*new NullBackend);   // leaked on purpose, as mem_route's Ledger is
    return *l;
}
inline Ledger& ledger() {
    Ledger* t = injected();
    return t != nullptr ? *t : fallback();
}
// The engine's one call: every later record goes into `l` (the process Ledger).  nullptr: back to the
// fallback (the tests').
inline void use(Ledger* l) { injected() = l; }

// ---- the tracked buffers (the frees' half of the pair) ------------------------------------------------------

struct Record {
    size_t bytes = 0;            // the bytes booked in the Ledger now
    Owner owner = Owner::other;
    const void* ptr = nullptr;   // a resident-booked record's memory (null: booked at its size)
    size_t span = 0;             // ... and its logical length
};

// ---- the resident booking (the P3 exit's MU-1 reconcile) -------------------------------------------------------
//
// THE BOOKING RULE.  A buffer mtl::Context made (alloc: newBuffer + memset) is committed whole: booked at its size.
// A no-copy wrap of memory the engine mapped itself (alloc_lazy's K/V and scratch, the expert arena's chunks, the
// weights file's map) is booked at what the process footprint is charged for it - its ANONYMOUS pages in RAM or in
// the compressor/swap (mincore: MINCORE_ANONYMOUS with MINCORE_INCORE or MINCORE_PAGED_OUT).  Untouched pages are
// nothing yet (a lazy K/V's capacity, a revived arena slot no read has filled), and a file's clean pages are
// macOS's file cache, not phys_footprint.  The P3 exit measured the old rule (every record at its size) against
// phys_footprint at +3.4 GB at load.  settle() re-measures the resident records (the engine's 2 s report) so
// the booking follows the pages as they are touched and given back.
using ResidentProbe = uint64_t (*)(const void* p, size_t bytes);
inline uint64_t mincore_charged(const void* p, size_t bytes) {
#if defined(__APPLE__)
    const size_t pg = (size_t) getpagesize();
    const uintptr_t a = (uintptr_t) p, a0 = a / pg * pg;
    const size_t len = (size_t) (a + bytes - a0), n = (len + pg - 1) / pg;
    std::vector<char> v(n);
    if (n == 0 || mincore((void*) a0, len, v.data()) != 0) return bytes;
    uint64_t r = 0;
    for (char c : v)
        if ((c & MINCORE_ANONYMOUS) && (c & (MINCORE_INCORE | MINCORE_PAGED_OUT))) r += pg;
    return r < bytes ? r : bytes;
#else
    (void) p;
    return bytes;   // (no page figure: the size, the old rule)
#endif
}
inline ResidentProbe& probe() {
    static ResidentProbe f = mincore_charged;
    return f;
}
// The tests' fake page table (nullptr: back to mincore).
inline void use_probe(ResidentProbe f) { probe() = f != nullptr ? f : mincore_charged; }

inline std::mutex& tracked_mu() {
    static std::mutex m;
    return m;
}
inline std::unordered_map<void*, Record>& tracked() {
    static std::unordered_map<void*, Record> t;
    return t;
}

// The tag a record gets: the owner the call site named, no conversation (MU-1 records owners; the
// conversations' claims are MU-2's), the one device, no NUMA node.
inline Tag tag_of(Owner owner) {
    return Tag{owner, kNoConv, kDev, kNoNode};
}

// Record one allocation the caller already made (Context::alloc / alloc_lazy / wrap, after the MTLBuffer
// exists): the buffer's handle keys the record (its free finds it), the bytes go into the Ledger under the
// owner.  A null handle or zero bytes records nothing (an empty Buffer has nothing to count).
inline void note_alloc(void* handle, size_t bytes, Owner owner) {
    if (handle == nullptr || bytes == 0) return;
    {
        std::lock_guard lock(tracked_mu());
        tracked()[handle] = Record{bytes, owner};
    }
    (void) ledger().note_alloc(Where::unified, kDev, kNoNode, bytes, tag_of(owner));
}

// The un-record half: erase the handle's record and charge the Ledger's un-record with the removed record's
// own bytes and owner.  Returns false when the route never saw the handle (a buffer made before the route,
// or one made unrecorded): a pure pass-through, nothing to un-record.  Called BEFORE the raw release, as
// mem_route's routed frees are (F2): the handle cannot be re-taken under this record.
inline bool note_free(void* handle) {
    if (handle == nullptr) return false;
    Record r;
    bool found = false;
    {
        std::lock_guard lock(tracked_mu());
        auto it = tracked().find(handle);
        if (it != tracked().end()) {
            r = it->second;
            tracked().erase(it);
            found = true;
        }
    }
    if (found) (void) ledger().note_free(Where::unified, kDev, kNoNode, r.bytes, tag_of(r.owner));
    return found;
}

// The rewrap's pair (mtl::Context::rewrap): the old buffer's bytes out, the new buffer's in, under the
// same owner - one call so the two halves cannot drift apart.
inline void note_replace(void* handle, size_t bytes, Owner owner) {
    note_free(handle);
    note_alloc(handle, bytes, owner);
}

// A no-copy wrap's record (the booking rule above): booked at the pages the footprint is charged for now.
inline void note_alloc_resident(void* handle, const void* ptr, size_t bytes, Owner owner) {
    if (handle == nullptr || bytes == 0) return;
    const size_t booked = (size_t) probe()(ptr, bytes);
    {
        std::lock_guard lock(tracked_mu());
        tracked()[handle] = Record{booked, owner, ptr, bytes};
    }
    if (booked > 0) (void) ledger().note_alloc(Where::unified, kDev, kNoNode, booked, tag_of(owner));
}

// Re-measure every resident-booked record and move the Ledger by the difference (the pages touched since, the
// pages given back).  Returns the bytes the resident records book after it.
inline uint64_t settle() {
    struct Move { Owner owner; size_t add, sub; };
    std::vector<Move> moves;
    uint64_t total = 0;
    {
        std::lock_guard lock(tracked_mu());
        for (auto& [h, r] : tracked()) {
            if (r.ptr == nullptr) continue;
            const size_t now = (size_t) probe()(r.ptr, r.span);
            if (now > r.bytes) moves.push_back(Move{r.owner, now - r.bytes, 0});
            if (now < r.bytes) moves.push_back(Move{r.owner, 0, r.bytes - now});
            r.bytes = now;
            total += now;
        }
    }
    for (const Move& m : moves) {
        if (m.add) (void) ledger().note_alloc(Where::unified, kDev, kNoNode, m.add, tag_of(m.owner));
        if (m.sub) ledger().note_free(Where::unified, kDev, kNoNode, m.sub, tag_of(m.owner));
    }
    return total;
}

// Diagnostics for the tests (and the reconcile's curiosity): the live records' count, and one owner's
// current bytes on the unified pool.
inline size_t live_count() {
    std::lock_guard lock(tracked_mu());
    return tracked().size();
}
inline bool live(void* handle) {
    std::lock_guard lock(tracked_mu());
    return tracked().find(handle) != tracked().end();
}
inline uint64_t owner_bytes(Owner owner) { return ledger().bytes(owner, Where::unified, kDev); }

}  // namespace ledger_route
}  // namespace mtl