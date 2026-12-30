// runtime/mem/src/conv_arena.cpp - ConvArena's driver-calling half (PLAN-ds4-elastic-arena-145 step 1;
// the pool's mechanics, src/ds4/ds4_elastic.hpp's Pool, moved here once - step 2 pointed the engine here
// and deleted the engine's copy).  MEM-1's boundary as the arena family keeps it: the raw calls live in runtime/mem (the ledger's
// own home, tools/lint/raw_alloc.py's boundary - the same file the Backend's VMM family and the
// DeviceArena's ops live in), and every allocation goes through the saguaro::mem::Backend VMM family
// (MANAGER RULING 12-21 Q3; runtime/mem/src/backend_cuda.cpp is its one source of the CUDA driver-
// entry and the HIP hipMem* forms).  What stays raw here is the zeroing and the device selection -
// cudaSetDevice / cudaMemset, not allocation tokens, and one source for CUDA and HIP through the
// compat shim (include/saguaro/hip_compat's cuda_runtime.h on the AMD build, src/gpu/fake/compat's on
// the CPU test), exactly as the pool's were.
//
// The pure books (lack / can / held / idle_bytes / made_bytes / total_bytes / held_dev / audit / up /
// kv_tag / Buf::bytes_for) are inline in the header; this file is everything that touches the backend
// or the driver: init's granularity, add's reservations, fill / give_out / refill's granules, grow's
// map + grant + zero (and its all-or-nothing rollback), release, the tail's alloc / give / take-back /
// drop, and the destructor's give-back of everything still held.
#include "saguaro/mem/conv_arena.hpp"

#include <cuda_runtime.h>   // the zeroing and the device selection; the compat shims map the names (see above)

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace saguaro::mem {

bool ConvArena::init(const std::vector<int>& dev_ids, int n_seqs, Backend* backend, Ledger* ledger_param) {
    if (backend == nullptr) return false;
    be = backend;
    ledger = ledger_param;
    ids = dev_ids;
    for (int id : ids) {
        size_t g = 0;
        if (be->vmm_granularity(id, &g) != BackendError::ok || g == 0) return false;
        gran = std::max(gran, g);
    }
    idle.assign(ids.size(), {});
    made.assign(ids.size(), 0);
    taken_in.assign(ids.size(), 0);
    out.assign(ids.size(), 0);
    seqs.assign((size_t) n_seqs, Seq{});
    return gran > 0;
}

uint8_t* ConvArena::add(int s, int di, size_t rb, int64_t ratio, int64_t max_rows) {
    Buf b;
    b.di = di;
    b.rb = rb;
    b.ratio = std::max<int64_t>(1, ratio);
    b.max_rows = max_rows;
    b.cap = up((size_t) max_rows * rb);
    void* va = nullptr;
    if (be->vmm_reserve(ids[(size_t) di], b.cap, gran, &va) != BackendError::ok || va == nullptr)
        return nullptr;
    b.va = (uintptr_t) va;
    // (item 9: the conversation owns its K/V's whole-context address space - the Ledger reserves it under
    // the conversation's kv tag, accounting only; the VMM reservation above is the real one.  A refused
    // reserve (a device slot the Ledger cannot hold) leaves the buffer standing, untagged)
    if (ledger != nullptr) (void) ledger->reserve(Where::device, ids[(size_t) di], b.cap, kv_tag(s), &b.res);
    seqs[(size_t) s].b.push_back(std::move(b));
    return (uint8_t*) seqs[(size_t) s].b.back().va;
}

bool ConvArena::fill(int di, size_t bytes) {
    for (size_t n = up(bytes) / gran; n > 0; --n) {
        uint64_t h = 0;
        if (be->vmm_create(ids[(size_t) di], gran, &h) != BackendError::ok || h == 0) return false;
        idle[(size_t) di].push_back(h);
        ++made[(size_t) di];
    }
    return true;
}

size_t ConvArena::give_out(int di, size_t n) {
    auto& pool = idle[(size_t) di];
    const size_t k = std::min(n, pool.size());
    for (size_t i = 0; i < k; ++i) {
        be->vmm_release(pool.back());
        pool.pop_back();
    }
    out[(size_t) di] += k;
    return k;
}

size_t ConvArena::refill(int di, size_t n) {
    size_t& o = out[(size_t) di];
    const size_t k = std::min(n, o);
    size_t made_n = 0;
    for (size_t i = 0; i < k; ++i) {
        uint64_t h = 0;
        if (be->vmm_create(ids[(size_t) di], gran, &h) != BackendError::ok || h == 0) break;
        idle[(size_t) di].push_back(h);
        ++made_n;
    }
    o -= made_n;
    return made_n;
}

bool ConvArena::grow(int s, int64_t tokens, size_t& added) {
    added = 0;
    Seq& q = seqs[(size_t) s];
    if (tokens <= q.tokens) return true;
    if (!can(s, tokens)) return false;
    for (Buf& b : q.b) {
        const size_t want = std::min(b.cap, up(b.bytes_for(tokens))) / gran;
        if (b.h.size() >= want) continue;
        auto& pool = idle[(size_t) b.di];
        const size_t first = b.h.size();
        const size_t run = (want - first) * gran;
        if (cudaSetDevice(ids[(size_t) b.di]) != cudaSuccess) return false;
        while (b.h.size() < want) {
            const uint64_t h = pool.back();
            if (be->vmm_map(ids[(size_t) b.di], (void*) (b.va + b.h.size() * gran), gran, h) !=
                BackendError::ok)
                break;
            pool.pop_back();
            b.h.push_back(h);
        }
        if (b.h.size() != want ||
            be->vmm_set_access(ids[(size_t) b.di], (void*) b.va, first * gran, run) !=
                BackendError::ok ||
            cudaMemset((void*) (b.va + first * gran), 0, run) != cudaSuccess) {
            while (b.h.size() > first) {
                be->vmm_unmap(ids[(size_t) b.di], (void*) (b.va + (b.h.size() - 1) * gran), gran);
                pool.push_back(b.h.back());
                b.h.pop_back();
            }
            return false;
        }
        // (item 9: the run is backed and granted - charge it to the conversation's kv row.  Only a run
        // that stands: a rolled-back one above returns its granules to the pool unrecorded, so the Ledger's
        // backed bytes follow what is really mapped, granule for granule)
        if (ledger != nullptr)
            (void) ledger->note_alloc(Where::device, ids[(size_t) b.di], kNoNode, run, kv_tag(s));
        added += run;
    }
    q.tokens = tokens;
    return true;
}

size_t ConvArena::release(int s) {
    Seq& q = seqs[(size_t) s];
    size_t freed = 0;
    for (Buf& b : q.b) {
        while (!b.h.empty()) {
            be->vmm_unmap(ids[(size_t) b.di], (void*) (b.va + (b.h.size() - 1) * gran), gran);
            idle[(size_t) b.di].push_back(b.h.back());
            b.h.pop_back();
            // (item 9: the granule is unbacked - un-charge the conversation's kv row, pairing the grow's
            // note_alloc granule for granule.  The reservation stands: release() gives the granules back,
            // not the address space, which the destructor frees)
            if (ledger != nullptr)
                ledger->note_free(Where::device, ids[(size_t) b.di], kNoNode, gran, kv_tag(s));
            freed += gran;
        }
    }
    q.tokens = 0;
    return freed;
}

void ConvArena::tail_drop(int di) {
    if (di < 0 || (size_t) di >= tails.size()) return;
    Tail& t = tails[(size_t) di];
    for (size_t i = 0; i < t.h.size(); ++i)
        if (t.h[i] != 0) {
            be->vmm_unmap(ids[(size_t) di], (void*) (t.va + i * gran), gran);
            be->vmm_release(t.h[i]);
        }
    if (t.va != 0) be->vmm_addr_free((void*) t.va, t.bytes);
    t = Tail{};
}

uint8_t* ConvArena::tail_alloc(int di, size_t bytes) {
    if (tails.size() < ids.size()) tails.resize(ids.size());
    tail_drop(di);
    Tail& t = tails[(size_t) di];
    t.bytes = up(bytes);
    void* va = nullptr;
    if (be->vmm_reserve(ids[(size_t) di], t.bytes, gran, &va) != BackendError::ok || va == nullptr) {
        t.va = 0;
        return nullptr;
    }
    t.va = (uintptr_t) va;
    t.h.assign(t.bytes / gran, 0);
    for (size_t i = 0; i < t.h.size(); ++i) {
        uint64_t h = 0;
        if (be->vmm_create(ids[(size_t) di], gran, &h) != BackendError::ok || h == 0 ||
            be->vmm_map(ids[(size_t) di], (void*) (t.va + i * gran), gran, h) != BackendError::ok) {
            if (h != 0) be->vmm_release(h);
            return nullptr;   // (the destructor frees what was made)
        }
        t.h[i] = h;
    }
    if (be->vmm_set_access(ids[(size_t) di], (void*) t.va, 0, t.bytes) != BackendError::ok ||
        cudaSetDevice(ids[(size_t) di]) != cudaSuccess || cudaMemset((void*) t.va, 0, t.bytes) != cudaSuccess) {
        for (size_t i = 0; i < t.h.size(); ++i)
            if (t.h[i] != 0) {
                be->vmm_unmap(ids[(size_t) di], (void*) (t.va + i * gran), gran);
                be->vmm_release(t.h[i]);
                t.h[i] = 0;
            }
        return nullptr;   // (the reservation stays for the destructor's addr_free)
    }
    return (uint8_t*) t.va;
}

bool ConvArena::tail_give(int di, size_t i) {
    Tail& t = tails[(size_t) di];
    if (t.h[i] == 0 ||
        be->vmm_unmap(ids[(size_t) di], (void*) (t.va + i * gran), gran) != BackendError::ok)
        return false;
    idle[(size_t) di].push_back(t.h[i]);
    t.h[i] = 0;
    ++taken_in[(size_t) di];
    return true;
}

bool ConvArena::tail_take_back(int di, size_t i) {
    Tail& t = tails[(size_t) di];
    auto& pool = idle[(size_t) di];
    if (t.h[i] != 0 || pool.empty()) return false;
    const uint64_t h = pool.back();
    if (be->vmm_map(ids[(size_t) di], (void*) (t.va + i * gran), gran, h) != BackendError::ok)
        return false;   // (the handle stays the pool's)
    // (the G16 grant over the reservation's whole backed prefix [0, (i + 1) granules) - the granule's own span
    // as the retry on HIP; the backend's vmm_set_access carries each platform's form.  No zeroing: the caller
    // copies the given granule's bytes in whole, as on CUDA)
    if (be->vmm_set_access(ids[(size_t) di], (void*) t.va, i * gran, gran) != BackendError::ok) {
        be->vmm_unmap(ids[(size_t) di], (void*) (t.va + i * gran), gran);
        return false;
    }
    t.h[i] = h;
    pool.pop_back();
    --taken_in[(size_t) di];
    return true;
}

ConvArena::~ConvArena() {
    if (be == nullptr) return;
    for (size_t di = 0; di < tails.size(); ++di) {
        Tail& t = tails[di];
        for (size_t i = 0; i < t.h.size(); ++i)
            if (t.h[i] != 0) {
                be->vmm_unmap(ids[di], (void*) (t.va + i * gran), gran);
                be->vmm_release(t.h[i]);
            }
        if (t.va != 0) be->vmm_addr_free((void*) t.va, t.bytes);
    }
    for (size_t s = 0; s < seqs.size(); ++s) release((int) s);
    for (Seq& q : seqs)
        for (Buf& b : q.b)
            if (b.va != 0) {
                be->vmm_addr_free((void*) b.va, b.cap);
                // (item 9: the conversation's whole-context address space goes - give the Ledger's
                // reservation back too, so its reserved view does not outlive the pool.  release() above
                // already un-charged the backed granules; a reservation that was never taken (a refused
                // reserve) is a no-op here)
                if (ledger != nullptr) ledger->release(b.res);
            }
    for (auto& p : idle)
        for (uint64_t h : p) be->vmm_release(h);
}

}  // namespace saguaro::mem