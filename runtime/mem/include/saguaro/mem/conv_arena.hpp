// runtime/mem/include/saguaro/mem/conv_arena.hpp - ConvArena: the card's per-conversation K/V pool -
// the arena's conversation extension (PLAN-ds4-elastic-arena-145 step 1; ref/MAP-ds4.md 2.4's three
// pieces the arena lacked - the per-conversation reservations over fixed VA windows, the tail
// give-backs to the experts, the partial-group granule shapes - and 3's step 2: what the arena lacked,
// here once, its tests with it, runtime/mem/tests/conv_arena_test.cpp).
//
// The mechanics are DeepSeek's elastic KV pool's, proven on the cards (hy4's G12/G15/G16 sweeps ran
// through it; src/ds4/ds4_elastic.hpp was its home until this plan's step 2 deleted it): every
// conversation's compressed KV and index keys are virtual reservations of their whole context, backed
// from their start a granule at a time as the conversation writes it, out of a pool of granules made
// at load (before the experts take the rest of VRAM) and grown with the tail slots the cards give
// back.  The addresses never move - a reservation's VA stands for the whole context for as long as
// the conversation's buffer does (the arena's own claim, device_arena.hpp:13-15); what moves is the
// memory under them.
//
// The driver's virtual-memory calls are the runtime's, not the pool's (MANAGER RULING 12-21 Q3;
// DESIGN-p7-ds4 piece 1: "the mem backend owns the VMM calls ... not a second implementation"): the
// pool holds a saguaro::mem::Backend* (the engine seats make_cuda_backend() at its open) and calls
// its VMM family - vmm_granularity / vmm_reserve / vmm_create / vmm_map / vmm_set_access / vmm_unmap /
// vmm_release / vmm_addr_free.  CudaBackend's implementation (runtime/mem/src/backend_cuda.cpp, the
// one source of the CUDA driver-entry and the HIP hipMem* forms) carries the shapes the pool ran
// with: the CUDA driver-entry form (cuMemAddressReserve / cuMemCreate / cuMemMap / cuMemSetAccess &
// co. through the runtime's entry-point query, no link to libcuda) and HIP's own hipMem* API with
// hy4's G12/G15/G16 rules (the granule floor over hip_alloc_step, the whole-backed-prefix grant, the
// per-process remembered grant form - runtime/mem's vmm_step.hpp's pure arithmetic beside it).  The
// pool keeps the policy - the granule pool, the per-conversation reservations, the tail give-back -
// and the zeroing (cudaMemset through the compat shim, one source for CUDA and HIP; the raw calls
// live in the .cpp beside the family's own, and runtime/mem is the ledger's own home -
// tools/lint/raw_alloc.py's boundary - so they are where MEM-1 puts them).  Where the backend refuses
// the family or a card's driver does not manage virtual memory, vmm_granularity answers 0, init
// refuses, and every conversation's KV is allocated whole, as it always was (the caller's NOTE is the
// one message) - on HIP too, whether or not that ROCm ships hipMem*.
//
// The Ledger (fix pass 3, item 9; DESIGN piece 2, "conv-owned K/V with kv/conv ledger tags"): a
// conversation's K/V is charged to the conversation under Owner::kv and the conversation's id (kv_tag:
// the pool's slot IS the conversation, and kNoConv is 0, so the id is slot + 1), its whole-context VA
// is reserved under the same tag, and a backed granule's note_alloc pairs its release's note_free
// granule for granule - the table's "backed" figure IS what the pool has physically backed and nothing
// else (device_arena.hpp:52-55's reason).  Observe-only, as the route is: the pool makes the VMM
// calls through the backend and records them here, nothing is admitted on the Ledger.  A null Ledger:
// no tagging, the pool's own books stand.
//
// Threading: as the pool it replaces - the caller's thread owns the pool (the engine's load and its
// quiet points); nothing here locks and nothing throws: every failure is a false and a null, and the
// books (audit) say where every granule stands.
#pragma once

#include "saguaro/mem/backend.hpp"
#include "saguaro/mem/ledger.hpp"
#include "saguaro/mem/types.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace saguaro::mem {

// The card's per-conversation K/V pool: conversations reserve their whole context's VA up front, the
// pool backs them a granule at a time out of its idle list (made at load, grown with the tails' given
// granules), and a conversation's release returns its granules to that list for the next to take.
class ConvArena {
public:
    // One conversation's rows of one source on one device: rows [0, rows(tokens)) backed.
    struct Buf {
        int di = 0;
        uintptr_t va = 0;
        size_t cap = 0, rb = 0;   // its reservation's bytes; a row's
        int64_t ratio = 1, max_rows = 0;
        std::vector<uint64_t> h;   // granule i -> its handle
        // The Ledger's reservation of this buffer's whole-context VA (item 9: the conversation owns its
        // K/V's address space as well as its backed granules).  Reserved in add() under the conversation's
        // kv tag, released in the destructor when the address space goes; it stands while the buffer does
        // (release() gives the granules back, not the reservation).  Live only when the pool holds a Ledger.
        Reservation res;
        // (MAP 2.4's partial-group granule shape: a row every `ratio` positions - the compressor's ring -
        // capped at the context's `max_rows` rows; the granules back that many rows' bytes, rounded to the
        // granule by up().)
        size_t bytes_for(int64_t tokens) const {
            const int64_t rows = std::min<int64_t>(max_rows, tokens / ratio + 1);
            return (size_t) rows * rb;
        }
    };
    struct Seq {
        std::vector<Buf> b;
        int64_t tokens = 0;   // what every buffer backs
    };
    // DS4_ELASTIC_TAKE: a card's expert tail in granules of its own (Tail::h[i]: 0 while given to the
    // conversations).  The tail is the experts' room at load; its granules are the pool's reserve the
    // conversations grow into (tail_give) and the experts take back when they return (tail_take_back).
    struct Tail {
        uintptr_t va = 0;
        size_t bytes = 0;
        std::vector<uint64_t> h;
    };

    std::vector<int> ids;                                        // [device index] the GPU
    std::vector<std::vector<uint64_t>> idle;  // [device index] granules no buffer holds
    std::vector<size_t> made;                                    // [device index] granules made at load
    std::vector<size_t> taken_in;                                // [device index] tail granules given to it (DS4_ELASTIC_TAKE)
    // (DS4_HOST_GIVE_WAY: the granules given to the driver - give_out released them (their handles are gone; the
    // driver's memory stands for the host's own allocations) and refill made their handles again.  A count of the
    // pool's books: audit() and held_dev() include it, so a granule is in one place only - the free list, a
    // conversation's buffer, or the driver's hands)
    std::vector<size_t> out;                                     // [device index] granules given to the driver
    std::vector<Seq> seqs;                                       // [conversation] (0: none - its own memory)
    size_t gran = 0;
    Backend* be = nullptr;   // the runtime's backend: the VMM family (init refuses without one)
    // The Ledger the conversations' K/V is charged to (item 9's conversation-owned K/V).  Null: no tagging
    // (the pool's own books stand).  The engine seats mem_route::ledger() at init; the CPU test seats a fresh
    // Ledger and reads the per-conversation rows back.  Observe-only, as the route is.
    Ledger* ledger = nullptr;
    std::vector<Tail> tails;   // [device index] (va 0: a plain allocation, nothing taken)

    // The tag a conversation's K/V is charged under: Owner::kv (MEM-6: "charged once, to the conversation")
    // and the conversation's id.  The pool's slot s IS the conversation (slot 0 is conversation 0, a real
    // backed conversation, and kNoConv is 0, so the id is s + 1: slot 0's K/V would otherwise carry kNoConv
    // and get no per-conversation row of its own).
    Tag kv_tag(int s) const {
        Tag t;
        t.owner = Owner::kv;
        t.conv = (ConvId)s + 1;
        return t;
    }

    size_t up(size_t b) const { return (b + gran - 1) / gran * gran; }

    // ---- the reservations and the pool (the driver's calls: defined in runtime/mem/src/conv_arena.cpp) ----

    // The devices' common granule (0: no virtual memory on one of them - the caller allocates as before).
    // `ledger` (null: no tagging) is where the conversations' K/V is charged - item 9's conversation-owned
    // K/V; the engine seats mem_route::ledger(), the CPU test a fresh Ledger.
    bool init(const std::vector<int>& dev_ids, int n_seqs, Backend* backend, Ledger* ledger_param = nullptr);

    // Conversation s's buffer for `max_rows` rows of rb bytes (one row every `ratio` positions) on device
    // di: its address, nothing backed yet (0: no address space).  The reservation asks the granule as its
    // alignment - the shape this pool's CUDA branch ran before, which CudaBackend passes to
    // cuMemAddressReserve; the HIP implementation reserves at alignment 0 whatever it is asked (the proven
    // shape - backend_cuda.cpp).
    uint8_t* add(int s, int di, size_t rb, int64_t ratio, int64_t max_rows);

    // Device di's pool: `bytes` more, in granules (false: the device has no more memory).  Made at load,
    // before the experts take the rest of VRAM - the load-order trick the pool rests on (MAP 2.4).
    bool fill(int di, size_t bytes);

    // (DS4_HOST_GIVE_WAY) Device di gives up to n of its free granules to the driver: each is released (its
    // handle is gone - the driver's memory stands for the caller's own allocations, as the model host's
    // conversation regions are).  out[di] counts what the driver holds; the books (audit, held_dev) follow.
    // The granules given: fewer than asked where the free list is shorter.
    size_t give_out(int di, size_t n);

    // (DS4_HOST_GIVE_WAY) Device di makes its given-out granules again: up to n of them, at most what the
    // driver holds (out[di] - a granule the driver does not hold has no handle to make again).  Each created
    // handle stands in the free list for one given granule; out[di] follows down.  A create that fails stops
    // the rest (the handles made stand in the free list, as fill's refusal leaves its own); the granules made.
    size_t refill(int di, size_t n);

    // Conversation s backed to `tokens` positions, its new granules zeroed (false: a device's pool is short
    // or a call failed - a buffer's run of this grow is all or nothing, its fresh granules back in the free
    // list, so no mapped-but-ungranted row is left for a kernel to fault on; an earlier buffer's growth
    // stays, as on the CUDA branch before).  ONE grant per freshly mapped run over the reservation's whole
    // backed prefix - the backend's vmm_set_access carries each platform's form (CUDA the run's own span,
    // HIP hy4's G16 prefix-first with the run's own span as the retry and the form a driver takes remembered
    // per process) - then the run's fresh bytes zeroed with the blocking kind (every engine stream here is
    // non-blocking, so the wait is what guarantees the bytes are zero when a kernel first names them; the
    // handles are reused across conversations, so a granule re-mapped to another conversation is zeroed
    // before it stands under that conversation's rows).
    bool grow(int s, int64_t tokens, size_t& added);

    // Every granule of conversation s back to its pool (the caller has nothing in flight that reads it).
    size_t release(int s);

    // ---- the tail give-back (DS4_ELASTIC_TAKE; the driver's calls: conv_arena.cpp) --------------------------

    // Device di's tail: `bytes` of address space, every granule backed and zeroed (null: no memory / no
    // address space).  ONE grant over the whole tail - every granule stands mapped and the run starts at the
    // reservation's own base (the backend's vmm_set_access: CUDA the whole span, HIP hy4's G16 from the
    // base) - then the whole tail zeroed with the blocking kind.  A second call for one device drops the tail
    // it replaces first (tail_drop), or the second call overwrites the first's books and leaks both.
    uint8_t* tail_alloc(int di, size_t bytes);

    // Tail granule i of device di to the conversations' pool (the caller: nothing in flight reads it).
    bool tail_give(int di, size_t i);

    // A free granule of the pool back into tail granule i (its bytes as they were left: the caller copies
    // them in).
    bool tail_take_back(int di, size_t i);

    // (DS4_HOST_GIVE_WAY unit 2 step 4) The tail goes whole: its granules unmapped and released, its
    // reservation freed, the record reset - the device's free memory follows back.  Granules already given
    // to the free list (t.h[i] == 0, counted in taken_in) stand: they are the pool's now and the books
    // follow them.
    void tail_drop(int di);

    ~ConvArena();

    // ---- the books (pure reads of the pool's own tables) ----------------------------------------------------

    // Granules device di still lacks for conversation s to back `tokens`.
    size_t lack(int s, int di, int64_t tokens) const {
        size_t n = 0;
        for (const Buf& b : seqs[(size_t) s].b)
            if (b.di == di) {
                const size_t want = std::min(b.cap, up(b.bytes_for(tokens))) / gran;
                if (want > b.h.size()) n += want - b.h.size();
            }
        return n;
    }
    bool can(int s, int64_t tokens) const {
        for (size_t di = 0; di < ids.size(); ++di)
            if (lack(s, (int) di, tokens) > idle[di].size()) return false;
        return true;
    }
    size_t held(int s) const {
        size_t n = 0;
        for (const Buf& b : seqs[(size_t) s].b) n += b.h.size() * gran;
        return n;
    }
    size_t idle_bytes() const {
        size_t n = 0;
        for (const auto& p : idle) n += p.size() * gran;
        return n;
    }
    size_t made_bytes() const {
        size_t n = 0;
        for (size_t m : made) n += m * gran;
        return n;
    }
    // What the pool owns now: its own granules and the tails' given to it; what the conversations hold of it.
    size_t total_bytes() const {
        size_t n = made_bytes();
        for (size_t m : taken_in) n += m * gran;
        return n;
    }
    // The granules di's side holds: what its conversations' buffers hold, and what the driver holds for it
    // (give_out's - DS4_HOST_GIVE_WAY: a given granule is the conversations' through the host's own
    // allocations).
    size_t held_dev(int di) const {
        size_t n = 0;
        for (const Seq& q : seqs)
            for (const Buf& b : q.b)
                if (b.di == di) n += b.h.size();
        if (di >= 0 && di < (int) out.size()) n += out[(size_t) di];
        return n;
    }
    // The books against the granules (empty: they agree): per device, owned = idle + held by the
    // conversations; and every handle in one place only - a tail's mapped granules, a conversation's, the
    // free list.
    std::string audit() const {
        std::string err;
        std::vector<uint64_t> all;
        for (size_t di = 0; di < ids.size(); ++di) {
            const size_t own = made[di] + taken_in[di], held = held_dev((int) di);
            if (idle[di].size() + held != own)
                err += " dev " + std::to_string(ids[di]) + ": owns " + std::to_string(own) + " granules, " +
                       std::to_string(idle[di].size()) + " free + " + std::to_string(held) + " held;";
            all.insert(all.end(), idle[di].begin(), idle[di].end());
        }
        for (const Seq& q : seqs)
            for (const Buf& b : q.b) all.insert(all.end(), b.h.begin(), b.h.end());
        for (const Tail& t : tails)
            for (uint64_t h : t.h)
                if (h != 0) all.push_back(h);
        std::sort(all.begin(), all.end());
        for (size_t i = 1; i < all.size(); ++i)
            if (all[i] == all[i - 1]) {
                err += " a granule in two places;";
                break;
            }
        return err;
    }
};

}  // namespace saguaro::mem