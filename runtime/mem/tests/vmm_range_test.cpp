// runtime/mem/tests/vmm_range_test.cpp - VmmRange over gpu::fake's driver surface (ik2-vmm-145 step 2,
// the plan's "what lacks goes into runtime/mem once, with tests over gpu::fake").  The elastic ranges'
// whole path on CPU: open's sizing and refusals, commit's unit lines and its rollback, shrink's
// whole-unit give-back and its refusal honesty, close, the sizing helper's rec-if-usable rule, the
// units-return count - and the two engine shapes the ranges serve, the K / V lockstep (kv_grow's
// commit_all, kv_give_back's give-back and its repair) and the expert pool's whole-cap open with its
// tail's give / take-back (pool_vmm_open, hosted_give, hosted_take, kv_take).  The backend is CudaBackend
// (runtime/mem/src/backend_cuda.cpp, the one source of the CUDA driver-entry and the HIP hipMem* forms)
// over the fake's compat shim, the conv_arena_test pattern - so the ranges' whole path runs on CPU.
// No GPU, no CUDA toolkit, no SAGUARO_* env knobs.
//
//   cmake: vmm_range_test   (registered under MAYA_BUILD_TESTS; no GPU, no CUDA toolkit)

#include "gpu_fake.hpp"

#include "saguaro/mem/vmm_range.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace gf = maya::gpu::fake;
namespace sm = saguaro::mem;

static int checks = 0;
static void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
static constexpr size_t M = 1ull << 20;

// The backend without the family: the interface's additive default refuses every call (backend.hpp), so
// the range's open refuses on it - the Metal build, gfx906 and a HIP build whose ROCm ships no hipMem*
// all behave exactly as before the family existed.
struct BareBackend final : sm::Backend {
    sm::BackendError alloc_device(int, size_t, void** ptr) override {
        *ptr = nullptr;
        return sm::BackendError::ok;
    }
    sm::BackendError free_device(void*) override { return sm::BackendError::ok; }
    sm::BackendError alloc_host(size_t, bool, void** ptr) override {
        *ptr = nullptr;
        return sm::BackendError::ok;
    }
    sm::BackendError free_host(void*) override { return sm::BackendError::ok; }
    sm::BackendError register_host(void*, size_t) override { return sm::BackendError::ok; }
    sm::BackendError unregister_host(void*) override { return sm::BackendError::ok; }
    sm::BackendError mem_get_info(int, size_t* f, size_t* t) override {
        *f = 0;
        *t = 0;
        return sm::BackendError::ok;
    }
    const char* name() const override { return "bare"; }
};

// The sizing backend: the two granularity answers a test picks (the fake's own compat shim answers the
// same figure for MINIMUM and RECOMMENDED, so the rec-if-usable rule is pinned here, where the figures
// are the test's).  Every other call refuses like the additive default.
struct SizingBackend final : sm::Backend {
    size_t gran = 0, rec = 0;
    bool rec_ok = true;
    sm::BackendError alloc_device(int, size_t, void** ptr) override {
        *ptr = nullptr;
        return sm::BackendError::ok;
    }
    sm::BackendError free_device(void*) override { return sm::BackendError::ok; }
    sm::BackendError alloc_host(size_t, bool, void** ptr) override {
        *ptr = nullptr;
        return sm::BackendError::ok;
    }
    sm::BackendError free_host(void*) override { return sm::BackendError::ok; }
    sm::BackendError register_host(void*, size_t) override { return sm::BackendError::ok; }
    sm::BackendError unregister_host(void*) override { return sm::BackendError::ok; }
    sm::BackendError mem_get_info(int, size_t* f, size_t* t) override {
        *f = 0;
        *t = 0;
        return sm::BackendError::ok;
    }
    sm::BackendError vmm_granularity(int, size_t* g) override {
        *g = gran;
        return sm::BackendError::ok;
    }
    sm::BackendError vmm_granularity_recommended(int, size_t* r) override {
        if (!rec_ok) return sm::BackendError::unsupported;
        *r = rec;
        return sm::BackendError::ok;
    }
    const char* name() const override { return "sizing"; }
};

// The flaky wrapper: CudaBackend over the fake with the Nth family call made to fail (1-based; 0: never) -
// the range's error paths run for real: commit's rollback (a run's units back to the unit line), the
// grant's refusal, shrink's stuck unit.  The unwrappable calls (release / addr_free) always pass: the
// range's own cleanup paths ride them.
struct FlakyBackend final : sm::Backend {
    sm::Backend* inner;
    int fail_reserve = 0, fail_create = 0, fail_map = 0, fail_access = 0, fail_unmap = 0;
    int n_reserve = 0, n_create = 0, n_map = 0, n_access = 0, n_unmap = 0;
    explicit FlakyBackend(sm::Backend* b) : inner(b) {}

    sm::BackendError alloc_device(int dev, size_t bytes, void** ptr) override {
        return inner->alloc_device(dev, bytes, ptr);
    }
    sm::BackendError free_device(void* ptr) override { return inner->free_device(ptr); }
    sm::BackendError alloc_host(size_t bytes, bool pinned, void** ptr) override {
        return inner->alloc_host(bytes, pinned, ptr);
    }
    sm::BackendError free_host(void* ptr) override { return inner->free_host(ptr); }
    sm::BackendError register_host(void* ptr, size_t bytes) override {
        return inner->register_host(ptr, bytes);
    }
    sm::BackendError unregister_host(void* ptr) override { return inner->unregister_host(ptr); }
    sm::BackendError mem_get_info(int dev, size_t* f, size_t* t) override {
        return inner->mem_get_info(dev, f, t);
    }
    sm::BackendError vmm_supported(int dev, bool* s) override { return inner->vmm_supported(dev, s); }
    sm::BackendError vmm_granularity(int dev, size_t* g) override { return inner->vmm_granularity(dev, g); }
    sm::BackendError vmm_granularity_recommended(int dev, size_t* r) override {
        return inner->vmm_granularity_recommended(dev, r);
    }
    sm::BackendError vmm_reserve(int dev, size_t bytes, size_t alignment, void** ptr) override {
        if (++n_reserve == fail_reserve) {
            if (ptr != nullptr) *ptr = nullptr;
            return sm::BackendError::out_of_memory;
        }
        return inner->vmm_reserve(dev, bytes, alignment, ptr);
    }
    sm::BackendError vmm_addr_free(void* ptr, size_t bytes) override { return inner->vmm_addr_free(ptr, bytes); }
    sm::BackendError vmm_create(int dev, size_t bytes, uint64_t* handle) override {
        if (++n_create == fail_create) {
            if (handle != nullptr) *handle = 0;
            return sm::BackendError::out_of_memory;
        }
        return inner->vmm_create(dev, bytes, handle);
    }
    sm::BackendError vmm_release(uint64_t handle) override { return inner->vmm_release(handle); }
    sm::BackendError vmm_map(int dev, void* ptr, size_t bytes, uint64_t handle) override {
        if (++n_map == fail_map) return sm::BackendError::unknown;
        return inner->vmm_map(dev, ptr, bytes, handle);
    }
    sm::BackendError vmm_unmap(int dev, void* ptr, size_t bytes) override {
        if (++n_unmap == fail_unmap) return sm::BackendError::unknown;
        return inner->vmm_unmap(dev, ptr, bytes);
    }
    sm::BackendError vmm_set_access(int dev, void* base, size_t off, size_t bytes) override {
        if (++n_access == fail_access) return sm::BackendError::unknown;
        return inner->vmm_set_access(dev, base, off, bytes);
    }
    const char* name() const override { return inner->name(); }
};

// the granule's host bytes behind a mapped VA (the fake's resolve: what the chunk stands for).  A
// unit's bytes resolve through its own mapping, never from the reservation's base.
static const unsigned char* host_of(const void* va) {
    return static_cast<const unsigned char*>(gf::vmm_resolve(va));
}

static bool run_mapped(const uint8_t* base, size_t bytes) {
    for (size_t off = 0; off < bytes; off += 4096)
        if (host_of(base + off) == nullptr) return false;
    return true;
}

static bool run_unmapped(const uint8_t* base, size_t bytes) {
    for (size_t off = 0; off < bytes; off += 4096)
        if (host_of(base + off) != nullptr) return false;
    return true;
}

int main() {
    // ---- the shape: one 256 MiB card, the fake's 2 MiB VMM granule (128 granules of room)
    gf::Config c;
    c.vram_bytes = 256 * M;
    c.device_count = 1;
    gf::configure(c);
    std::unique_ptr<sm::Backend> real(sm::make_cuda_backend());

    // ---- the sizing helper: rec where usable, else the granule; 0 where there is no virtual memory
    {
        const sm::VmmSizing s = sm::vmm_sizing(real.get(), 0);
        check(s.gran == 2 * M && s.rounding == 2 * M, "sizing: the fake's granule, its recommendation the same");
        const sm::VmmSizing none = sm::vmm_sizing(nullptr, 0);
        check(none.gran == 0 && none.rounding == 0, "sizing: a null backend has no figures");
        BareBackend bare;
        check(sm::vmm_sizing(&bare, 0).gran == 0, "sizing: a backend without the family answers 0");
        SizingBackend sb;
        sb.gran = 4096;
        sb.rec = 8192;
        check(sm::vmm_sizing(&sb, 0).rounding == 8192, "sizing: the recommendation where it is usable");
        sb.rec = 6144;   // not a power of two
        check(sm::vmm_sizing(&sb, 0).rounding == 4096, "sizing: a non-power-of-two recommendation falls back");
        sb.rec = 2048;   // below the granule
        check(sm::vmm_sizing(&sb, 0).rounding == 4096, "sizing: a finer recommendation falls back");
        sb.rec = 0;
        sb.rec_ok = false;
        check(sm::vmm_sizing(&sb, 0).rounding == 4096, "sizing: a refused recommendation falls back");
        sb.gran = 0;
        check(sm::vmm_sizing(&sb, 0).gran == 0, "sizing: granule 0 is no virtual memory");
        check(std::strcmp(sm::vmm_api_name(), "CUDA virtual memory") == 0, "the family's name (this build)");
    }

    // ---- open: the refusals first (a null backend, a backend without the family)
    {
        sm::VmmRange r;
        std::string err;
        check(!r.open(nullptr, 0, 8 * M, 2 * M, err) && !err.empty(), "open refuses without a backend");
    }
    {
        sm::VmmRange r;
        BareBackend bare;
        std::string err;
        check(!r.open(&bare, 0, 8 * M, 2 * M, err), "open refuses a backend without the family");
        check(err.find("no virtual memory management") != std::string::npos, "the refusal says why");
        check(r.base == 0 && r.cap == 0, "the refused open stands at nothing");
    }

    // ---- open's shape: the unit lines, the cap, the grant list
    {
        sm::VmmRange r;
        std::string err;
        check(r.open(real.get(), 0, 5 * M, 2 * M, err), "open reserves the ceiling's range");
        check(r.gran == 2 * M && r.align == 2 * M, "the granule and the alignment are the sizing's");
        check(r.unit == 2 * M && r.cap == 6 * M, "the unit is the caller's figure, the cap a whole number of units");
        check(r.base != 0 && r.ptr() == (uint8_t*) r.base, "the base stands and ptr() reads it");
        check(r.mapped == 0 && r.units.empty(), "nothing is backed yet");
        check(r.grant_devs.size() == 1 && r.grant_devs[0] == 0, "the grant is this GPU's (the fake has no peers)");
        r.close();
        check(r.base == 0 && r.cap == 0 && r.unit == 0 && r.mapped == 0, "close stands the range at nothing");
    }
    {
        sm::VmmRange r;
        std::string err;
        check(r.open(real.get(), 0, 5 * M, 0, err), "open with no unit figure: the rounding itself is the unit");
        check(r.unit == 2 * M, "the unit is the rounding");
        r.close();
        check(r.open(real.get(), 0, 5 * M, 3 * M, err), "open with a figure between the unit lines");
        check(r.unit == 4 * M && r.cap == 8 * M, "the unit rounds up to the alignment, the cap to the unit");
        check(r.round_unit(3 * M) == 4 * M && r.round_unit(4 * M) == 4 * M, "round_unit walks unit lines");
        r.close();
    }

    // ---- commit: the unit lines, idempotence, the clamp, the bytes standing behind the prefix
    {
        sm::VmmRange r;
        std::string err;
        check(r.open(real.get(), 0, 8 * M, 2 * M, err), "open");
        check(r.commit(3 * M, err), "commit takes the chunks the request reaches");
        check(r.mapped == 4 * M, "the commit rounds up to the unit line");
        check(run_mapped(r.ptr(), 4 * M), "the committed prefix resolves to the fake's chunks");
        check(run_unmapped(r.ptr() + 4 * M, 4 * M), "the free rest of the ceiling stands unbacked");
        check(r.commit(3 * M, err) && r.mapped == 4 * M, "a commit at or below `mapped` no-ops");
        check(r.commit(100 * M, err) && r.mapped == 8 * M, "a commit past the cap clamps to it");
        check(run_mapped(r.ptr(), 8 * M), "the whole cap resolves");
        // the bytes are the chunk's: a write through the resolve stands (what the engine's memset at the
        // commit and the kernels' rows read)
        unsigned char* hg = const_cast<unsigned char*>(host_of(r.ptr()));
        check(hg != nullptr, "the first unit resolves");
        std::memset(hg, 0xAB, 4096);
        check(host_of(r.ptr())[0] == 0xAB, "the chunk's bytes are real memory");
        const uint8_t* pb = r.ptr();
        r.close();
        check(r.base == 0 && r.cap == 0 && run_unmapped(pb, 8 * M),
              "close after a full commit unmaps everything and stands at nothing");
    }

    // ---- commit's rollback: a create / a map / a grant refused returns this call's units, the earlier
    //      commit stands, and `mapped` stays honest at the unit line
    {
        gf::configure(c);
        FlakyBackend fb(real.get());
        sm::VmmRange r;
        std::string err;
        check(r.open(&fb, 0, 8 * M, 2 * M, err), "open over the flaky backend");
        check(r.commit(2 * M, err), "the first unit commits");
        fb.fail_create = 2;   // the second create (the first unit's was create 1)
        check(!r.commit(6 * M, err) && !err.empty(), "the refused create ends the commit");
        check(r.mapped == 2 * M, "the rollback returned this call's units to the line");
        check(run_mapped(r.ptr(), 2 * M) && run_unmapped(r.ptr() + 2 * M, 6 * M),
              "the earlier commit stands, the refused run's bytes are gone");
        fb.fail_create = 0;
        fb.fail_map = 2;
        check(!r.commit(6 * M, err), "the refused map ends the commit");
        check(r.mapped == 2 * M && run_mapped(r.ptr(), 2 * M), "the rollback follows the map's refusal too");
        fb.fail_map = 0;
        fb.fail_access = 2;   // (the first commit's grant was access 1; this commit's is access 2)
        check(!r.commit(6 * M, err), "the refused grant ends the commit");
        check(r.mapped == 2 * M && run_mapped(r.ptr(), 2 * M) && run_unmapped(r.ptr() + 2 * M, 6 * M),
              "the refused grant's units come back whole");
        r.close();
    }

    // ---- commit on a full card: the refusal leaves the books whole and the earlier commit stands
    {
        gf::Config small = c;
        small.vram_bytes = 6 * M;   // three 2 MiB units of room
        gf::configure(small);
        sm::VmmRange r;
        std::string err;
        check(r.open(real.get(), 0, 16 * M, 2 * M, err), "open on the small card");
        check(r.commit(4 * M, err), "the first two units land");
        check(!r.commit(16 * M, err), "the third unit's create is refused: the card is full");
        check(err.find("out of device memory") != std::string::npos, "the refusal says the card is out");
        check(r.mapped == 4 * M && run_mapped(r.ptr(), 4 * M), "the earlier commit stands, the refused run is back");
        r.close();
        gf::configure(c);
    }

    // ---- shrink: whole units top-down, the count follows, the units-return counts
    {
        gf::configure(c);
        const size_t u0 = sm::vmm_units_returned().load();
        sm::VmmRange r;
        std::string err;
        check(r.open(real.get(), 0, 8 * M, 2 * M, err), "open");
        check(r.commit(8 * M, err), "the whole cap commits");
        check(r.shrink(4 * M, err), "the give-back takes the tail");
        check(r.mapped == 4 * M && run_mapped(r.ptr(), 4 * M) && run_unmapped(r.ptr() + 4 * M, 4 * M),
              "the tail's units are gone, the prefix stands");
        check(sm::vmm_units_returned().load() == u0 + 2, "two whole units returned");
        check(r.shrink(3 * M, err) && r.mapped == 4 * M, "a shrink rounding up to `mapped` is a no-op");
        check(r.shrink(100 * M, err) && r.mapped == 4 * M, "a shrink past the cap is a no-op");
        check(r.shrink(0, err), "the last give-back takes the prefix");
        check(r.mapped == 0 && run_unmapped(r.ptr(), 8 * M), "everything is back to the driver");
        check(sm::vmm_units_returned().load() == u0 + 4, "four whole units returned");
        r.close();
        check(r.shrink(0, err), "a closed range's shrink is a no-op");
    }

    // ---- shrink's refusal: the stuck unit stays mapped and counted, the walk stops, the retry lands
    {
        gf::configure(c);
        const size_t u0 = sm::vmm_units_returned().load();
        FlakyBackend fb(real.get());
        sm::VmmRange r;
        std::string err;
        check(r.open(&fb, 0, 4 * M, 2 * M, err), "open");
        check(r.commit(4 * M, err), "two units commit");
        fb.fail_unmap = 1;
        check(!r.shrink(0, err) && !err.empty(), "the refused unmap stops the give-back");
        check(r.mapped == 4 * M, "`mapped` stays honest: the stuck unit and above stay counted");
        check(run_mapped(r.ptr(), 4 * M), "the stuck unit's bytes are still there");
        check(sm::vmm_units_returned().load() == u0, "nothing was counted returned");
        fb.fail_unmap = 0;
        check(r.shrink(0, err), "the retry lands once the driver takes the unmap");
        check(r.mapped == 0 && run_unmapped(r.ptr(), 4 * M), "everything is back");
        check(sm::vmm_units_returned().load() == u0 + 2, "the two units count now");
        r.close();
    }

    // ---- the engine's K / V lockstep (kv_grow's commit_all, kv_give_back's give-back and its repair):
    //      two ranges per visit committing in step, the give-back's refusal on one repaired by the
    //      commit-back-to-`still` (the landed ranges take their tails back at the same addresses), and
    //      the count floored at what every range fully maps when a repair cannot
    {
        gf::configure(c);
        FlakyBackend fb(real.get());
        struct KvVma {
            sm::VmmRange k, v;
        };
        std::vector<KvVma> vvma;
        std::string err;
        for (int i = 0; i < 2; ++i) {
            KvVma r;
            check(r.k.open(&fb, 0, 8 * M, 2 * M, err) && r.v.open(&fb, 0, 8 * M, 2 * M, err),
                  "both of a visit's ranges open");
            vvma.push_back(std::move(r));
            check(vvma.back().k.base != 0 && vvma.back().v.base != 0, "the move left the ranges standing");
        }
        auto commit_all = [&](size_t bytes) {
            for (auto& r : vvma)
                if (!r.k.commit(bytes, err) || !r.v.commit(bytes, err)) return false;
            return true;
        };
        check(commit_all(4 * M), "the grow commits both ranges of every visit");
        check(vvma[0].k.mapped == 4 * M && vvma[1].v.mapped == 4 * M, "in lockstep");
        // the give-back: one range's unmap refused (the driver's answer is not discarded), the repair
        // commits the landed ranges back up to what the refused one still maps
        fb.fail_unmap = 1;
        bool refused = false;
        size_t still = 0;
        for (auto& r : vvma) {
            if (!r.k.shrink(2 * M, err)) refused = true;
            if (!r.v.shrink(2 * M, err)) refused = true;
            still = std::max(still, std::max(r.k.mapped, r.v.mapped));
        }
        check(refused && still == 4 * M, "the refusal leaves a range above the line");
        check(vvma[0].k.mapped == 4 * M && vvma[0].v.mapped == 2 * M && vvma[1].k.mapped == 2 * M,
              "the refused range holds its tail, the others gave");
        for (auto& r : vvma) {
            check(r.k.commit(still, err) && r.v.commit(still, err), "the repair puts the pages back under the count");
        }
        size_t least = still;
        for (auto& r : vvma) least = std::min(least, std::min(r.k.mapped, r.v.mapped));
        check(least == still, "every range maps the counted chunks after the repair");
        // the retry lands: every range gives the tail back
        fb.fail_unmap = 0;
        for (auto& r : vvma) {
            check(r.k.shrink(2 * M, err) && r.v.shrink(2 * M, err), "the give-back lands everywhere");
            check(r.k.mapped == 2 * M && r.v.mapped == 2 * M, "every visit stands at the keep line");
        }
        check(run_mapped(vvma[0].k.ptr(), 2 * M) && run_unmapped(vvma[0].k.ptr() + 2 * M, 2 * M),
              "the keep line's bytes stand, the tail's are gone");
        for (auto& r : vvma) {
            r.k.close();
            r.v.close();
        }
    }

    // ---- the expert pool's shape (pool_vmm_open, hosted_give, hosted_take, kv_take): the whole cap
    //      commits at the load in 64 MiB units, the tail gives back, the take commits it back at the
    //      same addresses
    {
        gf::configure(c);
        sm::VmmRange resv;
        std::string err;
        const size_t pool_b = 128 * M;   // two 64 MiB units
        check(resv.open(real.get(), 0, pool_b, (size_t) 64 << 20, err), "the pool's range opens");
        check(resv.unit == 64 * M && resv.cap == pool_b, "the unit is 64 MiB, the cap whole units");
        check(resv.commit(resv.cap, err), "the whole cap commits at the load (the batch 6's one commit)");
        check(resv.mapped == pool_b && run_mapped(resv.ptr(), pool_b), "the pool's bytes stand");
        // the give-back: the tail unit goes back to the driver (kv_take / hosted_give's shape)
        check(resv.shrink(64 * M, err), "the tail gives back");
        check(resv.mapped == 64 * M && run_mapped(resv.ptr(), 64 * M) && run_unmapped(resv.ptr() + 64 * M, 64 * M),
              "the head stands, the tail is the driver's again");
        // the take: commit back to the load's size at the same addresses (hosted_take)
        check(resv.commit(pool_b, err), "the take commits back");
        check(resv.mapped == pool_b && run_mapped(resv.ptr(), pool_b), "the pool stands at its load's size");
        // the give-way's fallback: close leaves the pool the plain-allocation answer (base 0)
        resv.close();
        check(resv.base == 0, "a closed pool's range is the plain-allocation answer");
    }

    // ---- the move: the source stands at nothing, so its destructor cannot close the range twice
    {
        sm::VmmRange a;
        std::string err;
        check(a.open(real.get(), 0, 4 * M, 2 * M, err), "open");
        check(a.commit(4 * M, err), "commit");
        sm::VmmRange b(std::move(a));
        check(a.base == 0 && a.cap == 0 && a.unit == 0 && a.be == nullptr, "the moved-from range stands at nothing");
        check(b.base != 0 && b.mapped == 4 * M && run_mapped(b.ptr(), 4 * M), "the target carries the range");
        b.close();
    }

    std::printf("vmm_range_test: %d checks OK\n", checks);
    return 0;
}