// runtime/mem/include/saguaro/mem/vmm_range.hpp - VmmRange: an address range on one GPU with the
// driver's virtual memory behind a growing prefix of it (ik2-vmm-145 step 2; src/ik2/ik2_vmm.hpp's
// Range - the elastic K / V of the global layers and the expert pools' reclaimable tails - moved
// here once, its engine deleted in the same step's engine commit).  The whole ceiling's range is
// reserved at the load, unit-sized pieces of VRAM stand behind the committed positions, and a
// request commits more of the range (in position order, between its passes - never inside a kernel)
// before it writes past what is committed.  The base pointer never moves, so the kernels' row
// addressing and the recorded CUDA graphs stay valid.
//
// The driver's virtual-memory calls are the runtime's, not the range's (MANAGER RULING 12-21 Q3;
// DESIGN-p7-ds4 piece 1): the range holds a saguaro::mem::Backend* (the engine seats
// make_cuda_backend() once at its load, as src/ds4's engine seats it at el_open, ds4_model.cu) and
// calls its VMM family - vmm_supported / vmm_granularity / vmm_granularity_recommended /
// vmm_reserve / vmm_create / vmm_map / vmm_set_access / vmm_unmap / vmm_release / vmm_addr_free.
// CudaBackend's implementation (runtime/mem/src/backend_cuda.cpp, the one source of the CUDA
// driver-entry and the HIP hipMem* forms) carries the shapes the ranges ran with: the CUDA
// driver-entry form (cuMemAddressReserve / cuMemCreate / cuMemMap / cuMemSetAccess & co. through
// the runtime's entry-point query, no link to libcuda) and HIP's own hipMem* API with hy4's
// G12/G15/G16 rules (vmm_step.hpp's pure arithmetic beside it).  Where the backend refuses the
// family or a card's driver does not manage virtual memory, vmm_granularity answers 0, open
// refuses, and the engine keeps the plain allocation it makes without a range (its one stderr line
// at the load) - on HIP too, whether or not that ROCm ships hipMem*.
//
// The unit shape (the card rows 11-28 / 11-29's batch 6, kept): ONE physical allocation PER UNIT -
// a unit is the caller's figure (the K / V chunk, 64 MiB for the pools) rounded to the granularity
// the backing pages agree with (vmm_sizing's rounding) - mapped whole at its own offset, the handle
// KEPT until the give-back (the ConvArena's shape, the one the runtime's cards proved: unmapping a
// unit and releasing its handle gives the driver's memory back, which is what the give-back is
// for), and a grant per commit run over the freshly mapped span - one family call per device that
// may reach the range (the family's grant names one device per call; CUDA grants this GPU and every
// GPU that can reach it, as cudaMalloc's memory with peer access on; HIP's grant is this device's
// alone, the shape ik2's HIP branch ran).  commit's failure unmaps this call's units and says why;
// shrink's refusal stops the walk with `mapped` honest at a unit line; a refusal never reads as a
// give-back (the merge review 11-28's MEDIUM, the batch 6's A/B: the driver's own words ride the
// backend's refusal lines on HIP - hip_why - and the unit count rides vmm_units_returned()).
//
// What the range does NOT do: it does not zero.  cuMemCreate / hipMemCreate document no zeroing
// (cudaMalloc explicitly does not initialize) - the engine memsets each freshly committed span at
// the commit (ik2_main.cu's kv_grow), which is what makes an unwritten row read as zero, as the
// DEPTH test needs.  And it carries no Ledger and no give-way ask: the engine's kv_relief walk
// (context-wins-over-caches) is the engine's, over the ranges' commit / shrink.
//
// Threading: as the pool it replaces - the caller's thread owns the range (the engine's load and its
// quiet points between requests); nothing here locks and nothing throws: every failure is a false
// and an err string.
#pragma once

#include "saguaro/mem/backend.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace saguaro::mem {

// The device's VMM figures for a caller that sizes its chunks before opening a range:
//   gran     - the backend's granule (0: this device does not manage virtual memory)
//   rounding - the granularity a unit rounds to: the driver's RECOMMENDED where it reports a usable
//              one (at least `gran` and a power of two), else `gran`.  The reservation asks this as
//              its alignment on CUDA (the HIP reservation is at alignment 0 whatever it is asked -
//              the backend's proven shape), and the engine's chunk sizing rounds to it too, so the
//              chunk and the unit it is allocated in are one figure (the merge review 11-29's NIT:
//              a chunk rounding finer than the alignment a reservation keeps can land a commit on a
//              VA the backing pages disagree with)
struct VmmSizing {
    size_t gran = 0;
    size_t rounding = 0;
};

// The figures for `dev` over the family (null backend: {0, 0}).  gran is the backend's answer
// (CUDA the driver's MINIMUM; HIP hy4's G15 2 MiB floor over it - vmm_step.hpp's hip_alloc_step);
// rounding applies the rec-if-usable-else-gran rule to the family's two answers, the one rule the
// ik2 engine's granule_rounding ran (its raw-minimum fallback becoming the G15 floor here: on every
// driver measured on a card the two are the same figure, and where they differ the floor is the
// safe one - vmm_step.hpp:22-26's reason).
VmmSizing vmm_sizing(Backend* be, int dev);

// (the card row 11-29 batch 6: whole units handed back to the driver since the start - every
// range's shrink counts its successful whole-unit unmaps here and the engine's KVVRAM line prints
// the figure: the give-back's proof in numbers)
inline std::atomic<std::size_t>& vmm_units_returned() {
    static std::atomic<std::size_t> n{0};
    return n;
}

// The build's name for the family - the engine's one fallback line's figure (the merge review's
// "no CUDA virtual memory on this GPU" / "no HIP virtual memory on this GPU")
#if !defined(MAYA_USE_HIP)
inline const char* vmm_api_name() { return "CUDA virtual memory"; }
#elif defined(SAGUARO_MEM_HIP_VMM)
inline const char* vmm_api_name() { return "HIP virtual memory"; }
#else
inline const char* vmm_api_name() { return "virtual memory"; }
#endif

class VmmRange {
public:
    int dev = -1;
    size_t gran = 0, cap = 0, mapped = 0, unit = 0;   // bytes: a granule, the reserved range, what
                                                       //  holds VRAM from its start, the allocation
                                                       //  step (a unit)
    uintptr_t base = 0;
    size_t align = 0;                                 // the reservation's alignment (what open asked)
    Backend* be = nullptr;                            // the runtime's backend: the VMM family
    std::vector<int> grant_devs;                      // the devices the grants name (open's list)
    std::vector<uint64_t> units;                      // [unit index] its physical handle (0: none) -
                                                      //  kept until the give-back, the ConvArena's shape

    uint8_t* ptr() const { return (uint8_t*) base; }
    size_t round_unit(size_t b) const { return (b + unit - 1) / unit * unit; }

    VmmRange() = default;

    // Reserve [0, cap) of address space on device d and lay out the unit lines: gran is the
    // backend's granule for d (0: no virtual memory there - the open refuses, as the engine's
    // fallback wants); unit is the caller's figure u (0: the rounding itself) rounded up to the
    // sizing's rounding and pinned to a whole number of granules; cap is `bytes` rounded up to the
    // unit, so commit / shrink work at unit boundaries only.  The reservation asks the rounding as
    // its alignment (CUDA); the HIP reservation is at alignment 0 whatever it is asked (the
    // backend's proven shape - a recommended-aligned reservation lands its offset-0 step and
    // nothing past it, and the re-reserve retry ik2's HIP branch ran ends at alignment 0 anyway).
    // The grant list: this GPU, and on CUDA every GPU that can reach it (as cudaMalloc's memory
    // with peer access on); HIP's is this device's alone.  False with err: no virtual memory, no
    // address space, no backend.
    bool open(Backend* backend, int d, size_t bytes, size_t u, std::string& err);

    // Put VRAM behind [mapped, round_up(bytes, unit)): ONE physical allocation PER UNIT, mapped
    // whole at its own offset (cuMemMap takes no other offset than 0), its handle kept until the
    // give-back; then ONE access grant per grant device over the freshly mapped span.  A failure
    // unmaps this call's units one by one (the earlier commit stands) and says why; `mapped` stays
    // honest at a unit line, also when a rollback's unmap is refused (the refused units stay mapped
    // and counted - ik2's HIP branch's honesty, the one every fake's books follow).  Idempotent
    // from its own `mapped`: a range that kept up no-ops, a range that lost a give-back race takes
    // the VRAM back at the same addresses (the engine's kv_give_back repair reads it so).
    bool commit(size_t bytes, std::string& err);

    // Give back the VRAM past round_up(bytes, unit) (sessions ending, chunks going back, the
    // expert tier's tails): whole units top-down, each unmapped and its handle released - the
    // driver's memory returns with the whole allocation (on ROCm one mapping IS one allocation, so
    // a span across mappings is refused whole and returns nothing - ik2_vmm.hpp's batch 6's C, the
    // backend's shape).  The GPU must not use the part then.  A refused unmap stops the walk,
    // `mapped` stays where the stuck unit stands (the caller floors below it), err carries the
    // refusal - the driver's own words ride the backend's HIP refusal line (batch 6's A/B).
    bool shrink(size_t bytes, std::string& err);

    // Everything goes back: the units unmapped and released (shrink(0)), then the address range
    // itself.  A closed range stands at base 0 - the engine's "this pool is a plain allocation"
    // answer and kv_take's skip.
    void close();

    ~VmmRange() { close(); }

    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;
    // (the moves leave the source empty - a defaulted move would copy `base` and the destructor
    //  would close the range twice; the engine moves its ranges into the vectors at the load, as
    //  it moved ik2's)
    VmmRange(VmmRange&& o) noexcept
        : dev(o.dev), gran(o.gran), cap(o.cap), mapped(o.mapped), unit(o.unit), base(o.base),
          align(o.align), be(o.be), grant_devs(std::move(o.grant_devs)), units(std::move(o.units)) {
        o.dev = -1;
        o.gran = o.cap = o.mapped = o.unit = 0;
        o.base = 0;
        o.align = 0;
        o.be = nullptr;
    }
    VmmRange& operator=(VmmRange&& o) noexcept {
        if (this != &o) {
            close();
            dev = o.dev;
            gran = o.gran;
            cap = o.cap;
            mapped = o.mapped;
            unit = o.unit;
            base = o.base;
            align = o.align;
            be = o.be;
            grant_devs = std::move(o.grant_devs);
            units = std::move(o.units);
            o.dev = -1;
            o.gran = o.cap = o.mapped = o.unit = 0;
            o.base = 0;
            o.align = 0;
            o.be = nullptr;
        }
        return *this;
    }
};

}  // namespace saguaro::mem