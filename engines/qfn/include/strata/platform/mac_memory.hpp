#pragma once
// macOS readings of what Linux takes from /proc (meminfo, self/status, self/stat, self/io): the host's RAM and swap,
// and this process's footprint and I/O.  Header-only; every function answers false / 0 off macOS.
#include <cstdint>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#endif

namespace strata::platform {

struct MacHostMemory {
    uint64_t total = 0;      ///< hw.memsize
    uint64_t free = 0;       ///< free + speculative pages (MemFree's sense: handed out without reclaiming anything)
    uint64_t available = 0;  ///< kern.memorystatus_level of the RAM (MemAvailable's sense)
};

inline bool mac_host_memory(MacHostMemory& m) {
#if defined(__APPLE__)
    uint64_t total = 0;
    size_t len = sizeof total;
    if (sysctlbyname("hw.memsize", &total, &len, nullptr, 0) != 0 || total == 0) return false;
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page = 0;
    if (host_page_size(mach_host_self(), &page) != KERN_SUCCESS ||
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &count) != KERN_SUCCESS) return false;
    m.total = total;
    m.free = ((uint64_t) vs.free_count + vs.speculative_count) * (uint64_t) page;
    // the kernel's own "memory free percentage" (kern.memorystatus_level, what memory_pressure prints and what the
    // pressure levels and jetsam go by): free pages plus the file cache and what the compressor can still take -
    // MemAvailable's sense on macOS.  The page counts (free + inactive + purgeable) where it cannot be read.
    uint32_t level = 0;
    size_t llen = sizeof level;
    if (sysctlbyname("kern.memorystatus_level", &level, &llen, nullptr, 0) == 0 && level > 0 && level <= 100)
        m.available = total / 100 * level;
    else
        m.available = ((uint64_t) vs.free_count + vs.speculative_count + vs.inactive_count + vs.purgeable_count) *
                      (uint64_t) page;
    if (m.available > total) m.available = total;
    return m.available > 0;
#else
    (void) m;
    return false;
#endif
}

/// The host's VM page counts (host_statistics64 HOST_VM_INFO64), in pages - the raw figures the Mac arena-budget
/// rule's arena_avail (runtime/mem/platform/mac_facts.hpp) turns into "what macOS can give now without paging
/// anything out": free + purgeable + the clean file cache, other programs' inactive memory left out (macOS frees it
/// only by compressing or swapping it).  `file_backed` is external_page_count, the file-backed pages macOS drops
/// without writing.  The one sampler of this shape (MU-5: the Metal window's copies deleted); false off macOS / on failure.
struct MacVmPages {
    uint64_t free = 0;
    uint64_t purgeable = 0;
    uint64_t inactive = 0;
    uint64_t speculative = 0;
    uint64_t file_backed = 0;   ///< external_page_count
    uint64_t page = 0;          ///< the page size in bytes the counts are of
};

inline bool mac_vm_pages(MacVmPages& p) {
#if defined(__APPLE__)
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page = 0;
    if (host_page_size(mach_host_self(), &page) != KERN_SUCCESS ||
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &count) != KERN_SUCCESS) return false;
    p.free = vs.free_count;
    p.purgeable = vs.purgeable_count;
    p.inactive = vs.inactive_count;
    p.speculative = vs.speculative_count;
    p.file_backed = vs.external_page_count;
    p.page = page;
    return true;
#else
    (void) p;
    return false;
#endif
}

/// The swap in use (vm.swapusage); false when unknown.
inline bool mac_swap_used(uint64_t& bytes) {
#if defined(__APPLE__)
    xsw_usage sw{};
    size_t len = sizeof sw;
    if (sysctlbyname("vm.swapusage", &sw, &len, nullptr, 0) != 0) return false;
    bytes = sw.xsu_used;
    return true;
#else
    (void) bytes;
    return false;
#endif
}

/// The kernel's memory-pressure state, both sysctls in one read: `level` (kern.memorystatus_vm_pressure_level:
/// 1 normal, 2 warning, 4 critical; 0 when it cannot be read) and `pct` (kern.memorystatus_level: the share of
/// the RAM macOS says is available, %; -1 unknown) - the two figures the arena's pressure hysteresis works with
/// (runtime/mem/platform/mac_facts.hpp's pressure_step takes them mapped: 0 normal, 1 warn, 2 critical).  The one
/// sampler of this shape (MU-5: the Metal window's copy deleted); callers that read often carry their own cadence.
struct MacPressureState {
    int level = 0;
    int pct = -1;
};

inline MacPressureState mac_pressure_state() {
#if defined(__APPLE__)
    MacPressureState s;
    int level = 0;
    size_t len = sizeof level;
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &len, nullptr, 0) == 0) s.level = level;
    int pct = -1;
    len = sizeof pct;
    if (sysctlbyname("kern.memorystatus_level", &pct, &len, nullptr, 0) == 0) s.pct = pct;
    return s;
#else
    return {};
#endif
}

/// The kernel's memory pressure level (kern.memorystatus_vm_pressure_level): 1 normal, 2 warning, 4 critical;
/// 0 when unknown.
inline int mac_memory_pressure() { return mac_pressure_state().level; }

struct MacProcessMemory {
    uint64_t resident = 0;    ///< resident set
    uint64_t footprint = 0;   ///< phys_footprint: what Activity Monitor calls Memory (resident + compressed + swapped)
    uint64_t compressed = 0;  ///< this process's pages in the compressor or swap
    uint64_t major_faults = 0;
    uint64_t reads = 0;       ///< block input operations (ru_inblock)
};

inline bool mac_process_memory(MacProcessMemory& p) {
#if defined(__APPLE__)
    task_vm_info_data_t vi{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &vi, &count) != KERN_SUCCESS) return false;
    p.resident = vi.resident_size;
    p.footprint = vi.phys_footprint;
    p.compressed = vi.compressed;
    rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        p.major_faults = (uint64_t) ru.ru_majflt;
        p.reads = (uint64_t) ru.ru_inblock;
    }
    return true;
#else
    (void) p;
    return false;
#endif
}

// The page queries in footprint terms (MU-1 round 3).  By default mincore / mach_vm_region report a page of an
// anonymous mapping as present when it is in the VM object - including the pages the GPU faulted in or wrote through
// a no-copy MTLBuffer (newBufferWithBytesNoCopy), which never enter the task's CPU page tables and which
// phys_footprint does NOT charge.  Measured on this Mac (a 256 MiB lazy wrap): a GPU fill or a GPU read of it, 0 MiB of
// phys_footprint and 256 MiB INCORE by mincore; a CPU memset, 256 and 256.  The arena's slot tails, the lazy K/V's
// capacity and the prompt buffers are such pages: the ledger over-booked 0.4-2.2 GB.  vm.self_region_footprint=1 (a
// per-task switch, the one footprint(1) itself uses) makes this task's own mincore and region queries count exactly
// what phys_footprint charges (the same wrap then reads 0 pages; the memset one 256 MiB).  Set once, first use.
inline bool mac_region_footprint_mode() {
#if defined(__APPLE__)
    static const bool on = [] {
        int one = 1;
        return sysctlbyname("vm.self_region_footprint", nullptr, nullptr, &one, sizeof one) == 0;
    }();
    return on;
#else
    return false;
#endif
}

// The GPU's memory by region tag: IOKit, IOSurface, IOAccelerator - and, in footprint mode, the owned memory's own
// pseudo-regions (tag 0xFFFFFFFF: the graphics ledger's pages, "Owned physical footprint" in footprint(1); measured: a
// 256 MiB newBuffer reads as tag 100 normally and as tag 0xFFFFFFFF in footprint mode).  The ledger books these as
// its committed records (weights, other), never as host memory.
#if defined(__APPLE__)
inline bool mac_gpu_tag(unsigned tag) {
    return tag == VM_MEMORY_IOKIT || tag == VM_MEMORY_IOSURFACE || tag == VM_MEMORY_IOACCELERATOR || tag == 0xFFFFFFFFu;
}
#endif

/// The P3 exit's MU-1: what this process's host side charges to phys_footprint, by the kernel's region tags - the
/// regions the Ledger's records do not own.  `heap`: every region the allocator tagged (VM_MEMORY_MALLOC ..
/// VM_MEMORY_MALLOC_NANO: a conversation's captured turns, the conversation cache's blocks on macOS, the tokenizer,
/// the session buffers); `other`: the rest of the tagged host regions (stacks, the images' __DATA, the dyld and
/// libdispatch regions).  Each region: its dirty pages plus the ones in the compressor or swap, less the ones handed
/// back as reusable (MADV_FREE_REUSABLE: phys_footprint drops them).  Not here: the untagged anonymous mappings and
/// the IOAccelerator / IOKit / IOSurface regions - the Metal buffers and the engine's own mappings, which the
/// Ledger's records book (the footprint tool's categories: the live reconcile of 12-20 matched IOAccelerator to the
/// records within 4 MiB).  A region walk: hundreds of ms on a big process - never on the serve thread (window.cpp's
/// reporter thread runs it).  false off macOS.
inline bool mac_host_footprint(uint64_t* heap, uint64_t* other) {
    uint64_t h = 0, o = 0;
#if defined(__APPLE__)
    (void) mac_region_footprint_mode();
    mach_vm_address_t a = 0;
    natural_t depth = 0;
    for (;;) {
        mach_vm_size_t sz = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t cnt = VM_REGION_SUBMAP_INFO_COUNT_64;
        if (mach_vm_region_recurse(mach_task_self(), &a, &sz, &depth, (vm_region_recurse_info_t) &info, &cnt) !=
            KERN_SUCCESS)
            break;
        if (info.is_submap) {
            ++depth;
            continue;
        }
        const unsigned tag = info.user_tag;
        const uint64_t held = (uint64_t) info.pages_dirtied + (uint64_t) info.pages_swapped_out;
        const uint64_t back = (uint64_t) info.pages_reusable;
        const uint64_t bytes = (held > back ? held - back : 0) * (uint64_t) vm_page_size;
        if (tag >= VM_MEMORY_MALLOC && tag <= VM_MEMORY_MALLOC_NANO && tag != VM_MEMORY_ANALYSIS_TOOL)
            h += bytes;
        else if (tag != 0 && !mac_gpu_tag(tag))
            o += bytes;
        a += sz;
    }
    if (heap) *heap = h;
    if (other) *other = o;
    return true;
#else
    if (heap) *heap = h;
    if (other) *other = o;
    return false;
#endif
}

// The untagged (tag 0) private regions of this process, for the ledger's region self-check (MU-1 round 3): each
// one's range, what phys_footprint holds for it (dirtied + swapped, less reusable) and its resident pages.
struct MacRegion {
    uintptr_t lo = 0, hi = 0;
    uint64_t charged = 0, resident = 0;
};
struct MacRegionTotals {
    uint64_t untagged = 0, malloc = 0, gpu = 0, other = 0;   // charged bytes by tag class (gpu: IOKit/IOSurface/IOAccelerator)
};
inline bool mac_untagged_regions(std::vector<MacRegion>* out, MacRegionTotals* tot = nullptr) {
    out->clear();
    if (tot) *tot = MacRegionTotals{};
#if defined(__APPLE__)
    (void) mac_region_footprint_mode();
    mach_vm_address_t a = 0;
    natural_t depth = 0;
    for (;;) {
        mach_vm_size_t sz = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t cnt = VM_REGION_SUBMAP_INFO_COUNT_64;
        if (mach_vm_region_recurse(mach_task_self(), &a, &sz, &depth, (vm_region_recurse_info_t) &info, &cnt) !=
            KERN_SUCCESS)
            break;
        if (info.is_submap) {
            ++depth;
            continue;
        }
        const uint64_t held = (uint64_t) info.pages_dirtied + (uint64_t) info.pages_swapped_out;
        const uint64_t back = (uint64_t) info.pages_reusable;
        const uint64_t charged = (held > back ? held - back : 0) * (uint64_t) vm_page_size;
        const unsigned tag = info.user_tag;
        if (tag == 0) {
            MacRegion r;
            r.lo = (uintptr_t) a;
            r.hi = (uintptr_t) (a + sz);
            r.charged = charged;
            r.resident = (uint64_t) info.pages_resident * (uint64_t) vm_page_size;
            out->push_back(r);
        }
        if (tot) {
            if (tag == 0) tot->untagged += charged;
            else if (tag >= VM_MEMORY_MALLOC && tag <= VM_MEMORY_MALLOC_NANO && tag != VM_MEMORY_ANALYSIS_TOOL) tot->malloc += charged;
            else if (mac_gpu_tag(tag)) tot->gpu += charged;
            else tot->other += charged;
        }
        a += sz;
    }
    return true;
#else
    return false;
#endif
}

}  // namespace strata::platform
