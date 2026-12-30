// tools/card_tests/hip_chat_ram_probe.cpp - the hip-chat-ram-145 card probe (PLAN-hip-chat-ram-145 step 4).
//
// On mortar (RX 9070 XT, HIP) a chat that leaves RAM does not give its memory back: after "the least recently used
// leaves it" the host's RssAnon climbs by the chat's share and only an engine restart clears it (ref/mortar-ledger.txt;
// mangonel and the P40 PC do not show it).  The CPU-side work (hip-chat-ram-145 steps 1-3) found and fixed what the
// code shows - a refused give-back is now said, kept and retried (part_memory_device.cpp) - but whether the PAGES
// actually come back after a hipHostFree / a hipHostUnregister + MADV_DONTNEED is the driver's answer, and that can
// only be had ON THE CARD.  This probe isolates exactly those give-backs, in the shapes the engine uses, and prints
// this process's RssAnon after each step so the climb (or the return) is plain.
//
// Per round, in the engine's own shapes (backend_cuda.cpp alloc_host/free_host; part_memory_device.cpp's pin()):
//   taken      hipHostMalloc 2 GiB (cudaHostAlloc, the pinned host tier a chat's RAM is) and touch it,
//   grown      the AMD "moves as it grows": a second hipHostMalloc, the copy into it, the FIRST freed,
//   registered one mmap'd range hipHostRegister'd (Portable|Mapped) and touched - the in-place range's shape,
//   freed      the give-back: hipHostFree the grown copy, hipHostUnregister + MADV_DONTNEED + munmap the range.
// 20 rounds of that, RssAnon printed after every step.  It reads its OWN /proc/self/status - never a running
// engine's smaps (the job's rule).  Nothing here starts the engine or touches a model.
//
// Build (AMD - the card this is for):   hipcc -O2 -o hip_chat_ram_probe hip_chat_ram_probe.cpp
// Build (CUDA, for comparison):         nvcc -O2 -x cu hip_chat_ram_probe.cpp -o hip_chat_ram_probe
// Run:   ./hip_chat_ram_probe [MiB] [rounds]     (defaults 2048 20 - the plan's 20 x 2 GiB; ~1-2 minutes
//                                                 there, the 2 s samples below being 40 s of it - the plan's
//                                                 "< 1 minute" (step 4) and the Wanted line's 0 s / 2 s
//                                                 sampling collide, the Wanted line wins; review NC)
//
// Read the output as: after each round's "freed", RssAnon should fall back to ~the start.  If it does, the give-back
// returns the pages and the held RAM the ledger shows is the engine's own keeping (a kept piece, a copy).  If "freed"
// climbs round over round instead, the driver holds the pages after the free/unregister - then the two residency
// samples name the cause (the plan's MEASURED wanted line, review MB): rc=0 from both calls with the pages resident
// at t=0 AND t=2 s is the registration living on after a "successful" unregister - explanation (b), and the seat's
// mincore check refuses and retries those give-backs (part_memory_device.cpp's unback/retry_refused); pages gone at
// t=0 and back at t=2 s are the driver faulting the discarded pages in again - explanation (a), KFD's userptr
// restore after an MMU-notifier invalidation (QFN's address_range.hpp:23-28); gone at both is the give-back landing.
// A slower machine can take fewer rounds or a smaller size; the shape is what matters, not the count.
//
// (review NC): the plan's Wanted line names "register / GPU use / unregister / madvise" and this probe performs
// no GPU-use step - nothing touches the range from the device.  The review's reading: the cause is nameable
// without it - (b)'s signature, the driver holds the pages, shows resident at t=0 through the elevated
// refcount the madvise cannot discard, and (a)'s, KFD's userptr restore, faults the pages back "some ms later"
// on the driver's own timing, which the 2 s sample covers.  A device copy over the range would make the card
// run airtight but is driver-shaped and unverifiable off a card: a copy from an unregistered range invites the
// very fault-in under test, and one placed before the t=0 sample would make (a) and (b) read alike - both
// resident at both samples.  If the manager wants the full engine shape it is a few lines (an H2D copy after
// "register" and one after "freed"); it is left out of this round, deliberately.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>   // sysconf: mincore's page size; sleep: the 2 s second sample (the plan's MEASURED wanted line)

// One source for the two builds, the engine's own shape: the cuda* names on CUDA, the hip* names on HIP.  hipcc
// defines __HIPCC__; nvcc does not, so it takes the CUDA branch.
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__)
#include <hip/hip_runtime.h>
#define HMALLOC(p, n, f)  hipHostMalloc((p), (n), (f))
#define HFREE(p)          hipHostFree(p)
#define HREG(p, n, f)     hipHostRegister((p), (n), (f))
#define HUNREG(p)         hipHostUnregister(p)
#define HDEF              hipHostMallocDefault
#define HPORTABLE         hipHostRegisterPortable
#define HMAPPED           hipHostRegisterMapped
#define HSETDEV(d)        hipSetDevice(d)
#define HINIT()           hipFree(0)
#define HSUCC             hipSuccess
#define HNAME             "hip"
#else
#include <cuda_runtime.h>
#define HMALLOC(p, n, f)  cudaHostAlloc((p), (n), (f))
#define HFREE(p)          cudaFreeHost(p)
#define HREG(p, n, f)     cudaHostRegister((p), (n), (f))
#define HUNREG(p)         cudaHostUnregister(p)
#define HDEF              cudaHostAllocDefault
#define HPORTABLE         cudaHostRegisterPortable
#define HMAPPED           cudaHostRegisterMapped
#define HSETDEV(d)        cudaSetDevice(d)
#define HINIT()           cudaFree(0)
#define HSUCC             cudaSuccess
#define HNAME             "cuda"
#endif

// This process's anonymous resident set, in MiB (-1 when it cannot be read).  /proc/self/status, not smaps.
static double rss_anon_mib() {
    std::FILE* f = std::fopen("/proc/self/status", "r");
    if (f == nullptr) return -1.0;
    char line[256];
    double mib = -1.0;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        if (std::strncmp(line, "RssAnon:", 8) == 0) {
            mib = std::atol(line + 8) / 1024.0;   // the field is in kB
            break;
        }
    }
    std::fclose(f);
    return mib;
}

static void mark(const char* what) {
    std::printf("  %-24s RssAnon %8.1f MiB\n", what, rss_anon_mib());
    std::fflush(stdout);
}

// A driver/madvise result line: the rc, and the errno when it failed.
static void say_rc(const char* what, int rc) {
    if (rc == 0) { std::printf("  %s rc=0\n", what); return; }
    char b[192];
    std::snprintf(b, sizeof b, "  %s rc=%d errno=%d (%s)", what, rc, errno, std::strerror(errno));
    std::puts(b);
}

// (hip_chat_ram-145 review MB / the plan's MEASURED wanted line): the resident pages of [p, p + bytes) by
// mincore, printed - the residency the rc's cannot tell.  One run on the card names the cause: the pages
// gone at t=0 and back at t=2 s are the driver faulting them in again (explanation (a), KFD's userptr
// restore after an MMU-notifier invalidation - QFN's address_range.hpp:23-28); the pages resident at both
// are the registration living on after a "successful" unregister (explanation (b)); gone at both is the
// give-back landing.  Sampled while the range is still mapped - after the munmap there is nothing to read.
static void say_resident(const char* what, void* p, uint64_t bytes) {
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0) { std::printf("  %s: page size unknown\n", what); return; }
    const size_t pagesz = (size_t) ps;
    const size_t npages = (size_t) (bytes / pagesz);
    if (npages == 0) { std::printf("  %s: nothing to read\n", what); return; }
    std::vector<unsigned char> vec(npages, 0);
    if (::mincore(p, bytes, vec.data()) != 0) {
        std::printf("  %s: mincore failed (errno %d: %s)\n", what, errno, std::strerror(errno));
        return;
    }
    size_t resident = 0;
    for (const unsigned char v : vec) resident += (v & 1) ? 1 : 0;
    std::printf("  %-24s resident %zu/%zu pages (%.1f MiB)\n", what, resident, npages,
                (double) resident * (double) pagesz / (1024.0 * 1024.0));
    std::fflush(stdout);
}

static void* reserve_range(uint64_t bytes) {
    void* m = ::mmap(nullptr, (size_t) bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return m == MAP_FAILED ? nullptr : m;
}

// One round in the engine's shapes; every give-back's answer is said, and RssAnon printed after each step.
static void run_round(uint64_t bytes, int round) {
    std::printf("== round %d: %llu MiB taken, grown, registered, freed ==\n", round,
                (unsigned long long) (bytes >> 20));

    // taken: the pinned host tier a chat's RAM is (alloc_host's cudaHostAlloc / hipHostMalloc), touched.
    void* taken = nullptr;
    int e = HMALLOC(&taken, (size_t) bytes, HDEF);
    say_rc("take: HostMalloc", e);
    if (e != HSUCC || taken == nullptr) return;
    std::memset(taken, 1, (size_t) bytes);
    mark("taken");

    // grown: the AMD "moves as it grows" - a second pinned buffer, the copy into it, the first one freed.
    void* grown = nullptr;
    e = HMALLOC(&grown, (size_t) bytes, HDEF);
    say_rc("grow: HostMalloc", e);
    if (e == HSUCC && grown != nullptr) {
        std::memcpy(grown, taken, (size_t) bytes);   // the copy faults the new buffer in, as the engine's does
        say_rc("grow: free the old", HFREE(taken));
        taken = nullptr;
    } else {
        grown = taken;   // (no second buffer: give the first one back below)
    }
    mark("grown");

    // registered: the in-place range's shape - one mmap'd range, hipHostRegister'd Portable|Mapped, touched.
    uint8_t* range = (uint8_t*) reserve_range(bytes);
    if (range != nullptr) {
        say_rc("register", HREG(range, (size_t) bytes, HPORTABLE | HMAPPED));
        std::memset(range, 1, (size_t) bytes);
        // (review MB): the residency baseline before the give-back - the pages the unregister + discard
        // below must take away.  Resident at both samples after them is the registration living on.
        say_resident("registered: residency", range, bytes);
    } else {
        std::printf("  register: reserve refused (errno %d)\n", errno);
    }
    mark("registered");

    // freed: the give-back - the grown copy freed, the range unregistered, discarded, its residency sampled
    // at t=0 and again after 2 s (the plan's MEASURED wanted line: the two calls' answers beside the
    // mincore counts at both moments - one run on the card names (a) vs (b)), then unmapped.
    if (grown != nullptr) say_rc("free: HostFree", HFREE(grown));
    if (range != nullptr) {
        say_rc("free: unregister", HUNREG(range));
        say_rc("free: discard", ::madvise(range, (size_t) bytes, MADV_DONTNEED));
        say_resident("freed: residency t=0", range, bytes);
        ::sleep(2);
        say_resident("freed: residency t=2s", range, bytes);
        ::munmap(range, (size_t) bytes);
    }
    mark("freed");   // RssAnon should be back to ~the start here if the give-back returned the pages
}

int main(int argc, char** argv) {
    uint64_t mib = 2048;
    int rounds = 20;
    if (argc > 1) { long n = std::atol(argv[1]); if (n > 0) mib = (uint64_t) n; }
    if (argc > 2) { long n = std::atol(argv[2]); if (n > 0) rounds = (int) n; }
    const uint64_t bytes = mib << 20;
    std::printf("hip_chat_ram_probe: %d rounds x %llu MiB, %s build\n", rounds,
                (unsigned long long) mib, HNAME);
    mark("start");
    // a context, as the engine has one (the registration's device mapping needs it; the probe still runs without)
    if (HSETDEV(0) != HSUCC) std::printf("  (set device failed - continuing)\n");
    if (HINIT() != HSUCC) std::printf("  (context init failed - continuing; the driver may not map the pages)\n");
    const double start = rss_anon_mib();
    for (int i = 1; i <= rounds; ++i) run_round(bytes, i);
    const double end = rss_anon_mib();
    mark("end");
    std::printf("hip_chat_ram_probe: RssAnon %0.1f MiB at the start, %0.1f MiB at the end (%+0.1f MiB over %d rounds)\n",
                start, end, end - start, rounds);
    return 0;
}