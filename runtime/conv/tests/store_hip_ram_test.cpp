// runtime/conv/tests/store_hip_ram_test.cpp - hip_chat_ram-145 step 3: on AMD a chat that leaves RAM gives its
// memory back.  The store over the real device seat (mem::DevicePartMemory + backend_cuda.cpp) on a fake card
// that behaves like HIP: a registered page's device pointer is a DIFFERENT address from its host's
// (gpu::fake's disjoint_device_pointer - the RX 9070 XT's answer, so the seat's same_address() probe reads
// "pinned memory cannot grow in place" and the in-place range is refused: the part moves as it grows), and
// the driver refuses one unregister (fail_next_unregistrations(1) - the probe's).  200 chats each grow, park
// and leave; the bytes the fake holds return to the start, and the one refused give-back lands (the seat's
// retry) instead of being held until a restart - the mortar day's 31 GiB of "other" in miniature.
// Phase B (review N4) then pins the refusal path F1 lives in on the seat's own range paths - the AMD shape of
// phase A kills the seat's host range, so a chat's give-back never reaches unback() there: a refused
// unregister's entry now carries the discard (the retry madvises once the unregister lands - without it the
// pages stay resident while the figure drops), and a refused give-back whose range closes dies with the
// unmap instead of retrying a dead pointer (review F2).  Phase C (review MD) adds the fake's "did nothing"
// shape - the unregister answers success while the registration lives on (unreg_did_nothing_next): the
// fake keeps the entry, and the seat's mincore check (review MA) lands the give-back only on pages that
// verifiably went.  CPU only: the fake's device and pinned memory is host memory underneath; no card, no
// engine.
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/giveback_refusals.hpp"
#include "saguaro/mem/part_memory.hpp"

#include "gpu_fake.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>   // mincore: the piece's residency, what MADV_DONTNEED must undo
#endif

using namespace saguaro;

static int fails = 0;
#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            ++fails;                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c);  \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
        }                                                                      \
    } while (0)

namespace {

// The chat's state: the K/V on the card, the chat's RAM in a pinned host tier (kept through a park, given
// back on a leave), and a fixed in-place host part - the one whose range opening asks the seat's
// same_address() probe, which is where the refused unregister lands.
model::ModelSpec spec() {
    model::ModelSpec s;
    s.info.family = "test";
    s.info.name = "store_hip_ram_test";
    model::StatePart kv;
    kv.name = "kv";
    kv.tiers = model::Tier::vram;
    kv.bytes_per_cell = 4096;
    s.state.push_back(kv);
    model::StatePart ram;
    ram.name = "ram";
    ram.tiers = model::Tier::host;
    ram.bytes_per_cell = 4096;
    ram.pinned = true;
    s.state.push_back(ram);
    model::StatePart anchor;
    anchor.name = "anchor";
    anchor.tiers = model::Tier::host;
    anchor.fixed_bytes = 64;
    anchor.in_place = true;
    s.state.push_back(anchor);
    return s;
}

// Run `f` with stderr redirected to a file under the build tree, then hand back what was said.
template <class F>
std::string capture_stderr(const std::string& path, F f) {
#ifndef _WIN32
    const int saved = ::dup(STDERR_FILENO);
    std::FILE* cap = std::fopen(path.c_str(), "w");
    if (saved < 0 || cap == nullptr) {
        if (cap != nullptr) std::fclose(cap);
        if (saved >= 0) ::close(saved);
        f();
        return {};
    }
    ::dup2(::fileno(cap), STDERR_FILENO);
    f();
    std::fflush(stderr);
    ::dup2(saved, STDERR_FILENO);
    ::close(saved);
    std::fclose(cap);
    std::FILE* in = std::fopen(path.c_str(), "r");
    std::string out;
    if (in != nullptr) {
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, in)) > 0) out.append(buf, n);
        std::fclose(in);
    }
    std::remove(path.c_str());
    return out;
#else
    f();
    return {};
#endif
}

}  // namespace

int main() {
    // ---- phase A: the AMD shape - 200 chats over the fake that refuses growth in place
    {
        // The fake card as AMD's: a registered page's device pointer is a different address (no growth in place).
        maya::gpu::fake::Config fc;
        fc.disjoint_device_pointer = true;
        maya::gpu::fake::configure(fc);
        // The driver refuses one unregister - the seat's same_address() probe's, the first give-back of this run.
        maya::gpu::fake::fail_next_unregistrations(1);

        auto seat = mem::make_device_part_memory();
        conv::StoreConfig sc;
        sc.initial_cells = 16;
        sc.max_cells = 256;
        sc.identity = "store_hip_ram_test";
        conv::Store store(spec(), *seat, sc);

        const size_t pinned0 = maya::gpu::fake::pinned_bytes();
        const uint64_t dev0 = maya::gpu::fake::allocated_bytes();
        CHECK(mem::refused_giveback_bytes().load(std::memory_order_relaxed) == 0, "the run starts clean");

        std::string err;
        // The first chat: its in-place part's range opening runs the probe, the driver refuses the probe's
        // unregister once, and the seat's retry lands it at the next seat call - the refused give-back's line is
        // said (step 2) and the bytes are not held (step 3).  The capture wraps only create, where the refusal is
        // said and the retry lands, so the checks' own words are not swallowed with it.
        conv::Record* first = nullptr;
        uint64_t held_after_create = 0;
        const std::string said = capture_stderr(HIP_RAM_TEST_LOG, [&] {
            first = store.create(1, err);
            held_after_create = mem::refused_giveback_bytes().load(std::memory_order_relaxed);
        });
        CHECK(first != nullptr, "create: %s", err.c_str());
        CHECK(held_after_create == 0, "the refused give-back landed at the next seat call (%llu held)",
              (unsigned long long) held_after_create);
        CHECK(said.find("a give-back was refused") != std::string::npos,
              "the refused give-back is said in words with its size: %s", said.c_str());
        if (first != nullptr) {
            CHECK(store.ensure_cells(*first, 64, err), "grow: %s", err.c_str());
            CHECK(store.park(*first, err), "park: %s", err.c_str());
            store.drop(*first);   // the public leave: its memory goes (no dir here, so it is dropped, not filed)
        }

        // 199 more chats, each growing, parking and leaving: nothing accumulates.
        for (int c = 2; c <= 200; ++c) {
            conv::Record* r = store.create(c, err);
            CHECK(r != nullptr, "create %d: %s", c, err.c_str());
            if (r == nullptr) break;
            CHECK(store.ensure_cells(*r, 64, err), "grow %d: %s", c, err.c_str());
            CHECK(store.park(*r, err), "park %d: %s", c, err.c_str());
            store.drop(*r);   // the public leave: its memory goes (no dir here, so it is dropped, not filed)
        }
        store.wait_io();

        // The bytes the fake holds return to the start: a chat that left gave its memory back.
        CHECK(maya::gpu::fake::pinned_bytes() == pinned0, "the pinned bytes are back (%zu vs %zu)",
              maya::gpu::fake::pinned_bytes(), pinned0);
        CHECK(maya::gpu::fake::allocated_bytes() == dev0, "the card's bytes are back (%llu vs %llu)",
              (unsigned long long) maya::gpu::fake::allocated_bytes(), (unsigned long long) dev0);
        CHECK(store.host_bytes() == 0, "no chat holds RAM after it left (%llu)",
              (unsigned long long) store.host_bytes());
        CHECK(mem::refused_giveback_bytes().load(std::memory_order_relaxed) == 0,
              "every refused give-back landed (%llu held)",
              (unsigned long long) mem::refused_giveback_bytes().load(std::memory_order_relaxed));
    }

    // ---- phase B (review N4): the refusal path F1 lives in - unback()'s refused unregister - pinned on the
    // seat's own range paths.  Phase A's AMD shape kills the seat's host range (that is the point of it), so a
    // chat's give-back never reaches unback() there; this phase runs the range paths on the default fake - a
    // card that grows in place, where the in-place range lives and a chat's piece is given back through
    // unback() exactly as Store::release_region / release_kept give it back (range_fit(base, 0), the range
    // kept open for the record's next owner).  The piece is dirtied first, so the residency check sees what
    // the discard must undo.
    maya::gpu::fake::configure(maya::gpu::fake::Config{});
    auto seat2 = mem::make_device_part_memory();
    void* base = seat2->range_open(-1, 1, 4096);
    CHECK(base != nullptr, "the host range opens on a card that grows in place");
    if (base != nullptr) {
        CHECK(seat2->range_fit(base, 4096), "the piece backs");
        std::memset(base, 0x5a, 4096);   // the page resident: the discard must undo this
        maya::gpu::fake::fail_next_unregistrations(1);
        std::string said2;
        uint64_t held_after_refusal = 0;
        bool gave_back = false;
        said2 = capture_stderr(HIP_RAM_TEST_LOG, [&] {
            gave_back = seat2->range_fit(base, 0);   // the give-back: the driver refuses the piece's unregister
            held_after_refusal = mem::refused_giveback_bytes().load(std::memory_order_relaxed);
        });
        CHECK(gave_back, "the give-back runs");
        CHECK(held_after_refusal > 0, "the refused give-back is held until it lands (%llu)",
              (unsigned long long) held_after_refusal);
        CHECK(said2.find("a give-back was refused") != std::string::npos,
              "the refusal of a chat piece's unregister is said in words with its size: %s", said2.c_str());
        // The next seat call retries (retry_refused at the top of range_fit): the unregister lands and - with
        // the discard riding the entry (review F1) - the madvise follows it.  Without the discard on the
        // entry, the figure drops here while the memset'd page stays resident: the mincore check is red.
        CHECK(seat2->range_fit(base, 0), "the next seat call retries");
        CHECK(mem::refused_giveback_bytes().load(std::memory_order_relaxed) == 0,
              "the refused give-back landed (%llu held)",
              (unsigned long long) mem::refused_giveback_bytes().load(std::memory_order_relaxed));
#if defined(__linux__)
        {
            unsigned char vec = 1;
            CHECK(::mincore(base, 4096, &vec) == 0, "mincore reads the piece's residency");
            CHECK((vec & 1) == 0,
                  "the piece's pages went with the discard - the retry madvised once the unregister landed");
        }
#endif

        // Review F2's shape: a refused give-back whose range closes.  Two refusals armed - the piece's own
        // unregister and the retry inside the close's give-back - so the entry stands until the munmap: on a
        // real driver the kernel drops the registration with the pages, so the seat drops the entry and the
        // figure at the unmap instead of retrying a dead pointer (which on a real driver fails forever, and at
        // a reused address would unregister a later occupant's registration).  The fake's host_allocs survives
        // munmap, so the one last unregister while the pointer is still alive is what brings the fake's pinned
        // figure back - the check below is the driver's shape on a card.
        maya::gpu::fake::fail_next_unregistrations(2);
        CHECK(seat2->range_fit(base, 4096), "the piece backs again");
        std::memset(base, 0x5a, 4096);   // (after the fit: a piece given back is locked)
        bool gave_back2 = false;
        gave_back2 = seat2->range_fit(base, 0);   // the give-back: refused (1 of 2); the range stays open
        CHECK(gave_back2, "the give-back runs");
        CHECK(mem::refused_giveback_bytes().load(std::memory_order_relaxed) > 0,
              "the refusal is held until the range's unmap (%llu held)",
              (unsigned long long) mem::refused_giveback_bytes().load(std::memory_order_relaxed));
        seat2->range_close(base);   // the close's give-back retries (refused, 2 of 2); the unmap drops the entry
        CHECK(mem::refused_giveback_bytes().load(std::memory_order_relaxed) == 0,
              "the refused give-back of a closed range does not stand past its unmap (%llu held)",
              (unsigned long long) mem::refused_giveback_bytes().load(std::memory_order_relaxed));
        CHECK(maya::gpu::fake::pinned_bytes() == 0, "the closed range's piece is no longer pinned (%zu)",
              maya::gpu::fake::pinned_bytes());
    }

    // ---- phase C (review MD): the fake's "did nothing" shape - host_unregister answers success while the
    // registration lives on (the fake keeps the entry; its pinned figure keeps counting the bytes: the plan's
    // explanation (b), the state the seat's mincore check (review MA) exists for).  What this phase pins:
    // the shape exists and is observable - the call's answer says nothing true, the fake still holds the
    // registration - and the seat's new residency check runs and does not false-positive: the fake's memory
    // is not pinned (the registration is bookkeeping), so the seat's discard really takes the pages and the
    // seat's criterion (the pages, not the calls' answers) lands the give-back - the test's own mincore reads
    // the same state.  The negative half - pages still resident at the check -> refused - cannot be built on
    // the fake: the fake's memory is real and the seat's madvise a real MADV_DONTNEED, so nothing between
    // the madvise and the check can re-dirty the pages (the fake's code runs at unregister time, before the
    // discard).  On a card under (b) the driver holds the pages (the registration alive), the check reads
    // resident, and the give-back is refused and retried - that half is the manager's card run's ground (the
    // probe's mincore at 0 s / 2 s, review MB, names it).
    maya::gpu::fake::configure(maya::gpu::fake::Config{});
    auto seat3 = mem::make_device_part_memory();
    void* base3 = seat3->range_open(-1, 1, 4096);
    CHECK(base3 != nullptr, "the host range opens");
    if (base3 != nullptr) {
        CHECK(seat3->range_fit(base3, 4096), "the piece backs");
        std::memset(base3, 0x5a, 4096);   // resident: what the discard must undo
        maya::gpu::fake::unreg_did_nothing_next(1);   // the give-back's unregister answers success, does nothing
        bool gave_back3 = false;
        gave_back3 = seat3->range_fit(base3, 0);
        CHECK(gave_back3, "the give-back runs");
        CHECK(maya::gpu::fake::pinned_bytes() == ((size_t) 2 << 20),
              "the call answered success while the registration lives on - the fake still holds the piece's 2 MiB (%zu)",
              maya::gpu::fake::pinned_bytes());
#if defined(__linux__)
        {
            unsigned char vec = 1;
            CHECK(::mincore(base3, 4096, &vec) == 0, "mincore reads the piece's residency");
            CHECK((vec & 1) == 0,
                  "the fake's memory is not pinned: the seat's discard really took - the seat's criterion is the pages");
        }
#endif
        CHECK(mem::refused_giveback_bytes().load(std::memory_order_relaxed) == 0,
              "the give-back whose pages verifiably went lands - the residency check does not false-positive (%llu)",
              (unsigned long long) mem::refused_giveback_bytes().load(std::memory_order_relaxed));
        seat3->range_close(base3);
    }

    // ---- phase D: what an RX 9070 XT showed (tools/card_tests/hip_chat_ram_probe.cpp, 20 rounds of 20): the pages
    // go, and the driver has every one back within 2 s.  So a piece given back is locked until it is backed again;
    // and a refused give-back must not be retried on a piece that is in use again.
#if defined(__linux__)
    maya::gpu::fake::configure(maya::gpu::fake::Config{});
    auto seat4 = mem::make_device_part_memory();
    unsigned char* b4 = (unsigned char*) seat4->range_open(-1, 1, 4096);
    CHECK(b4 != nullptr, "the host range opens");
    if (b4 != nullptr) {
        int fd[2] = {-1, -1};
        CHECK(::pipe(fd) == 0, "pipe");
        const auto readable = [&] { char x; return ::write(fd[1], b4, 1) == 1 && ::read(fd[0], &x, 1) == 1; };
        CHECK(seat4->range_fit(b4, 4096), "the piece backs");
        std::memset(b4, 0x5a, 4096);
        CHECK(readable(), "a backed piece is open");
        CHECK(seat4->range_fit(b4, 0), "the give-back runs");
        CHECK(!readable(), "a piece given back is locked: the driver cannot fault its pages in again");
        CHECK(seat4->range_fit(b4, 4096), "the piece backs again");
        CHECK(readable() && b4[0] == 0 && b4[4095] == 0, "it is open again and reads as zero");

        std::memset(b4, 0x5a, 4096);
        maya::gpu::fake::fail_next_unregistrations(2);   // the give-back's, and the retry's at the next fit
        CHECK(seat4->range_fit(b4, 0), "the give-back runs, refused");
        CHECK(seat4->range_fit(b4, 4096), "the piece is taken again while its give-back stands");
        CHECK(mem::refused_giveback_bytes().load(std::memory_order_relaxed) == 0, "its give-back ended there");
        std::memset(b4, 0xa5, 4096);
        seat4->release_pinned(seat4->alloc_pinned(64));   // (two seat calls: each retries what was refused)
        CHECK(readable() && b4[0] == 0xa5 && b4[4095] == 0xa5, "a retry never discards a piece in use");
        seat4->range_close(b4);
        ::close(fd[0]);
        ::close(fd[1]);
    }
#endif

    // A chat's card memory grows by uneven amounts under ROCm's access rule (mortar 12-31: "hipMemSetAccess refused",
    // the grow tried again and again while the experts were thrown off the card).
    {
        maya::gpu::fake::set_access_by_running_sum(true);
        maya::gpu::fake::maps_reach_the_card_late(true);   // (the page fault of 12-31: zeroed before the map had landed)
        auto seat = mem::make_device_part_memory();
        const size_t G = 2u << 20, stride = 16 * G;
        char* const b = (char*) seat->range_open(0, 2, stride);
        CHECK(b != nullptr, "the card range opens");
        if (b != nullptr) {
            for (const size_t n : {(size_t) 3, (size_t) 4, (size_t) 9})
                CHECK(seat->range_fit(b, n * G), "every run grows to %zu pieces", n);
            CHECK(seat->range_held(b) == 2 * 9 * G, "held %zu", seat->range_held(b));
            CHECK(seat->range_fit(b, 0) && seat->range_fit(b, G), "given back and taken again");
            seat->range_close(b);
        }
        maya::gpu::fake::set_access_by_running_sum(false);
        maya::gpu::fake::maps_reach_the_card_late(false);
    }

    if (fails) {
        std::fprintf(stderr, "store_hip_ram_test: %d checks failed\n", fails);
        return 1;
    }
    std::fprintf(stderr, "store_hip_ram_test: ok (200 chats grown, parked and left; the bytes held returned to the start; the refusal path's retry lands the discard and the closed range's refused give-back dies with its unmap; the did-nothing unregister's registration outlives the successful answer and the seat's residency check lands only on pages that verifiably went)\n");
    return 0;
}