// runtime/conv/tests/store_hip_ram_test.cpp - hip_chat_ram-145 step 3: on AMD a chat that leaves RAM gives its
// memory back.  The store over the real device seat (mem::DevicePartMemory + backend_cuda.cpp) on a fake card
// that behaves like HIP: a registered page's device pointer is a DIFFERENT address from its host's
// (gpu::fake's disjoint_device_pointer - the RX 9070 XT's answer, so the seat's same_address() probe reads
// "pinned memory cannot grow in place" and the in-place range is refused: the part moves as it grows), and
// the driver refuses one unregister (fail_next_unregistrations(1) - the probe's).  200 chats each grow, park
// and leave; the bytes the fake holds return to the start, and the one refused give-back lands (the seat's
// retry) instead of being held until a restart - the mortar day's 31 GiB of "other" in miniature.
// CPU only: the fake's device and pinned memory is host memory underneath; no card, no engine.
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

    if (fails) {
        std::fprintf(stderr, "store_hip_ram_test: %d checks failed\n", fails);
        return 1;
    }
    std::fprintf(stderr, "store_hip_ram_test: ok (200 chats grown, parked and left; the bytes held returned to the start)\n");
    return 0;
}