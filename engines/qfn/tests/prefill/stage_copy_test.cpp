// X13 (PolyStrata shared-path gains): SAGUARO_STREAM_STAGE - the streaming expert-staging copy, no GPU.  The
// copy itself is PolyStrata's stage_copy_streaming (MIT, ref/polystrata/engine/src/poly/stage_copy.hpp)
// carried into strata/core/stage_copy.hpp; the engine calls it through stage_copy_to() only where the
// destination is an upload-only pinned staging buffer (the prompt stager's ring, the stager's blob copies) -
// streaming stores bypass the cache the experts' CPU-side reads live in, so they belong on copies the CPU
// never reads back.  What is pinned here: the bytes come across identical for every size around the cache
// lines the copy special-cases (head/tail ordinary stores, whole 64-byte lines streamed, the 128-byte
// unrolled block), nothing is written outside [dst, dst + n), the destination's own alignment (head
// correction) is what makes the SSE2 stores legal, and the switch decides streaming vs stock memcpy.
//
// The switch is cached on first use, so this binary runs the ON side (env set before the first call) and the
// availability predicate; the stock path is the same bytes through the documented memcpy fallback, exercised
// here by calling stage_copy_streaming / std::memcpy directly.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/core/stage_copy.hpp"

using strata::core::stage_copy_streaming;
using strata::core::stage_copy_streaming_available;
using strata::core::stage_copy_to;
using strata::core::stream_stage_enabled;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void one_copy(size_t n, size_t dst_off, size_t src_off) {
    std::vector<unsigned char> src(64 + n + 64);
    // a 64-byte-aligned arena with canaries: dst's base is aligned, the copy may touch neither byte beyond
    std::vector<unsigned char> arena(64 + n + 64);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (unsigned char) (i * 131 + n * 7 + src_off);
    std::memset(arena.data(), 0xA5, arena.size());
    unsigned char* dst = arena.data() + 64 + dst_off;
    const bool streamed = stage_copy_streaming(dst, src.data() + src_off, n);
    (void) streamed;
    CHECK(std::memcmp(dst, src.data() + src_off, n) == 0);
    for (size_t i = 0; i < 64; ++i) CHECK(arena[i] == 0xA5);   // nothing before dst
    for (size_t i = 64 + dst_off + n; i < arena.size(); ++i) CHECK(arena[i] == 0xA5);   // and nothing past the end
}

int main() {
    setenv("SAGUARO_STREAM_STAGE", "1", 1);   // before the first read: stream_stage() caches on first use
    CHECK(stream_stage_enabled());
    // on x86-64 / any SSE2 build the streaming stores are available; elsewhere the copy says so and stays
    // plain - the engine's gate takes this predicate as its capability answer (PolyStrata's same check)
    std::printf("stage_copy: streaming %s\n", stage_copy_streaming_available() ? "available" : "not (plain copies)");

    // every shape around the copy's cache-line handling: head of 0..63 bytes, tails of 0..63, whole 64-byte
    // lines, and 128-byte unrolled blocks - with both source and destination misaligned
    const std::vector<size_t> ns = {0, 1, 15, 16, 63, 64, 65, 127, 128, 129, 191, 192, 193, 256, 4095, 4096, 4129},
                          offs = {0, 1, 8, 13, 16, 32, 63};
    for (size_t n : ns)
        for (size_t doff : offs)
            for (size_t soff : offs)
                one_copy(n, doff, soff);

    // stage_copy_to: the switch's own path.  With the switch on and SSE2 present every copy streams (and the
    // counters count it); without SSE2 every copy is the stock memcpy (and counted there).  Same bytes either
    // way, which is the whole promise: the counters below are the "it ran" proof the engine prints.
    {
        std::vector<unsigned char> src(1 << 16), dst((size_t) 1 << 16);
        for (size_t i = 0; i < src.size(); ++i) src[i] = (unsigned char) (i ^ 0x5A);
        const unsigned long long j0 = strata::core::stream_stage_jobs().load();
        const unsigned long long b0 = strata::core::stream_stage_bytes().load();
        const unsigned long long p0 = strata::core::stream_stage_plain_jobs().load();
        CHECK(stage_copy_to(dst.data(), src.data(), src.size()));
        CHECK(std::memcmp(dst.data(), src.data(), src.size()) == 0);
        const bool streamed = stage_copy_streaming_available();
        if (streamed) {
            CHECK(strata::core::stream_stage_jobs().load() == j0 + 1);
            CHECK(strata::core::stream_stage_bytes().load() == b0 + src.size());
        } else {
            CHECK(strata::core::stream_stage_plain_jobs().load() == p0 + 1);
        }
        // a copy smaller than a cache line is the documented memcpy fallback inside the helper
        unsigned char one = 0;
        CHECK(stage_copy_to(&one, src.data(), 1) == streamed);
        CHECK(one == src[0]);
    }

    // the streaming copy vs the stock one, same buffer, repeated: identical bytes (what the card reads)
    {
        std::vector<unsigned char> src(300000), a(300000), b(300000);
        for (size_t i = 0; i < src.size(); ++i) src[i] = (unsigned char) (i * 31 + 7);
        std::memcpy(b.data(), src.data(), src.size());
        CHECK(stage_copy_streaming(a.data(), src.data(), src.size()));
        CHECK(a == b);
    }

    std::printf("stage_copy_test: %s (%d failures)\n", failed ? "FAIL" : "ok", failed);
    return failed ? 1 : 0;
}
