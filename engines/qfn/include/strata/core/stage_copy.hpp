// include/strata/core/stage_copy.hpp - SAGUARO_STREAM_STAGE: the prompt staging copies use streaming (x86
// non-temporal) stores, so that multi-megabyte blob copies into the upload ring do not evict what the CPU-side
// expert lanes and the caches were holding.  Ported from PolyStrata's src/poly/stage_copy.hpp
// (STRATA_POLY_STREAM_STAGE; MIT License, Copyright (c) the PolyStrata contributors,
// https://github.com/simplexai-labs/PolyStrata).
//
// Streaming stores help only where the CPU will not read the destination next: use this on copies into
// upload-only staging buffers (the prompt stager's pinned ring and the blob copies that fill it, from where
// the DMA takes the bytes), never on buffers a CPU expert is about to compute over - PolyStrata's rule for
// the same helper ("Keep this internal to expert staging").  The bytes are memcpy's bytes either way; the
// worker runs _mm_sfence() before the task's completion is published, exactly as upstream does before its
// caller publishes the job.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#endif

namespace strata::core {

inline constexpr bool stage_copy_streaming_available() {
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
    return true;
#else
    return false;
#endif
}

// Non-overlapping CPU copies into upload-only buffers.  Returns whether the streaming stores ran (false: the
// caller's CPU build takes plain memcpy; the bytes are identical either way).  The copy is published complete
// when this returns.  Ported from PolyStrata verbatim (the MIT notice above).
inline bool stage_copy_streaming(void* destination, const void* source, size_t bytes) {
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
    // Whole 64-byte lines avoid mixing ordinary and streaming stores within a
    // cache line on the measured x86 hosts. There is no size-based performance cutoff.
    // Two lines per iteration is only an unrolling choice; SSE2 stores need 16-byte alignment.
    constexpr size_t kCacheLineBytes = 64;
    constexpr size_t kBlockBytes = 2 * kCacheLineBytes;
    auto* d = static_cast<unsigned char*>(destination);
    auto* s = static_cast<const unsigned char*>(source);
    // Leave partial cache lines to ordinary stores; do not mix them with streaming stores in the same line.
    const size_t misalignment = reinterpret_cast<uintptr_t>(d) & (kCacheLineBytes - 1);
    const size_t head = (std::min)(bytes, (kCacheLineBytes - misalignment) & (kCacheLineBytes - 1));
    // No complete aligned line: copy normally, without issuing a streaming-store fence.
    if (bytes - head < kCacheLineBytes) {
        std::memcpy(d, s, bytes);
        return true;
    }
    if (head) {
        std::memcpy(d, s, head);
        d += head;
        s += head;
        bytes -= head;
    }
    while (bytes >= kBlockBytes) {
        const auto v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        const auto v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
        const auto v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
        const auto v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48));
        const auto v4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 64));
        const auto v5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 80));
        const auto v6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 96));
        const auto v7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 112));
        _mm_stream_si128(reinterpret_cast<__m128i*>(d), v0);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 16), v1);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 32), v2);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 48), v3);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 64), v4);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 80), v5);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 96), v6);
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 112), v7);
        d += kBlockBytes;
        s += kBlockBytes;
        bytes -= kBlockBytes;
    }
    if (bytes >= kCacheLineBytes) {
        _mm_stream_si128(reinterpret_cast<__m128i*>(d), _mm_loadu_si128(reinterpret_cast<const __m128i*>(s)));
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 16), _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16)));
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 32), _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32)));
        _mm_stream_si128(reinterpret_cast<__m128i*>(d + 48), _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48)));
        d += kCacheLineBytes;
        s += kCacheLineBytes;
        bytes -= kCacheLineBytes;
    }
    if (bytes) std::memcpy(d, s, bytes);
    // Drain this worker's streaming stores before its caller publishes task completion.
    // A fence on the coordinator thread would not drain the other workers' stores.
    _mm_sfence();
    return true;
#else
    (void) destination;
    (void) source;
    (void) bytes;
    return false;   // the caller's memcpy path; the engine's gate says so once, as upstream's does
#endif
}

/// SAGUARO_STREAM_STAGE, read once (0/unset: off - the stock memcpy).  Says once, as PolyStrata's
/// STRATA_POLY_STREAM_STAGE does, whether the streaming stores or the stock copies it got.
inline bool stream_stage_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_STREAM_STAGE");
        const bool want = v != nullptr && *v != '\0' && std::atoi(v) == 1;
        if (!want) return false;
        const bool have = stage_copy_streaming_available();
        std::fprintf(stderr, "saguaro prefill: SAGUARO_STREAM_STAGE: %s\n",
                     have ? "streaming CPU stores for expert staging (upload-only staging buffers)"
                          : "unsupported CPU build; stock copies");
        return have;
    }();
    return on;
}

/// The copies taken through stage_copy_to() below with the streaming stores, since the process started.
/// INFO stream_stage=1 with these numbers is what the prompt stager prints once: the proof the switch ran.
inline std::atomic<unsigned long long>& stream_stage_jobs() {
    static std::atomic<unsigned long long> n{0};
    return n;
}
inline std::atomic<unsigned long long>& stream_stage_bytes() {
    static std::atomic<unsigned long long> b{0};
    return b;
}
/// ... and the ones that stayed on stock memcpy (switch off, or a CPU build without the streaming stores).
inline std::atomic<unsigned long long>& stream_stage_plain_jobs() {
    static std::atomic<unsigned long long> n{0};
    return n;
}

/// One blob/row copy into an upload-only staging buffer: streaming stores with SAGUARO_STREAM_STAGE on an
/// SSE2 build, plain memcpy otherwise - the same bytes either way.  Returns whether the streaming stores ran;
/// both counts above are updated.  Call sites: the prompt stager's ring copies only (see the file header).
inline bool stage_copy_to(void* dst, const void* src, size_t bytes) {
    const bool on = stream_stage_enabled() && stage_copy_streaming_available();
    if (on) {
        stage_copy_streaming(dst, src, bytes);
        stream_stage_jobs().fetch_add(1, std::memory_order_relaxed);
        stream_stage_bytes().fetch_add(bytes, std::memory_order_relaxed);
        return true;
    }
    std::memcpy(dst, src, bytes);
    stream_stage_plain_jobs().fetch_add(1, std::memory_order_relaxed);
    return false;
}

}  // namespace strata::core
