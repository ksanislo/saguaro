// src/ling/ling_elastic.hpp - the elastic K/V reservation's size arithmetic (the LF1 fix): one granule-aligned
// pair of ctx-row regions per MLA layer inside Model::kv_reserve_gpu's address-space reservation, and the
// drafter (MTP) block's own pair appended after the trunk's span.  Pure arithmetic - no CUDA - so
// tests/ling_unit_test.cpp pins it on CPU: granules of a region that stands outside the reservation can never
// be mapped (the 12-02 T4 smoke died exactly there, ling_model.cu's "could not map a context-cache granule").
#pragma once

#include <cstddef>
#include <cstdint>

namespace ling::elastic {

inline size_t align_up(size_t n, size_t a) { return (n + a - 1) / a * a; }

// One granule-aligned run inside a kv_reserve_gpu reservation.
struct Region {
    uint64_t off = 0;  // bytes from the reservation's base, on a granule bound
    uint64_t cap = 0;  // bytes, granule-rounded
    size_t row = 0;    // cache bytes of one token row
};

// Place an MLA layer's two ctx-row regions (lat, then k_pe) after the reservation's span has reached `va`,
// and report the span's new end through `va_end`.  The drafter's cache is exactly one such pair appended
// after the trunk's span - so the reservation must be sized through it when the GPU hosts the drafter:
// the drafter's granules land at off .. va_end, and one mapped beyond the reserved bytes fails.
inline void mla_pair(uint64_t va, size_t ctx, size_t lat_row, size_t kpe_row, size_t gran,
                     Region out[2], uint64_t* va_end) {
    out[0].off = align_up(va, gran);
    out[0].cap = align_up(ctx * lat_row, gran);
    out[0].row = lat_row;
    out[1].off = align_up(out[0].off + out[0].cap, gran);
    out[1].cap = align_up(ctx * kpe_row, gran);
    out[1].row = kpe_row;
    *va_end = out[1].off + out[1].cap;
}

}  // namespace ling::elastic
