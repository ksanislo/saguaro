// include/strata/prefill/mmq_staged_tiles.hpp - SAGUARO_Q36_STAGED_TILES: a prompt chunk's one grouped MMQ launch
// per expert product taken as several, one per row-count size class, so that a small expert's tile is as wide as
// its own rows instead of as wide as the launch's largest expert (X13, from PolyStrata's
// STRATA_POLY_STAGED_TILES: ref/polystrata/engine/src/poly/engine.cpp, moe_rows() with its tile_of()/parse and
// its per-class tb() bounds tables - MIT License, Copyright (c) the PolyStrata contributors,
// https://github.com/simplexai-labs/PolyStrata).
//
// A launch's tiles are as wide as the most rows one of its matrices has: with the median expert at a few dozen
// rows and a hot expert at hundreds, one launch over the layer's experts computes mostly padding (upstream's
// RX 5700 XT evidence: 43 % of the computed columns useful).  A size-class launch still runs over all n experts
// at their stride; its bounds table gives the class's experts their rows and every other expert an empty range.
// The rows go to xq class after class (the scatter's cursors are seeded from the same layout), so a class's
// launch reads its own experts' rows where they lie - upstream's words for the same table: "a round's rows lie
// class after class, and a class has bounds in which the other classes' experts have none ... so that a
// launch's tile is as wide as its class's largest expert needs".
//
// A row's product is the single launch's to the bit - a row's sum does not depend on the tile it is in -
// wherever llama.cpp's MMQ computes every output tile in one block with no stream-k K split; the caller gates
// on strata::prefill::mmq::whole_tiles() (its own words: "an expert's rows get the same bits in any such
// launch, whatever its group-mates and max_rows").  Default OFF: SAGUARO_Q36_STAGED_TILES unset, one launch.
//
// Host-only - the engine reads the experts' row counts where it already synchronises for the launch, builds
// these tables there, and seeds the device scatter from them.  No CUDA in this header: the rules are
// CPU-testable.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::prefill::mmq {

/// The most size classes a launch list makes (PolyStrata's kMaxStagedTiles): at most this - 1 row counts.
constexpr int kStagedTilesMax = 8;

/// "8,16,32": ascending positive row counts a comma apart (PolyStrata's STRATA_POLY_STAGED_TILES parse, down to
/// the < 100000 bound and the class cap).  false when the value is malformed, with `out` cleared; empty or null
/// `v`: false, `out` cleared.
inline bool staged_tiles_parse(const char* v, std::vector<int>& out) {
    out.clear();
    if (v == nullptr || *v == '\0') return false;
    bool ok = true;
    for (const char* p = v; *p && ok;) {
        char* end = nullptr;
        const long x = std::strtol(p, &end, 10);
        ok = end != p && x > 0 && x < 100000 && (out.empty() || x > out.back()) && (*end == ',' || *end == '\0') &&
             (int) out.size() < kStagedTilesMax - 1;
        out.push_back((int) x);
        p = *end ? end + 1 : end;
    }
    if (!ok) out.clear();
    return ok;
}

/// SAGUARO_Q36_STAGED_TILES, read once (a malformed value is said once and taken as unset, as upstream says
/// and ignores it).  Empty: the switch is off and the prompt MMQ keeps its one launch per product.
inline const std::vector<int>& staged_tiles() {
    static const std::vector<int> tiles = [] {
        std::vector<int> t;
        const char* v = std::getenv("SAGUARO_Q36_STAGED_TILES");
        if (v != nullptr && *v && !staged_tiles_parse(v, t)) {
            std::fprintf(stderr, "saguaro q36: SAGUARO_Q36_STAGED_TILES=%s is not ascending row counts a comma "
                                 "apart: ignored\n", v);
        }
        return t;
    }();
    return tiles;
}

/// The size class of `rows` experts among `tiles` (PolyStrata's tile_of): the first class whose bound reaches
/// them, the last class for everything above every bound.  `tiles` non-empty; there are tiles.size() + 1.
inline int staged_tile_class(int rows, const std::vector<int>& tiles) {
    int c = 0;
    while (c < (int) tiles.size() && rows > tiles[(size_t) c]) ++c;
    return c;
}

/// Class `k`'s MMQ bounds over `n` experts with row counts `cnt` (the expert order the rows are laid out in):
/// out[0..n], monotone, with out[e+1] - out[e] the rows class k takes of expert e - all of them for a member
/// (cnt[e] > 0 with class cnt[e] == k) and none for every other expert.  Class k's rows start at `base` in xq
/// (where the classes before it left off).  Returns the position after the class; `most` gets the most rows one
/// member has (0: no rows in the class, its launch can be skipped).
inline int64_t staged_class_bounds(const int32_t* cnt, int n, const std::vector<int>& tiles, int k, int64_t base,
                                   int32_t* out, int* most) {
    int64_t at = base;
    int mx = 0;
    for (int e = 0; e < n; ++e) {
        out[e] = (int32_t) at;
        if (cnt[e] > 0 && staged_tile_class((int) cnt[e], tiles) == k) {
            at += cnt[e];
            if (cnt[e] > mx) mx = cnt[e];
        }
    }
    out[n] = (int32_t) at;
    if (most != nullptr) *most = mx;
    return at;
}

/// The whole class layout of one layer's rows: writes tab[(tiles.size() + 1) * (n + 1)] (class k's bounds at
/// tab + k * (n + 1), classes laid over the same xq one after another), most[tiles.size() + 1] (the rows' tile
/// width per class), and cur[n] - expert e's first row in that layout, the seed for the device scatter's write
/// cursors.  Returns the total rows (the sum of `cnt`: every expert's rows fall in exactly one class).
/// `tiles` non-empty; `cnt` non-null.
inline int64_t staged_class_layout(const int32_t* cnt, int n, const std::vector<int>& tiles, int32_t* tab,
                                   int* most, int32_t* cur) {
    const int n_tile = (int) tiles.size() + 1;
    int64_t at = 0;
    for (int k = 0; k < n_tile; ++k)
        at = staged_class_bounds(cnt, n, tiles, k, at, tab + (size_t) k * (n + 1), most != nullptr ? &most[k] : nullptr);
    for (int e = 0; e < n; ++e)
        if (cur != nullptr) cur[e] = tab[(size_t) staged_tile_class((int) cnt[e], tiles) * (n + 1) + e];
    return at;
}

}  // namespace strata::prefill::mmq
