// X13 (PolyStrata shared-path gains): the SAGUARO_Q36_STAGED_TILES host rules - no GPU, no model.  The parse,
// the class rule and the per-class bounds/cursor layout come from strata/prefill/mmq_staged_tiles.hpp, the one
// definition the engine's dispatch and this test both read (a re-declared copy here would stay green while the
// real rule drifted).  The exactness of the class launches themselves is whole_tiles()' card-side claim plus
// the card's gdn/MMQ-style parity runs; what is pinned here is that the tables those launches read partition
// the rows exactly as the single id-order launch covers them.
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

#include "strata/prefill/mmq_staged_tiles.hpp"

using strata::prefill::mmq::kStagedTilesMax;
using strata::prefill::mmq::staged_class_bounds;
using strata::prefill::mmq::staged_class_layout;
using strata::prefill::mmq::staged_tile_class;
using strata::prefill::mmq::staged_tiles_parse;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void check_layout(const std::vector<int32_t>& cnt, const std::vector<int>& tiles) {
    const int n = (int) cnt.size(), n_tile = (int) tiles.size() + 1;
    std::vector<int32_t> tab((size_t) n_tile * (n + 1)), cur((size_t) n);
    std::vector<int> most((size_t) n_tile);
    const int64_t total = staged_class_layout(cnt.data(), n, tiles, tab.data(), most.data(), cur.data());
    const int64_t sum = std::accumulate(cnt.begin(), cnt.end(), (int64_t) 0);
    CHECK(total == sum);
    for (int k = 0; k < n_tile; ++k) {
        const int32_t* b = tab.data() + (size_t) k * (n + 1);
        int mx = 0;
        for (int e = 0; e < n; ++e) {
            CHECK(b[e] <= b[e + 1]);   // monotone: the launch reads a tiling, not a scatter
            const bool member = cnt[e] > 0 && staged_tile_class((int) cnt[e], tiles) == k;
            if (member) {
                CHECK(b[e + 1] - b[e] == cnt[e]);   // a member takes exactly its rows
                if (cnt[e] > mx) mx = (int) cnt[e];
            } else {
                CHECK(b[e + 1] == b[e]);            // every other expert has an empty range
            }
        }
        CHECK(most[k] == mx);
    }
    // every row of xq is in exactly one class: the class ranges tile [0, total) with no gap or overlap
    std::vector<char> seen((size_t) total, 0);
    for (int k = 0; k < n_tile; ++k) {
        const int32_t* b = tab.data() + (size_t) k * (n + 1);
        for (int e = 0; e < n; ++e)
            if (cnt[e] > 0 && staged_tile_class((int) cnt[e], tiles) == k) {
                for (int32_t r = b[e]; r < b[e + 1]; ++r) {
                    CHECK(r >= 0 && r < total && !seen[(size_t) r]);
                    seen[(size_t) r] = 1;
                }
            }
    }
    for (int64_t r = 0; r < total; ++r) CHECK(seen[(size_t) r]);
    // the cursors: expert e starts writing at its own class table's bound
    for (int e = 0; e < n; ++e)
        CHECK(cur[e] == tab[(size_t) staged_tile_class((int) cnt[e], tiles) * (n + 1) + e]);
    // classes run side by side: class k starts where class k - 1's last bound ended
    for (int k = 1; k < n_tile; ++k)
        CHECK(tab[(size_t) k * (n + 1)] == tab[(size_t) (k - 1) * (n + 1) + n]);
}

int main() {
    // the parse (PolyStrata's STRATA_POLY_STAGED_TILES rule, kept to the letter)
    std::vector<int> t;
    CHECK(staged_tiles_parse("8,16,32", t) && t == std::vector<int>({8, 16, 32}));
    CHECK(staged_tiles_parse("8", t) && t == std::vector<int>({8}));
    CHECK(staged_tiles_parse("8,", t) && t == std::vector<int>({8}));   // trailing comma: accepted upstream too
    CHECK(!staged_tiles_parse("", t) && t.empty());
    CHECK(!staged_tiles_parse(nullptr, t));
    CHECK(!staged_tiles_parse("0", t) && t.empty());
    CHECK(!staged_tiles_parse("-4", t) && t.empty());
    CHECK(!staged_tiles_parse("16,8", t));        // not ascending
    CHECK(!staged_tiles_parse("8,8", t));         // not strictly ascending
    CHECK(!staged_tiles_parse("8,x", t));
    CHECK(!staged_tiles_parse("8;16", t));
    CHECK(!staged_tiles_parse("100000", t));      // the < 100000 bound
    CHECK(staged_tiles_parse("99999", t) && t == std::vector<int>({99999}));
    CHECK(staged_tiles_parse("1,2,3,4,5,6,7", t) && t.size() == 7);   // kStagedTilesMax - 1 counts: ok
    CHECK(!staged_tiles_parse("1,2,3,4,5,6,7,8", t));                 // and one more: refused whole
    static_assert(kStagedTilesMax == 8, "PolyStrata's cap");

    // the class rule (upstream's tile_of): the bound is inclusive, the last class takes everything above
    const std::vector<int> tiles = {8, 16, 32};
    CHECK(staged_tile_class(1, tiles) == 0);
    CHECK(staged_tile_class(8, tiles) == 0);
    CHECK(staged_tile_class(9, tiles) == 1);
    CHECK(staged_tile_class(16, tiles) == 1);
    CHECK(staged_tile_class(17, tiles) == 2);
    CHECK(staged_tile_class(32, tiles) == 2);
    CHECK(staged_tile_class(33, tiles) == 3);
    CHECK(staged_tile_class(0, tiles) == 0);   // never a member: staged_class_bounds skips cnt == 0

    // one class: rows only of its members, in expert order, from the base it is given
    {
        const std::vector<int32_t> cnt = {3, 20, 0, 7, 30, 12};
        int32_t out[7];
        int most = -1;
        const int64_t end = staged_class_bounds(cnt.data(), 6, tiles, 1, 100, out, &most);
        CHECK(most == 12);   // expert 5's 12 rows: the class's only member (3/7 are class 0, 20/30 are class 2)
        CHECK(end == 100 + 12);
        for (int e = 0; e < 6; ++e) CHECK(out[e] == 100);
        CHECK(out[6] == 112);
    }

    // whole layouts: a handful of count shapes, from all-zero (a chunk that routes nothing) to one hot expert
    check_layout({}, {8, 16, 32});
    check_layout(std::vector<int32_t>(64, 0), {8, 16, 32});
    check_layout({10, 3, 0, 20, 7}, {8, 16});
    check_layout({100, 1, 1, 1, 90, 8, 8, 9, 129, 7}, {8, 16, 32});
    check_layout(std::vector<int32_t>(256, 16), {8, 16, 32});
    {
        std::vector<int32_t> cnt(256, 0);
        for (int e = 0; e < 256; ++e) cnt[(size_t) e] = (int32_t) ((e * 37) % 200);   // a spread like a real prompt
        check_layout(cnt, {8, 16, 32});
    }
    {
        std::vector<int32_t> cnt(256, 3);
        cnt[0] = 3000;   // one hot expert among small ones: the shape the classes exist for
        check_layout(cnt, {8, 16, 32});
    }
    // a single-bound list is still n_tile = 2 classes
    check_layout({9, 9, 8, 17, 0}, {8});

    std::printf("mmq_staged_tiles_test: %s (%d failures)\n", failed ? "FAIL" : "ok", failed);
    return failed ? 1 : 0;
}
