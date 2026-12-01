// G14 (P40, sm_61): the SAGUARO_GDN_CHUNK arch gate - no GPU, no model.  With SAGUARO_GDN_CHUNK=1 the first
// prompt on a P40 died at 0 tokens: the forced chunked path launched gdn_chunk_kkt_kernel with its bank-padded
// tile (2 * CH * (S + 1) * 4 = 66048 B of dynamic shared memory) past the 64 KB (65536 B) opt-in ceiling of
// sm_60/61/62, the refused launch printed "gdn_chunk kkt: invalid argument" and check() exited the engine.
// The fix gates the force on which path the device can launch (gdn_chunk_path_of_cc) and packs the kkt tile
// at stride S - exactly 65536 B - where the pad does not fit.  These are the rules of that gate and the two
// sizes it turns on; the geometry constants mirror src/prefill/gdn_chunk.cu (S, CH).
#include <cstdio>

#include "strata/prefill/gdn_chunk.hpp"

using strata::prefill::gdn_chunk_path_of_cc;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    constexpr int S = 128, CH = 64;   // src/prefill/gdn_chunk.cu

    // the two kkt tile sizes: the bank-padded one is the P40 refusal (66048 > 65536), the packed one is
    // exactly at the Pascal ceiling - the two instantiations the launch site selects between.
    constexpr int kKktPaddedBytes = 2 * CH * (S + 1) * 4;   // 66048
    constexpr int kKktPackedBytes = 2 * CH * S * 4;         // 65536
    constexpr int kPascalOptInCeiling = 64 * 1024;          // sharedMemPerBlockOptin of sm_60/61/62
    CHECK(kKktPaddedBytes == 66048);
    CHECK(kKktPackedBytes == 65536);
    CHECK(kKktPaddedBytes > kPascalOptInCeiling);           // why sm_61 refused the launch (G14)
    CHECK(kKktPackedBytes <= kPascalOptInCeiling);          // the layout sm_6x can launch

    // path 1 (wmma): Volta only - wmma is sm_70+ and the 84 KB wmma tile needs Volta's 96 KB opt-in
    CHECK(gdn_chunk_path_of_cc(70) == 1);
    static_assert(gdn_chunk_path_of_cc(70) == 1, "constexpr");

    // path 2 (FP32 FMA): Volta and sm_6x (the 64 KB ceiling fits the packed tile)
    CHECK(gdn_chunk_path_of_cc(60) == 2);                   // GP100
    CHECK(gdn_chunk_path_of_cc(61) == 2);                   // the P40
    CHECK(gdn_chunk_path_of_cc(62) == 2);                   // Pascal 6.2
    static_assert(gdn_chunk_path_of_cc(61) == 2, "constexpr");

    // path 0 (refuse the switch, run the recurrence): everything else.  sm_72 (Xavier) has a 32 KB dynamic
    // opt-in - neither tile fits; sm_75+ is not a pre-sm_75 build, and its forced switch never reaches this
    // dispatch at all, but the rule must still not claim a path for it.
    CHECK(gdn_chunk_path_of_cc(72) == 0);
    CHECK(gdn_chunk_path_of_cc(75) == 0);
    CHECK(gdn_chunk_path_of_cc(80) == 0);
    CHECK(gdn_chunk_path_of_cc(86) == 0);
    CHECK(gdn_chunk_path_of_cc(89) == 0);
    CHECK(gdn_chunk_path_of_cc(90) == 0);
    CHECK(gdn_chunk_path_of_cc(120) == 0);
    static_assert(gdn_chunk_path_of_cc(72) == 0, "constexpr");

    // a failed capability query (0) and nonsense take the refusal, not a launch
    CHECK(gdn_chunk_path_of_cc(0) == 0);
    CHECK(gdn_chunk_path_of_cc(-1) == 0);

    if (failed == 0) std::printf("gdn_chunk_arch_gate_test: ok\n");
    return failed ? 1 : 0;
}
