// tests/mm3_state_gate_test.cpp - which loaded engine may save conversations, what it says when it may
// not, and the byte sizes the .bin and a park's image are sized by (mm3_state_gate.hpp) - no GPU.
//
// The rule's point (M2, the a2 audit's MiniMax gap): saving does NOT depend on the cache layout any
// more - the streamed layout takes its rows from the host copy, the resident one (no KV streaming, and
// every conversation under --parallel) from the VRAM caches - so neither `streamed` nor `seqs` is an
// argument here, and the byte sizes are one rule for both. --tp and a loaded DSpark drafter stay out.
#include <algorithm>
#include <cstdio>
#include <string>

#include "mm3_state_gate.hpp"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using mm3::state_ok_rule;
    using mm3::state_refusal_note;
    using mm3::StateRows;
    using mm3::state_layer_bytes;
    using mm3::state_file_bytes;

    // the rule: the layouts are not asked - streamed and resident, solo and --parallel, all save;
    // the tensor-parallel path and a run with the drafter loaded do not
    CHECK(state_ok_rule(false, false));
    CHECK(!state_ok_rule(true, false));
    CHECK(!state_ok_rule(false, true));
    CHECK(!state_ok_rule(true, true));

    // the notes: no word where saves stand; a refusal says the setting is ignored, and --tp leads
    CHECK(state_refusal_note(false, false).empty());
    CHECK(state_refusal_note(true, false).find("SAGUARO_MM3_SLOT_DIR ignored") != std::string::npos);
    CHECK(state_refusal_note(true, false).find("--tp") != std::string::npos);
    CHECK(state_refusal_note(false, true).find("DSpark") != std::string::npos);
    CHECK(state_refusal_note(false, true).find("SAGUARO_MM3_SLOT_DIR ignored") != std::string::npos);
    CHECK(state_refusal_note(true, true) == state_refusal_note(true, false));   // (--tp is the whole story)

    // the sizes: one layer's rows are kcb + ksb + vcb + vsb + icb a position (a BF16 format has no
    // scales), the conversation n positions of it, the file every layer's - the streamed and the
    // resident cache write THESE bytes either way, so one layout's file restores on the other
    const StateRows i8{128 * 8, 4 * 8, 128 * 8, 4 * 8, 128 * 2};   // INT8 K and V, 8 heads, 128-wide keys
    CHECK(i8.per_pos() == 1024 + 32 + 1024 + 32 + 256);
    CHECK(state_layer_bytes(i8, 1000) == 1000 * i8.per_pos());
    CHECK(state_file_bytes(i8, 1000, 4) == 1000 * i8.per_pos() * 4);
    const StateRows bf{256 * 8, 0, 256 * 8, 0, 128 * 2};   // BF16: no scale arrays in the file
    CHECK(bf.per_pos() == 2048 + 2048 + 256);
    CHECK(state_layer_bytes(bf, 0) == 0);
    CHECK(state_file_bytes(bf, 1, 0) == 0);
    const StateRows fp4{64 * 8, 8 * 8, 128 * 8, 4 * 8, 128 * 2};   // FP4 K, INT8 V
    CHECK(fp4.per_pos() == 512 + 64 + 1024 + 32 + 256);

    // the walk: a layer's arrays in the file's order - K's codes, K's scales, V's codes, V's scales,
    // the index rows - each written for n positions, the inline path in position chunks, the park
    // worker in one fwrite of its staged image.  Whatever the chunk, the bytes walked are exactly the
    // image's and the file's, or a park would end with a file of the wrong size.
    const size_t ns[3] = {1, 1024, 262144};
    const StateRows fmts[3] = {i8, bf, fp4};
    for (const size_t n : ns)
        for (const StateRows& r : fmts)
            for (const size_t layers : {1u, 4u}) {
                const size_t rbs[5] = {r.kcb, r.ksb, r.vcb, r.vsb, r.icb};
                size_t walk = 0;
                for (size_t l = 0; l < layers; ++l)
                    for (const size_t rb : rbs)
                        for (size_t a = 0; a < n; a += 4096)
                            walk += std::min<size_t>(4096, n - a) * rb;
                CHECK(walk == state_file_bytes(r, n, layers));
            }

    std::printf("mm3_state_gate_test: ok\n");
    return 0;
}
