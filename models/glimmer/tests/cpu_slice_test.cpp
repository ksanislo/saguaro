// GL0.8's CPU slice tests, CPU-only.  Three things the plan names:
//
//   1. the tiers (scalar / AVX1 / AVX2 / AVX-512) bitwise equal on every weight type - the dot's order
//      is fixed, so the tier a CPU runs never changes an answer (DS4's rule);
//   2. card share + cpu share = the unsplit FFN within E1 on the CPU, at 5 / 10 / 25 / 30 % - the split
//      is exact up to the one extra rounding the join adds;
//   3. the tiny and slice goldens - the FFN share against llama.cpp's committed seams.
//
// The synthetic halves (1, 2) need no fixtures.  The golden half (3) reads the tiny GGUF and the GLD1
// goldens the glimmer_fixtures ctest test writes; it is skipped when they are not there (a build without
// python3, or before the fixtures run).
#include "glimmer/kernels/cpu_slice.hpp"

#ifndef GLIMMER_CPU_SLICE_NO_FIXTURES
#include "glimmer/ref/fixture.hpp"
#endif

#include "maya/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace glimmer::kernels;

static int g_fail = 0, g_checks = 0;
static double g_worst_split = 0.0;

#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                             \
    } while (0)

// ---- a deterministic RNG (the tree has no shared one; this is the tests' own)
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float f32() { return (float) ((double) (next() >> 11) / 9007199254740992.0) * 2.0f - 1.0f; }
    int below(int n) { return (int) (next() % (uint64_t) n); }
};

static void put16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xFF);
    p[1] = (uint8_t) (v >> 8);
}

// ---- synthetic weights.  Each generator fills `n_rows` rows of `n_cols` elements of `type`, the rows
// contiguous (the layout ffn_share and gl0-4's gemv both read).  The quantised blocks get valid, in-range
// scales and mins so the dequant stays finite; the codes are random.

static void fill_f32(uint8_t* buf, int64_t n_rows, int64_t n_cols, Rng& r) {
    float* f = (float*) buf;
    for (int64_t i = 0, n = n_rows * n_cols; i < n; ++i) f[i] = r.f32();
}

static void fill_q4_0(uint8_t* buf, int64_t n_rows, int64_t n_cols, Rng& r) {
    const int64_t nb = n_cols / 32;
    for (int64_t row = 0; row < n_rows; ++row) {
        uint8_t* p = buf + (size_t) row * (size_t) nb * 18;
        for (int64_t b = 0; b < nb; ++b, p += 18) {
            put16(p, maya::kernels::f16_from_f32(0.02f + 0.05f * r.f32()));
            for (int j = 0; j < 16; ++j) p[2 + j] = (uint8_t) r.below(256);
        }
    }
}

static void fill_q8_0(uint8_t* buf, int64_t n_rows, int64_t n_cols, Rng& r) {
    const int64_t nb = n_cols / 32;
    for (int64_t row = 0; row < n_rows; ++row) {
        uint8_t* p = buf + (size_t) row * (size_t) nb * 34;
        for (int64_t b = 0; b < nb; ++b, p += 34) {
            put16(p, maya::kernels::f16_from_f32(0.02f + 0.05f * r.f32()));
            for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t) (int8_t) r.below(255) - 127 + 1;
        }
    }
}

// Q4_K's 12 scale/min bytes pack eight 6-bit scales and eight 6-bit mins the way ggml's scale_min_k4
// unpacks them (linear_body.inc): the low four subblocks keep their six bits in bytes 0..7, the high
// four borrow their top two bits from bytes 0..7 and their low four share bytes 8..11 with the mins.
static void pack_q4_k_scales(uint8_t* h, const int scale[8], const int minn[8]) {
    for (int j = 0; j < 4; ++j) {
        h[j] = (uint8_t) ((scale[j] & 0x3F) | ((scale[j + 4] >> 4) << 6));
        h[4 + j] = (uint8_t) ((minn[j] & 0x3F) | ((minn[j + 4] >> 4) << 6));
    }
    for (int j = 4; j < 8; ++j)
        h[8 + (j - 4)] = (uint8_t) ((scale[j] & 0x0F) | ((minn[j] & 0x0F) << 4));
}

static void fill_q4_k(uint8_t* buf, int64_t n_rows, int64_t n_cols, Rng& r) {
    const int64_t nb = n_cols / 256;
    for (int64_t row = 0; row < n_rows; ++row) {
        uint8_t* p = buf + (size_t) row * (size_t) nb * 144;
        for (int64_t b = 0; b < nb; ++b, p += 144) {
            put16(p, maya::kernels::f16_from_f32(0.01f + 0.02f * r.f32()));       // d
            put16(p + 2, maya::kernels::f16_from_f32(0.005f + 0.01f * r.f32()));  // dmin
            int scale[8], minn[8];
            for (int j = 0; j < 8; ++j) {
                scale[j] = 1 + r.below(62);  // nonzero so no subblock collapses to zero
                minn[j] = r.below(63);
            }
            pack_q4_k_scales(p + 4, scale, minn);
            for (int j = 0; j < 128; ++j) p[16 + j] = (uint8_t) r.below(256);
        }
    }
}

static std::vector<uint8_t> gen_weights(int type, int64_t n_rows, int64_t n_cols, uint64_t seed) {
    std::vector<uint8_t> buf(weight_bytes(type, n_cols, n_rows));
    Rng r(seed);
    switch (type) {
        case kF32: fill_f32(buf.data(), n_rows, n_cols, r); break;
        case kQ4_0: fill_q4_0(buf.data(), n_rows, n_cols, r); break;
        case kQ8_0: fill_q8_0(buf.data(), n_rows, n_cols, r); break;
        case kQ4_K: fill_q4_k(buf.data(), n_rows, n_cols, r); break;
        default: throw std::runtime_error("test: no generator for type " + std::to_string(type));
    }
    return buf;
}

// ---- the tiers this CPU runs, scalar first (the order every tier reproduces)
static std::vector<int> tiers_ok() {
    std::vector<int> t;
    for (int tier = kCpuSliceScalar; tier <= kCpuSliceAvx512; ++tier)
        if (ffn_share_tier_ok(tier)) t.push_back(tier);
    return t;
}

static const char* tier_name(int t) {
    switch (t) {
        case kCpuSliceScalar: return "scalar";
        case kCpuSliceAvx1: return "avx1";
        case kCpuSliceAvx2: return "avx2";
        case kCpuSliceAvx512: return "avx512";
        default: return "?";
    }
}

// ---- 1. the tiers bitwise equal, on every type the synthetic generators cover.  One share, one run a
// tier, the act and the down compared byte for byte against the scalar tier's.
static void test_tier_parity() {
    const int64_t E = 256, FF = 512, rows = 2;
    const int j0 = 64, j1 = 64 + 200;  // a share that is not block-aligned on the down's slice
    const int types[] = {kF32, kQ4_0, kQ8_0, kQ4_K};
    const std::vector<int> tiers = tiers_ok();
    CHECK(tiers.size() >= 1, "no tier runs");

    for (int type : types) {
        const auto gate = gen_weights(type, FF, E, 0xC0FFEEu + type);
        const auto up = gen_weights(type, FF, E, 0xBEEFu + type);
        const auto down = gen_weights(type, E, FF, 0xFEEDu + type);
        std::vector<float> x((size_t) rows * (size_t) E);
        Rng r(0xA5 + type);
        for (auto& v : x) v = r.f32();

        std::vector<float> act0((size_t) rows * (size_t) (j1 - j0)), dn0((size_t) rows * (size_t) E);
        ffn_share(type, gate.data(), up.data(), down.data(), x.data(), act0.data(), dn0.data(), E, FF, j0,
                  j1, rows, 1, nullptr, tiers.front());

        for (int t : tiers) {
            std::vector<float> act((size_t) rows * (size_t) (j1 - j0)), dn((size_t) rows * (size_t) E);
            ffn_share(type, gate.data(), up.data(), down.data(), x.data(), act.data(), dn.data(), E, FF,
                      j0, j1, rows, 1, nullptr, t);
            const bool act_same = std::memcmp(act0.data(), act.data(), act0.size() * sizeof(float)) == 0;
            const bool dn_same = std::memcmp(dn0.data(), dn.data(), dn0.size() * sizeof(float)) == 0;
            CHECK(act_same && dn_same, "type %d tier %s differs from %s", type, tier_name(t),
                  tier_name(tiers.front()));
        }
    }
    std::printf("glimmer_cpu_slice_test: tier parity over %zu tiers x %d types\n", tiers.size(),
                (int) (sizeof(types) / sizeof(types[0])));
}

// ---- 2. card share + cpu share = the unsplit FFN.  The unsplit is the same kernel over the whole
// n_ff; the split is two shares whose partial downs the runtime would sum.  The only difference is the
// join's one extra rounding, so this is tight - reported against E1's bar below.
static void test_split() {
    const int64_t E = 256, FF = 512, rows = 2;
    const int types[] = {kF32, kQ4_K};
    const int percents[] = {5, 10, 25, 30};
    const std::vector<int> tiers = tiers_ok();
    const int tier = tiers.front();

    for (int type : types) {
        const auto gate = gen_weights(type, FF, E, 0x510EEDu + type);
        const auto up = gen_weights(type, FF, E, 0x510EF0u + type);
        const auto down = gen_weights(type, E, FF, 0x510EF3u + type);
        std::vector<float> x((size_t) rows * (size_t) E);
        Rng r(0x51 + type);
        for (auto& v : x) v = r.f32();

        std::vector<float> unsplit((size_t) rows * (size_t) E);
        ffn_share(type, gate.data(), up.data(), down.data(), x.data(), nullptr, unsplit.data(), E, FF, 0,
                  FF, rows, 1, nullptr, tier);

        for (int pct : percents) {
            const int64_t cut = (FF * pct + 50) / 100;  // the card's share [0, cut), the cpu's [cut, FF)
            if (cut <= 0 || cut >= FF) continue;
            std::vector<float> dcard((size_t) rows * (size_t) E), dcpu((size_t) rows * (size_t) E);
            std::vector<float> acard((size_t) rows * (size_t) cut), acpu((size_t) rows * (size_t) (FF - cut));
            ffn_share(type, gate.data(), up.data(), down.data(), x.data(), acard.data(), dcard.data(), E,
                      FF, 0, cut, rows, 1, nullptr, tier);
            ffn_share(type, gate.data(), up.data(), down.data(), x.data(), acpu.data(), dcpu.data(), E,
                      FF, cut, FF, rows, 1, nullptr, tier);

            double max_abs = 0, max_want = 0;
            for (size_t i = 0; i < unsplit.size(); ++i) {
                const double sum = (double) dcard[i] + (double) dcpu[i];
                const double e = std::fabs(sum - (double) unsplit[i]);
                if (e > max_abs) max_abs = e;
                max_want = std::fmax(max_want, std::fabs((double) unsplit[i]));
            }
            const double rel = max_want > 0 ? max_abs / max_want : max_abs;
            g_worst_split = std::fmax(g_worst_split, rel);
            CHECK(rel <= 1e-4, "type %d split %d%%: rel %.3g > 1e-4", type, pct, rel);

            // the act halves must tile the unsplit's intermediate: the gate/up are per-column, so each
            // share's act is the unsplit's act over its own columns
            std::vector<float> act_full((size_t) rows * (size_t) FF), dn_full((size_t) rows * (size_t) E);
            ffn_share(type, gate.data(), up.data(), down.data(), x.data(), act_full.data(), dn_full.data(),
                      E, FF, 0, FF, rows, 1, nullptr, tier);
            double act_abs = 0, act_want = 0;
            for (int64_t i = 0; i < rows; ++i) {
                for (int64_t j = 0; j < cut; ++j) {
                    const double e = std::fabs((double) acard[(size_t) i * cut + j] -
                                               (double) act_full[(size_t) i * FF + j]);
                    act_abs = std::fmax(act_abs, e);
                    act_want = std::fmax(act_want, std::fabs((double) act_full[(size_t) i * FF + j]));
                }
                for (int64_t j = cut; j < FF; ++j) {
                    const double e = std::fabs((double) acpu[(size_t) i * (FF - cut) + (j - cut)] -
                                               (double) act_full[(size_t) i * FF + j]);
                    act_abs = std::fmax(act_abs, e);
                    act_want = std::fmax(act_want, std::fabs((double) act_full[(size_t) i * FF + j]));
                }
            }
            const double act_rel = act_want > 0 ? act_abs / act_want : act_abs;
            CHECK(act_rel <= 1e-5, "type %d split %d%% act: rel %.3g > 1e-5", type, pct, act_rel);
        }
    }
    std::printf("glimmer_cpu_slice_test: split vs unsplit, worst rel %.3g (bar 1e-4)\n", g_worst_split);
}

#ifndef GLIMMER_CPU_SLICE_NO_FIXTURES
// ---- 3. the tiny and slice goldens: the FFN share against llama.cpp's committed ffn_out.  The FFN's
// input is the golden's own ffn_norm seam, so this tests the slice's arithmetic alone.
static bool file_exists(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    return in.good();
}

static void test_golden() {
    if (glimmer::ref::fixture_dir().empty()) {
        std::printf("glimmer_cpu_slice_test: no GLIMMER_FIXTURE_DIR - golden half skipped\n");
        return;
    }
    const std::string model_path = glimmer::ref::fixture("tiny-glimmer.gguf");
    const std::string gold_path = glimmer::ref::fixture("tiny-glimmer.full.gld");
    if (!file_exists(model_path) || !file_exists(gold_path)) {
        std::printf("glimmer_cpu_slice_test: fixtures not present - golden half skipped\n");
        return;
    }
    using namespace glimmer::ref;
    const Golden g(gold_path);
    const Model m(model_path);
    const int64_t E = (int64_t) m.u("muse-glimmer.embedding_length");
    const int64_t FF = (int64_t) m.u("muse-glimmer.feed_forward_length");
    const int64_t nb = (int64_t) m.u("muse-glimmer.block_count");
    const int64_t T = (int64_t) g.tokens().size();
    const std::vector<int> tiers = tiers_ok();
    const int tier = tiers.front();
    double worst = 0;

    for (int64_t il = 0; il < nb; ++il) {
        const std::string pre = "blk." + std::to_string(il) + ".";
        const std::string sfx = "-" + std::to_string(il);
        if (!g.has("llama.ffn_norm" + sfx) || !g.has("llama.ffn_out" + sfx)) continue;
        const int type = (int) m.type(pre + "ffn_gate.weight");
        const float* x = g.at("llama.ffn_norm" + sfx).f.data();
        std::vector<float> down((size_t) T * (size_t) E);
        ffn_share(type, m.raw(pre + "ffn_gate.weight"), m.raw(pre + "ffn_up.weight"),
                  m.raw(pre + "ffn_down.weight"), x, nullptr, down.data(), E, FF, 0, FF, T, 1, nullptr,
                  tier);
        const Diff d = diff(down, g.at("llama.ffn_out" + sfx));
        worst = std::fmax(worst, d.rel());
        CHECK(d.rel() <= 1e-5, "ffn_out%s: rel %.3g > 1e-5", sfx.c_str(), d.rel());
    }
    std::printf("glimmer_cpu_slice_test: tiny goldens, worst rel %.3g (bar 1e-5)\n", worst);

    // the committed 2-block slice, if it is there
    const std::string slice_path = glimmer::ref::fixture("tiny-glimmer.slice.gguf");
    if (file_exists(slice_path)) {
        const Model cut(slice_path);
        const int64_t cnb = (int64_t) cut.u("muse-glimmer.block_count");
        double cw = 0;
        for (int64_t il = 0; il < cnb; ++il) {
            const std::string pre = "blk." + std::to_string(il) + ".";
            const std::string sfx = "-" + std::to_string(il);
            if (!g.has("llama.ffn_norm" + sfx) || !g.has("llama.ffn_out" + sfx)) continue;
            const int type = (int) cut.type(pre + "ffn_gate.weight");
            const float* x = g.at("llama.ffn_norm" + sfx).f.data();
            std::vector<float> down((size_t) T * (size_t) E);
            ffn_share(type, cut.raw(pre + "ffn_gate.weight"), cut.raw(pre + "ffn_up.weight"),
                      cut.raw(pre + "ffn_down.weight"), x, nullptr, down.data(), E, FF, 0, FF, T, 1,
                      nullptr, tier);
            const Diff d = diff(down, g.at("llama.ffn_out" + sfx));
            cw = std::fmax(cw, d.rel());
            CHECK(d.rel() <= 1e-5, "slice ffn_out%s: rel %.3g > 1e-5", sfx.c_str(), d.rel());
        }
        std::printf("glimmer_cpu_slice_test: slice goldens (%lld layers), worst rel %.3g\n",
                    (long long) cnb, cw);
    }
}
#endif

int main() {
    try {
        test_tier_parity();
        test_split();
#ifndef GLIMMER_CPU_SLICE_NO_FIXTURES
        test_golden();
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("glimmer_cpu_slice_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}