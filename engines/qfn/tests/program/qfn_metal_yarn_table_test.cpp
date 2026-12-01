// tests/qfn_metal_yarn_table_test.cpp - the rotation table's VALUES, on any CPU: what rope_table_rows.hpp (the math
// the Metal window fills from, MP5) computes against a float64 transcription of the CUDA side's spec - the same
// discipline rope_parity.cpp holds on CUDA's own table (its check 4), run where no GPU and no Metal-C++ headers
// exist: this file needs nothing but the header and libm, so a Linux box without a Mac and without CUDA checks
// the Mac's angles, mscale and switch point, and a Mac checks them before it ever starts the model.
//
// THE SPEC IS build_rope_table_range (src/kernels/cuda/rope.cu:78-103) - itself ggml's rope_yarn in float64.
// The reference below is written from those lines the way rope_parity 4d writes its fixture from ggml's source:
// the builder under test and the reference meet at the spec, not at each other's shortcuts.  (setup_host.cpp:126-150
// is the same CUDA builder re-stated for the Metal host; it has no float2 output, so the window fills its own
// rows - through the header this test compiles.)
#include "strata/kernels/rope_table_rows.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace strata::kernels;

int g_bad = 0;

void expect(bool ok, const char* what) {
    std::printf("  %-58s %s\n", what, ok ? "OK" : "*** WRONG ***");
    if (!ok) ++g_bad;
}

// rope.cu:78-103, transcribed: positions [0, n) x 32 pairs, the same float64 order, one float32 cast.
void cuda_reference(int n_rot, const RopeScaling& sc, int n, std::vector<float>& cos_t, std::vector<float>& sin_t) {
    const int half = n_rot / 2;
    cos_t.assign((size_t) n * half, 0.0f);
    sin_t.assign((size_t) n * half, 0.0f);
    if (sc.type == RopeScalingType::None) {
        for (int p = 0; p < n; ++p)
            for (int i = 0; i < half; ++i) {
                const double inv = std::pow(sc.freq_base, -2.0 * (double) i / (double) n_rot);
                const double ang = (double) p * inv;
                cos_t[(size_t) p * half + i] = (float) std::cos(ang);
                sin_t[(size_t) p * half + i] = (float) std::sin(ang);
            }
        return;
    }
    const double fs = sc.freq_scale();
    const double ms = sc.mscale();
    double cd[2];
    sc.corr_dims(n_rot, cd);
    const bool correct = sc.ext_factor != 0;
    for (int p = 0; p < n; ++p)
        for (int i = 0; i < half; ++i) {
            const double inv = std::pow(sc.freq_base, -2.0 * (double) i / (double) n_rot);
            const double extrap = (double) p * inv;
            const double interp = fs * extrap;
            double ang = interp;
            if (correct) {
                const double ramp = (double) rope_yarn_ramp((float) cd[0], (float) cd[1], i) * sc.ext_factor;
                ang = interp * (1.0 - ramp) + extrap * ramp;
            }
            cos_t[(size_t) p * half + i] = (float) (std::cos(ang) * ms);
            sin_t[(size_t) p * half + i] = (float) (std::sin(ang) * ms);
        }
}

// the Metal window's store (window.cpp cs_fill): interleaved float2 [pos][32] - the layout qsa.metal reads.
void metal_fill(const RopeTableRows& rows, int64_t n, std::vector<float>& tab) {
    tab.assign((size_t) n * 32 * 2, 0.0f);
    for (int64_t p = 0; p < n; ++p)
        for (int i = 0; i < 32; ++i) rows.pair(p, i, tab[(size_t) (p * 32 + i) * 2], tab[(size_t) (p * 32 + i) * 2 + 1]);
}

long long plane_diff(const std::vector<float>& cos_t, const std::vector<float>& sin_t, const std::vector<float>& tab,
                     int half) {
    long long bad = 0;
    const size_t rows = tab.size() / 2 / (size_t) half;
    for (size_t p = 0; p < rows; ++p)
        for (int i = 0; i < half; ++i) {
            if (std::memcmp(&cos_t[p * half + i], &tab[(p * half + i) * 2], 4) != 0) ++bad;
            if (std::memcmp(&sin_t[p * half + i], &tab[(p * half + i) * 2 + 1], 4) != 0) ++bad;
        }
    return bad;
}

}  // namespace

int main() {
    const int n_rot = 64;                 // the artifact rotates 64 of the 256 head dims
    const double theta = 1.0e7;           // rope.freq_base, the value qsa_freq_base pins
    const int n = 640;                    // rows are cheap here; positions go past the block boundaries below
    std::printf("qfn metal yarn table (the shared row math vs CUDA's spec):\n");

    // 1. none is the plain table, and the plain table is the CUDA side's `rope_rows` - the regression gate
    //    every unscaled Mac config leans on (the writer writes no --rope-scaling at or below 262144).
    {
        RopeScaling none;
        none.freq_base = theta;
        std::vector<float> rc, rs;
        cuda_reference(n_rot, none, n, rc, rs);
        std::vector<float> tab;
        metal_fill(RopeTableRows::resolve(none, n_rot), n, tab);
        expect(plane_diff(rc, rs, tab, n_rot / 2) == 0, "none: interleaved rows == rope_rows (bit for bit)");
    }

    // 2. yarn at the factor the 1M menu writes (1048576 / 262144 = 4), the default correction knobs: the Mac's
    //    table matches CUDA's planes pair for pair, float64 spec against float64 spec, exact after the cast.
    {
        RopeScaling yarn;
        yarn.type = RopeScalingType::YaRN;
        yarn.freq_base = theta;
        yarn.factor = 4.0;
        yarn.ext_factor = 1.0;            // what the engine resolves for --rope-scaling yarn
        std::vector<float> rc, rs, tab;
        cuda_reference(n_rot, yarn, n, rc, rs);
        metal_fill(RopeTableRows::resolve(yarn, n_rot), n, tab);
        expect(plane_diff(rc, rs, tab, n_rot / 2) == 0, "yarn factor 4: rows == build_rope_table_range (bit)");

        // 2b. the resolved constants say what the CUDA engine logs (its rope-scaling line prints the same).
        const RopeTableRows r = RopeTableRows::resolve(yarn, n_rot);
        const double ms = 1.0 + 0.1 * std::log(4.0);
        expect(r.freq_scale == 0.25, "yarn factor 4: freq_scale 1/4");
        expect(std::fabs(r.mscale - ms) < 1e-12 && r.mscale > 1.0, "yarn factor 4: mscale 1 + 0.1*ln(4)");

        // 2c. the structure rope_parity 4e asserts on CUDA: at position 0 every angle is 0, so the mscale
        //     stands naked in cos[0]; far out, pair 0 (the highest trained frequency) extrapolates and the
        //     last pair (the lowest) interpolates - the YaRN design, checked in the Mac's own layout.
        const double fs = 0.25;
        const float msv = (float) ms;
        expect(std::memcmp(&msv, &tab[0], 4) == 0 && tab[1] == 0.0f, "yarn: cos[pos 0][pair 0] == mscale, sin == 0");
        const int far = n - 1;
        const double extrap_f = (double) far, interp_f = fs * extrap_f;
        const float ef = (float) (std::cos(interp_f * 0.0 + extrap_f * 1.0) * ms);
        const float itf = (float) (std::cos(interp_f * 1.0 + extrap_f * 0.0) * ms);
        expect(std::memcmp(&ef, &tab[(far * 32 + 0) * 2], 4) == 0 && ef != itf,
               "yarn far row: pair 0 keeps the trained (extrapolated) angle");
        const double inv_l = std::pow(theta, -2.0 * 31.0 / 64.0);
        const double extrap_l = (double) far * inv_l, interp_l = fs * extrap_l;
        const float sl_i = (float) (std::sin(interp_l) * ms);
        expect(std::memcmp(&sl_i, &tab[(far * 32 + 31) * 2 + 1], 4) == 0, "yarn far row: pair 31 interpolates");

        // 2d. observability: if the builder ignored its config, 2's bit check would be vacuous green.
        expect(std::fabs(tab[(far * 32 + 0) * 2] - (float) std::cos((double) far)) > 1e-3,
               "yarn rows differ from the unscaled row (not vacuous)");
    }

    // 3. the fractional factor the 384K menu writes (1.5) and a past-1M reach (factor 8): the same math is a
    //    function of the config, not of round powers of two.
    for (double factor : {1.5, 8.0}) {
        RopeScaling yarn;
        yarn.type = RopeScalingType::YaRN;
        yarn.freq_base = theta;
        yarn.factor = factor;
        yarn.ext_factor = 1.0;
        std::vector<float> rc, rs, tab;
        cuda_reference(n_rot, yarn, n, rc, rs);
        metal_fill(RopeTableRows::resolve(yarn, n_rot), n, tab);
        char msg[96];
        std::snprintf(msg, sizeof msg, "yarn factor %g: rows == CUDA planes (bit for bit)", factor);
        expect(plane_diff(rc, rs, tab, n_rot / 2) == 0, msg);
    }

    // 4. linear (the other ggml type the CLI offers): no correction, no mscale, angle shrink only.
    {
        RopeScaling lin;
        lin.type = RopeScalingType::Linear;
        lin.freq_base = theta;
        lin.factor = 4.0;
        std::vector<float> rc, rs, tab;
        cuda_reference(n_rot, lin, n, rc, rs);
        metal_fill(RopeTableRows::resolve(lin, n_rot), n, tab);
        expect(plane_diff(rc, rs, tab, n_rot / 2) == 0, "linear factor 4: rows == CUDA planes (bit for bit)");
        RopeScaling none;
        none.freq_base = theta;
        std::vector<float> nc, ns;
        cuda_reference(n_rot, none, n, nc, ns);   // the UNSCALED table (rope_parity 4c's comparison table)
        std::vector<float> wc, ws;
        cuda_reference(n_rot, lin, 4 * n, wc, ws);
        bool equiv = true;
        for (int p = 0; p < 4 * n; p += 4)
            for (int i = 0; i < n_rot / 2; ++i) {
                if (std::memcmp(&wc[p * 32 + i], &nc[(p / 4) * 32 + i], 4) != 0) equiv = false;
                if (std::memcmp(&ws[p * 32 + i], &ns[(p / 4) * 32 + i], 4) != 0) equiv = false;
            }
        expect(equiv, "linear(4) at p == none at p/4 (bit for bit)");
    }

    // 5. the switch point: yarn-orig-ctx 262144 x factor 4 reaches exactly 1048576, the CONTEXT_MAX the menus
    //    offer - and the correction dims land where the trained-context assumption puts them (a pair below
    //    corr_low keeps its trained angle at every position; the CUDA and Mac tables agree because they share
    //    this resolution).
    {
        RopeScaling yarn;
        yarn.type = RopeScalingType::YaRN;
        yarn.freq_base = theta;
        yarn.factor = 4.0;
        yarn.ext_factor = 1.0;
        double cd[2];
        yarn.corr_dims(n_rot, cd);
        expect(yarn.orig_ctx == 262144.0 && yarn.orig_ctx * yarn.factor == 1048576.0,
               "the trained 262144 x factor 4 is the menus' 1M");
        expect(cd[0] >= 0.0 && cd[0] <= cd[1] && cd[1] <= n_rot - 1.0, "corr dims ordered within the pairs");
        const RopeTableRows r = RopeTableRows::resolve(yarn, n_rot);
        const int64_t p = 1000000;
        float c, s;
        r.pair(p, 0, c, s);
        const float ce = (float) (std::cos((double) p) * r.mscale);       // pair 0: inv == 1, extrapolated
        expect(std::memcmp(&c, &ce, 4) == 0, "at 1M a low pair still rotates at the trained angle");
    }

    std::printf("\nqfn metal yarn table: %d failures\n", g_bad);
    if (g_bad == 0) std::printf("qfn_metal_yarn_table_test OK\n");
    return g_bad ? 1 : 0;
}
