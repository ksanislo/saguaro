// include/strata/kernels/rope_table_rows.hpp - one row of a cos/sin rotation table: the arithmetic every table
// builder on every backend fills from.
//
// WHY A HEADER.  Three builders write the same table: CUDA/HIP's `build_rope_table_range`
// (src/kernels/cuda/rope.cu:78-103) fills its separate cos/sin planes, the Metal window
// (metal/src/engine/window.cpp) fills its own interleaved float2 rows ([pos][32]{cos,sin}, the layout qsa.metal
// reads), and tests/qfn_metal_yarn_table_test.cpp computes the reference this must match.  The same discipline as
// `rope_neox_pair` (rope.hpp): the expression lives ONCE - a second transcription is how the ramp, the mix or the
// mscale gets written down wrong on the backend whose compiler nobody here can run.
//
// THE ARITHMETIC IS build_rope_table_range's, line for line - itself ggml's `rope_yarn` in float64
// (rope_scaling.hpp's header says what comes from where): `inv = base^(-2i/n)`, `extrap = p * inv`,
// `interp = freq_scale * extrap`, the extrapolation/interpolation mix over the ramp when the correction is on,
// and the mscale folded into the one float32 cast (rope.hpp: the scaling IS the table contents).  Unscaled this
// is `rope_rows` (rope.cu:56-67) bit for bit: `freq_scale` and `mscale` are 1 there, and a float64 `1.0 *` is
// exact, so an unscaled table is exactly the table every engine built before scaling existed.
#pragma once

#include "strata/kernels/rope_scaling.hpp"

#include <cmath>
#include <cstdint>

namespace strata::kernels {

/// The resolved constants of one table, in the float64 the builders compute in; the cast to float32 happens once,
/// in `pair` (a twice-rounded table would not match the CUDA side bit for bit).
struct RopeTableRows {
    int n_rot = 64;             // the artifact rotates 64 of the 256 head dims
    double freq_base = 1e7;
    double freq_scale = 1.0;
    double mscale = 1.0;
    double corr_low = 0.0;      // the correction window in pair indices; unused when !correct
    double corr_high = 0.0;
    double ext_factor = 0.0;
    bool correct = false;       // ggml's rule: the correction rides on ext_factor != 0, not on the type

    /// The table constants a resolved `RopeScaling` builds under.  `None` is the identity without reading the
    /// knobs (rope_scaling.hpp's rule: they are inert there).  `freq_base` comes from the scaling; a caller that
    /// keeps its own base for the unscaled case (the Metal window reads the model file's `rope.freq_base`)
    /// overrides the field after the call, so an unscaled table keeps the bit pattern it has today.
    static RopeTableRows resolve(const RopeScaling& sc, int n_rot = 64) {
        RopeTableRows r;
        r.n_rot = n_rot;
        r.freq_base = sc.freq_base;
        if (sc.type == RopeScalingType::None) return r;
        r.freq_scale = sc.freq_scale();
        r.mscale = sc.mscale();
        r.ext_factor = sc.ext_factor;
        if (sc.ext_factor != 0.0) {
            double cd[2];
            sc.corr_dims(n_rot, cd);
            r.corr_low = cd[0];
            r.corr_high = cd[1];
            r.correct = true;
        }
        return r;
    }

    /// Pair `i` of absolute position `p`: the cos/sin one table row holds, the values rope.cu's builder writes
    /// into its separate planes (rope.cu:91-100) - same expressions, same order, one cast at the end.
    void pair(int64_t p, int i, float& c, float& s) const {
        const double inv = std::pow(freq_base, -2.0 * (double) i / (double) n_rot);
        const double extrap = (double) p * inv;      // ggml's theta_extrap: the trained angle
        double ang = freq_scale * extrap;            // ggml's theta_interp; exact for the unscaled 1.0
        if (correct) {
            const double ramp = (double) rope_yarn_ramp((float) corr_low, (float) corr_high, i) * ext_factor;
            ang = (freq_scale * extrap) * (1.0 - ramp) + extrap * ramp;
        }
        c = (float) (std::cos(ang) * mscale);
        s = (float) (std::sin(ang) * mscale);
    }
};

}  // namespace strata::kernels
