// P4 (q36): the per-conversation RoPE level (include/strata/qwen35/rope_level.hpp) on the CPU - the flag resolution
// against QFN's rules, the level decision, the tag every save / copy / reset path carries, and the rotation itself
// against a direct float64 transcription of the YaRN formula (Hugging Face's _compute_yarn_parameters).
#include "strata/qwen35/rope_level.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

using namespace strata::qwen35;
using strata::kernels::RopeScalingType;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
constexpr double kPi = 3.14159265358979323846;

RopeInputs base_in(int64_t ctx) {
    RopeInputs in;
    in.ctx = ctx;
    in.trained = 262144;
    in.gguf_base = 1e7;
    in.n_rot = 64;
    return in;
}

/// Hugging Face's YaRN (transformers modeling_rope_utils._compute_yarn_parameters), float64: cos / sin of pair i.
void yarn_ref(double pos, int i, int dim, double base, double factor, double orig, double beta_fast, double beta_slow,
              double& c, double& s) {
    auto corr_dim = [&](double nrot) { return dim * std::log(orig / (nrot * 2 * kPi)) / (2 * std::log(base)); };
    double low = std::floor(corr_dim(beta_fast)), high = std::ceil(corr_dim(beta_slow));
    low = std::max(low, 0.0);
    high = std::min(high, (double) dim - 1);
    if (low == high) high += 0.001;
    const double ramp = std::min(1.0, std::max(0.0, ((double) i - low) / (high - low)));
    const double extra = 1.0 - ramp;   // inv_freq_extrapolation_factor
    const double pf = std::pow(base, (double) (2 * i) / dim);
    const double inv = (1.0 / (factor * pf)) * (1.0 - extra) + (1.0 / pf) * extra;
    const double att = 0.1 * std::log(factor) + 1.0;
    c = std::cos(pos * inv) * att;
    s = std::sin(pos * inv) * att;
}
}  // namespace

int main() {
    // ---- resolution (QFN's flag names and rules; the auto mode is Ling's: a max past the trained context alone)
    {
        RopeMode m = resolve_rope(base_in(32768));
        check(m.err.empty() && m.cfg.type == RopeScalingType::None && !m.elastic && m.static_level == 0 && m.thr == 262144,
              "32K, nothing said: plain RoPE, no level");
        m = resolve_rope(base_in(1048576));
        check(m.err.empty() && m.cfg.type == RopeScalingType::YaRN && m.auto_yarn && m.elastic && m.static_level == 0,
              "1M, nothing said: elastic YaRN");
        check(m.cfg.factor == 4.0 && m.thr == 262144 && m.cfg.ext_factor == 1.0, "1M: factor 4 over 262144, full YaRN");
        check(std::fabs(m.cfg.mscale() - (1.0 + 0.1 * std::log(4.0))) < 1e-12, "1M: mscale 1 + 0.1 ln 4");
        RopeInputs in = base_in(1048576);
        in.env_elastic = "0";
        m = resolve_rope(in);
        check(!m.elastic && m.static_level == 1, "SAGUARO_YARN_ELASTIC=0: YaRN for every conversation");
        in = base_in(1048576);
        in.cli_type = "yarn";
        in.rope_scale = 4;
        in.yarn_orig_ctx = 262144;
        m = resolve_rope(in);
        check(!m.elastic && m.static_level == 1, "--rope-scaling yarn without the env: static, as QFN");
        in.env_elastic = "1";
        m = resolve_rope(in);
        check(m.elastic && m.thr == 262144 && m.cfg.factor == 4, "--rope-scaling yarn + SAGUARO_YARN_ELASTIC=1: elastic");
        in.env_thr = "1000";
        check(resolve_rope(in).thr == 1000, "SAGUARO_YARN_ELASTIC_THR moves the threshold");
        in = base_in(1048576);
        in.cli_type = "none";
        m = resolve_rope(in);
        check(m.err.empty() && m.cfg.type == RopeScalingType::None && !m.elastic && !m.note.empty(),
              "--rope-scaling none past the trained context: plain, said");
        in.cli_type = "ntk";
        check(!resolve_rope(in).err.empty(), "an unknown type is refused");
        in = base_in(1048576);
        in.rope_scale = std::nan("");
        check(!resolve_rope(in).err.empty(), "a NaN knob is refused");
        in.rope_scale = 0.5;
        check(!resolve_rope(in).err.empty(), "a factor below 1 is refused");
        in = base_in(262144);
        in.trained = 131072;
        m = resolve_rope(in);
        check(m.elastic && m.cfg.factor == 2.0 && m.thr == 131072, "the trained length is the file's");
        in = base_in(1048576);
        in.cli_type = "linear";
        in.env_elastic = "1";
        m = resolve_rope(in);
        check(!m.elastic && m.static_level == 1 && !m.note.empty(), "linear is never elastic: static, said");
        in = base_in(32768);
        in.gguf_type = "yarn";
        in.gguf_factor = 4;
        in.gguf_orig = 262144;
        m = resolve_rope(in);
        check(!m.elastic && m.static_level == 1 && m.cfg.factor == 4, "a file's own yarn keys: static unless the env says");
        in = base_in(393216);
        m = resolve_rope(in);
        check(m.cfg.factor == 1.5, "384K: factor 1.5, never rounded");
    }

    // ---- the level decision
    {
        const RopeMode m = resolve_rope(base_in(1048576));
        const int64_t T = 262144;
        check(level_step(m, 0, 0, 1000).level == 0 && !level_step(m, 0, 0, 1000).move, "a short fresh chat: plain");
        check(level_step(m, 0, 0, T).level == 0, "exactly the trained context: still plain");
        check(level_step(m, 0, 0, T + 1).level == 1 && !level_step(m, 0, 0, T + 1).move,
              "a fresh prompt past it starts at YaRN (nothing to move)");
        check(level_step(m, 0, 200000, T + 1).level == 1 && level_step(m, 0, 200000, T + 1).move,
              "a held plain conversation crossing moves first");
        check(level_step(m, 0, T, T + 1).move, "a reply's window crossing moves first");
        check(level_step(m, 1, 300000, 300001).level == 1 && !level_step(m, 1, 300000, 300001).move,
              "a YaRN conversation stays at YaRN");
        check(level_step(m, 1, 1000, 1200).level == 1, "a short request that goes on with a YaRN conversation: level 1");
        RopeInputs in = base_in(1048576);
        in.env_elastic = "0";
        const RopeMode s = resolve_rope(in);
        check(level_step(s, 0, 0, 10).level == 1 && !level_step(s, 0, 0, 10).move, "static: every write at level 1");
        const RopeMode p = resolve_rope(base_in(32768));
        check(level_step(p, 0, 0, 30000).level == 0, "no scaling: level 0 always");
    }

    // ---- the rotary word the device reads
    for (int32_t d : {-100000, -1, 0, 5, 70000})
        for (int lv : {0, 1}) {
            bool sc = false;
            const int32_t back = rope_word_delta(rope_word(d, lv), sc);
            check(back == d && sc == (lv == 1), "the word round-trips the offset and the level");
        }

    // ---- the rotation: level 0 is the engine's old expression bit for bit, level 1 matches YaRN
    {
        const RopeMode m = resolve_rope(base_in(1048576));
        const float base = 1e7f;
        for (int pos : {0, 1, 17, 4095, 262143, 1048575})
            for (int p = 0; p < 32; ++p) {
                float c = 0, s = 0;
                rope_cs(pos, p, 64, base, false, m.args, c, s);
                const float theta = (float) pos * powf(base, -2.0f * (float) p / (float) 64);
                check(c == std::cos(theta), "level 0: the plain angle exactly");
                check(s == std::sin(theta), "level 0: the plain sine exactly");
            }
        double worst = 0;
        for (int pos : {0, 1, 2, 100, 1000, 4096, 65536, 262144, 1048575})
            for (int p = 0; p < 32; ++p) {
                float c = 0, s = 0;
                rope_cs(pos, p, 64, base, true, m.args, c, s);
                double rc = 0, rs = 0;
                yarn_ref(pos, p, 64, 1e7, 4.0, 262144, 32, 1, rc, rs);
                // float32 angle: an error of about pos * 2^-23 rad is the kernels' own (llama.cpp's too)
                const double tol = 2e-5 + 1.2 * (double) pos * std::ldexp(1.0, -23) * 2.0;
                const double e = std::max(std::fabs(c - rc), std::fabs(s - rs));
                worst = std::max(worst, e / tol);
                check(e <= tol, "level 1: the YaRN rotation matches the direct formula");
            }
        double cd[2];
        m.cfg.corr_dims(64, cd);
        check(cd[0] >= 0 && cd[1] <= 63 && cd[0] < cd[1], "the correction window lies inside the pairs");
        // pairs below the window keep their trained angle (times mscale), above it they turn factor times slower
        const float ms = (float) m.cfg.mscale();
        float c0, s0, c1, s1;
        rope_cs(1000, 0, 64, base, false, m.args, c0, s0);
        rope_cs(1000, 0, 64, base, true, m.args, c1, s1);
        check(std::fabs(c1 - c0 * ms) < 1e-5f && std::fabs(s1 - s0 * ms) < 1e-5f, "a high-frequency pair extrapolates");
        rope_cs(4000, 31, 64, base, false, m.args, c0, s0);
        rope_cs(16000, 31, 64, base, true, m.args, c1, s1);
        check(std::fabs(c1 - c0 * ms) < 1e-4f && std::fabs(s1 - s0 * ms) < 1e-4f, "a low-frequency pair interpolates (x4)");
        std::printf("yarn vs reference: worst error %.2f of the float32 tolerance\n", worst);
    }

    // ---- the move: a key stored at plain, re-rotated, is the key written at YaRN
    {
        const RopeMode m = resolve_rope(base_in(1048576));
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.f, 1.f);
        double worst = 0;
        for (int pos : {3, 999, 200000, 262143, 300000})
            for (int p = 0; p < 32; ++p) {
                const float a0 = nd(rng), b0 = nd(rng);
                float c0, s0, c1, s1;
                rope_cs(pos, p, 64, 1e7f, false, m.args, c0, s0);
                rope_cs(pos, p, 64, 1e7f, true, m.args, c1, s1);
                float a = a0 * c0 - b0 * s0, b = a0 * s0 + b0 * c0;   // k_attn_prep's plain write
                rerotate_pair(a, b, c0, s0, c1, s1);
                const float ya = a0 * c1 - b0 * s1, yb = a0 * s1 + b0 * c1;   // the YaRN write
                const double e = std::max(std::fabs(a - ya), std::fabs(b - yb));
                worst = std::max(worst, e);
                check(e < 2e-5, "a moved key equals the key written at the new level");
            }
        std::printf("re-rotation vs direct YaRN write: worst error %.3g\n", worst);
    }

    // ---- the tag every path carries
    {
        const RopeMode el = resolve_rope(base_in(1048576));
        const uint64_t sig = rope_sig(el, 64);
        check(sig != 0 && rope_sig(resolve_rope(base_in(32768)), 64) == 0, "a plain start has no YaRN identity");
        RopeInputs in = base_in(524288);
        check(rope_sig(resolve_rope(in), 64) != sig, "another factor is another identity");
        check(rope_sig(resolve_rope(base_in(1048576)), 64) == sig, "the same constants, the same identity");

        ConvRope a;
        a.level = 1;
        a.rdelta = -37;
        a.pictures = true;
        a.mrope = {0, 0, 0, 1, 1, 1, 2, 2, 3};
        ConvRope b = a;   // copy_session
        check(b.level == 1 && b.rdelta == -37 && b.pictures && b.mrope == a.mrope && b.word() == a.word(),
              "a session copy carries the level, the offset and the picture positions");
        const RopeTag t = a.tag(sig);   // P2: save / park
        check(t.level == 1 && t.rdelta == -37 && t.sig == sig, "the save tag carries the level and its identity");
        ConvRope r;
        r.restore(t, true, a.mrope);   // P2: restore / unpark
        check(r.level == 1 && r.rdelta == -37 && r.word() == a.word() && r.movable(10), "a restore resumes at level 1");
        check(rope_tag_refusal(t, el, sig) == nullptr, "level 1 restores under the same constants");
        check(rope_tag_refusal(t, el, rope_sig(resolve_rope(in), 64)) != nullptr, "...and is refused under others");
        check(rope_tag_refusal(t, resolve_rope(base_in(32768)), 0) != nullptr, "...and where there is no YaRN");
        const RopeTag t0 = ConvRope{}.tag(sig);
        check(t0.level == 0 && t0.sig == 0, "a plain conversation's tag has no identity");
        check(rope_tag_refusal(t0, el, sig) == nullptr, "a plain save resumes on an elastic start");
        RopeInputs st = base_in(1048576);
        st.env_elastic = "0";
        const RopeMode stat = resolve_rope(st);
        check(rope_tag_refusal(t0, stat, rope_sig(stat, 64)) != nullptr, "...but not on one that scales every conversation");
        b.reset();   // a replaced conversation
        check(b.level == 0 && b.rdelta == 0 && !b.pictures && b.mrope.empty() && b.word() == 0, "a reset starts plain");
        check(a.pos(1, 0) == 1 && a.pos(2, 2) == 3 && a.pos(5, 1) == 5 - 37, "picture cells at their table, text at c + delta");
        ConvRope lost;
        lost.restore(t, true, {});
        check(!lost.movable(10), "a restored picture conversation without its positions cannot move");
    }
    std::printf("q36 rope level: %d checks passed\n", checks);
    return 0;
}
