// include/strata/qwen35/rope_level.hpp - P4: the q36 engine's RoPE past the trained context, per conversation.
//
// The resolution of the --rope-scaling / --rope-scale / --yarn-* flags (QFN's names and rules, generate.cpp) against
// the model file, SAGUARO_YARN_ELASTIC's per-conversation level (QFN's design: a conversation reads plain RoPE until a
// write of it would pass the trained context, then its stored keys - the MTP block's too - move to the scaled level
// and it stays there), the rotation the kernels compute, and the tag a saved conversation must carry (P2).
// Header-only and host-compilable: q36_rope_level_test pins it on the CPU.
#pragma once

#include "strata/kernels/rope_scaling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::qwen35 {

/// A row's rotary word on the device: its conversation's picture offset plus kYarnWord when that conversation's K/V is
/// at level 1.  The decode graphs read the word from device memory, so a level step never re-captures a graph.
constexpr int32_t kYarnWord = 1 << 30;
STRATA_ROPE_SCALING_HD inline int32_t rope_word(int32_t rdelta, int level) { return rdelta + (level ? kYarnWord : 0); }
STRATA_ROPE_SCALING_HD inline int32_t rope_word_delta(int32_t w, bool& scaled) {
    scaled = w >= kYarnWord / 2;   // (a picture offset is far below 2^29 either way)
    return scaled ? w - kYarnWord : w;
}

/// cos / sin of pair `pair` at rotary position `rp`.  Level 0 is the engine's plain angle exactly (the same float
/// expression k_attn_prep always had); level 1 is ggml's rope_yarn on that angle (rope_scaled_angle).
STRATA_ROPE_SCALING_HD inline void rope_cs(int rp, int pair, int n_rot, float base, bool scaled,
                                           const kernels::RopeKernelArgs& a, float& cs, float& sn) {
    const float theta = (float) rp * powf(base, -2.0f * (float) pair / (float) n_rot);
    if (!scaled) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        sincosf(theta, &sn, &cs);
#else
        sn = std::sin(theta);
        cs = std::cos(theta);
#endif
        return;
    }
    kernels::rope_scaled_angle(theta, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.attn_factor, pair, cs, sn);
}

/// A stored key pair (dims p and p + n_rot/2, rotated by (c0, s0)) moved to the rotation (c1, s1) of the same position:
/// un-rotate, rotate.  The same arithmetic on the host (tests) and in the engine's re-rotation kernel.
STRATA_ROPE_SCALING_HD inline void rerotate_pair(float& a, float& b, float c0, float s0, float c1, float s1) {
    const float x = a * c0 + b * s0, y = b * c0 - a * s0;
    a = x * c1 - y * s1;
    b = x * s1 + y * c1;
}

/// The flags and the model file's keys the resolution reads (QFN's defaults: 0 / -1 = absent).
struct RopeInputs {
    std::string cli_type;            // --rope-scaling: "", none, linear, yarn
    double rope_scale = 0;           // --rope-scale (0: absent)
    double freq_base = 0;            // --rope-freq-base (0: the file's)
    double freq_scale = 0;           // --rope-freq-scale (0: 1 / factor)
    double yarn_orig_ctx = 0;        // --yarn-orig-ctx (0: the file's)
    double yarn_ext_factor = -1;     // --yarn-ext-factor (< 0: 1 for yarn)
    double yarn_attn_factor = 1;
    double yarn_beta_fast = 32;
    double yarn_beta_slow = 1;
    const char* env_elastic = nullptr;   // SAGUARO_YARN_ELASTIC
    const char* env_thr = nullptr;       // SAGUARO_YARN_ELASTIC_THR (tests: the move on a short conversation)
    int64_t ctx = 0;                     // --max-context
    int64_t trained = 0;                 // the file's <arch>.context_length (0: unknown, 262144 assumed)
    double gguf_base = 0;                // rope.freq_base
    std::string gguf_type;               // rope.scaling.type
    double gguf_factor = 0, gguf_orig = 0;
    int n_rot = 64;
};

/// The resolved configuration.  `cfg` none: plain everywhere.  `elastic`: per conversation, level 0 until a write
/// passes `thr`.  Otherwise every conversation runs at `static_level` (1 when a scaling is configured).
struct RopeMode {
    kernels::RopeScaling cfg;
    kernels::RopeKernelArgs args;   // level 1's constants
    bool elastic = false;
    bool auto_yarn = false;         // chosen because --max-context passes the trained context and nothing else said
    int64_t thr = 0;
    int static_level = 0;
    std::string err, note;
};

inline RopeMode resolve_rope(const RopeInputs& in) {
    using RST = kernels::RopeScalingType;
    RopeMode m;
    for (const double v : {in.rope_scale, in.freq_base, in.freq_scale, in.yarn_orig_ctx, in.yarn_ext_factor,
                           in.yarn_attn_factor, in.yarn_beta_fast, in.yarn_beta_slow})
        if (!std::isfinite(v)) { m.err = "a rope scaling knob is not a finite number"; return m; }
    if ((in.rope_scale != 0 && in.rope_scale < 1.0) || in.freq_scale < 0 || in.yarn_orig_ctx < 0 ||
        in.yarn_ext_factor < -1.0 || in.yarn_attn_factor <= 0 || in.yarn_beta_fast <= 0 || in.yarn_beta_slow <= 0) {
        m.err = "a rope scaling knob is out of range (--rope-scale >= 1, the others positive)";
        return m;
    }
    const int64_t trained = in.trained > 0 ? in.trained : 262144;
    auto parse = [&](const std::string& s, RST& t) {
        if (s == "none") t = RST::None;
        else if (s == "linear") t = RST::Linear;
        else if (s == "yarn") t = RST::YaRN;
        else return false;
        return true;
    };
    RST type = RST::None;
    if (!in.cli_type.empty()) {
        if (!parse(in.cli_type, type)) { m.err = "--rope-scaling must be none, linear or yarn (got '" + in.cli_type + "')"; return m; }
    } else if (!in.gguf_type.empty()) {
        if (!parse(in.gguf_type, type)) { m.err = "the model file's rope.scaling.type '" + in.gguf_type + "' is not none, linear or yarn"; return m; }
    } else if (in.ctx > trained) {
        type = RST::YaRN;   // --max-context past the trained context and nothing said: YaRN to reach it (as Ling does)
        m.auto_yarn = true;
    }
    kernels::RopeScaling& c = m.cfg;
    c.type = type;
    c.freq_base = in.freq_base > 0 ? in.freq_base : in.gguf_base > 1.0 ? in.gguf_base : 1e7;
    c.orig_ctx = in.yarn_orig_ctx > 0 ? in.yarn_orig_ctx : in.gguf_orig >= 1 ? in.gguf_orig : (double) trained;
    if (in.rope_scale > 0) c.factor = in.rope_scale;
    else if (in.gguf_factor > 1.0) c.factor = in.gguf_factor;
    else c.factor = std::max(1.0, (double) in.ctx / c.orig_ctx);   // the factor follows the max (1M over 262144: 4)
    c.freq_scale_in = in.freq_scale;
    c.ext_factor = in.yarn_ext_factor >= 0 ? in.yarn_ext_factor : (type == RST::YaRN ? 1.0 : 0.0);
    c.attn_factor = in.yarn_attn_factor;
    c.beta_fast = in.yarn_beta_fast;
    c.beta_slow = in.yarn_beta_slow;
    if (type == RST::None) {   // the trained rotation exactly: only the base survives (QFN's rule)
        const double base = c.freq_base;
        c = kernels::RopeScaling{};
        c.freq_base = base;
        if (in.ctx > trained)
            m.note = "--rope-scaling none past the trained context: positions past it extrapolate the plain RoPE";
    }
    if (const char* why = kernels::rope_scaling_invalid(c)) { m.err = why; return m; }
    m.args = c.kernel_args(in.n_rot);
    const bool env_on = in.env_elastic != nullptr && in.env_elastic[0] == '1';
    const bool env_off = in.env_elastic != nullptr && in.env_elastic[0] == '0';
    m.elastic = type == RST::YaRN && !env_off && (env_on || m.auto_yarn);
    if (env_on && type != RST::YaRN && type != RST::None)
        m.note = "SAGUARO_YARN_ELASTIC needs --rope-scaling yarn: the configured scaling stays in force for every conversation";
    m.thr = (int64_t) c.orig_ctx;
    if (in.env_thr != nullptr && std::atoll(in.env_thr) > 0) m.thr = std::atoll(in.env_thr);
    m.static_level = !m.elastic && type != RST::None ? 1 : 0;
    return m;
}

/// A conversation about to write cells up to `need` (exclusive), holding `held` cells at level `cur`: the level the
/// write runs at, and whether the held cells move to level 1 first.  A fresh conversation starts at the level its
/// prompt needs; one at plain moves once and stays (a later short request that goes on with it runs at level 1).
struct LevelStep {
    int level = 0;
    bool move = false;
};
inline LevelStep level_step(const RopeMode& m, int cur, int64_t held, int64_t need) {
    if (!m.elastic) return {m.static_level, false};
    if (held <= 0) return {need > m.thr ? 1 : 0, false};
    if (cur != 0) return {1, false};
    if (need > m.thr) return {1, true};
    return {0, false};
}

/// The identity of level 1's rotation (0: this start has none).  A conversation saved at level 1 restores only under the
/// same constants: its keys are stored rotated by them.
inline uint64_t rope_sig(const RopeMode& m, int n_rot) {
    if (m.cfg.type == kernels::RopeScalingType::None) return 0;
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) {
        for (size_t i = 0; i < n; ++i) { h ^= ((const unsigned char*) p)[i]; h *= 1099511628211ull; }
    };
    const int t = (int) m.cfg.type;
    const double f[8] = {m.cfg.freq_scale(), m.cfg.freq_base, m.cfg.orig_ctx, m.cfg.ext_factor, m.cfg.attn_factor,
                         m.cfg.beta_fast, m.cfg.beta_slow, (double) n_rot};
    mix(&t, sizeof t);
    mix(f, sizeof f);
    return h == 0 ? 1 : h;
}

/// What a saved, parked or copied conversation carries so that it resumes at its own level (P2's save format holds
/// these three fields next to the cells; a copy between sessions takes them along).
struct RopeTag {
    int32_t level = 0;
    int32_t rdelta = 0;   // the picture offset of the text after the conversation's last picture
    uint64_t sig = 0;     // rope_sig of the start that wrote it (0 at level 0 is fine)
};

/// nullptr when a conversation with tag `t` may resume under mode `m` (identity `sig`), else why not.  Level 0 resumes
/// anywhere a plain conversation runs: an elastic start, or one without scaling.
inline const char* rope_tag_refusal(const RopeTag& t, const RopeMode& m, uint64_t sig) {
    if (t.level == 0)
        return m.elastic || m.static_level == 0 ? nullptr
                                                : "it was saved at plain RoPE and this start scales every conversation";
    if (t.level != 1) return "its RoPE level is not 0 or 1";
    if (sig == 0) return "it was saved at the YaRN level and this start has no YaRN";
    if (t.sig != sig) return "it was saved under other YaRN constants (--rope-scale / --yarn-*)";
    return nullptr;
}

/// A conversation's rotary state, carried by every path that moves a conversation (a session copy, a reset, P2's save /
/// restore / park): its level, its picture offset, and for a conversation with pictures the (t, h, w) positions of its
/// last request's prompt cells - a move re-rotates those cells at the positions they were written at, not at their index.
struct ConvRope {
    int level = 0;
    int32_t rdelta = 0;
    bool pictures = false;        // its cells hold pictures (their positions come from `mrope`)
    std::vector<int32_t> mrope;   // [cell][3] for the cells below mrope.size() / 3

    void reset() {
        level = 0;
        rdelta = 0;
        pictures = false;
        mrope.clear();
    }
    int32_t word() const { return rope_word(rdelta, level); }
    RopeTag tag(uint64_t sig) const { return {level, rdelta, level ? sig : 0}; }
    /// A restored conversation (P2): its level and offset from the tag; its picture positions when the save kept them.
    void restore(const RopeTag& t, bool with_pictures, const std::vector<int32_t>& positions) {
        level = t.level;
        rdelta = t.rdelta;
        pictures = with_pictures;
        mrope = positions;
    }
    /// The rotary position of pair `pair` of cell `c` (what the kernels rotated it at).
    int32_t pos(int64_t c, int pair) const {
        const size_t i = (size_t) c * 3;
        return i + 2 < mrope.size() ? mrope[i + (size_t) (pair % 3)] : (int32_t) (c + rdelta);
    }
    /// Whether `cells` of it can move to level 1: a picture conversation needs every picture cell's positions.
    bool movable(int64_t cells) const {
        (void) cells;
        return !pictures || !mrope.empty();
    }
};

}  // namespace strata::qwen35
