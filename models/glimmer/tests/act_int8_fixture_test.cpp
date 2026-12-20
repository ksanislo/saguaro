// The per-token INT8 activation path against the committed goldens (GL0.10): the GEMV / MMQ variants on the
// tiny model and the 2-block slice, each projection held two ways - against the golden at the FORMAT's own
// error bar (the per-token path quantises the activation, so like gl0-4's q8_1 pass this sits above 1e-5 and
// proves only that the quantised path lands near the golden at all), and against an independent float model of
// the per-token quantise at a tight bar (the library's quantize_act_i8 re-derived here, so the comparison is a
// check of the library's quantise on the real post-norm activations, not a tautology).  mmq_i8 is held to
// gemv_q_i8 bit for bit on every projection.
//
// The tiny GGUFs are F32, so this runs the per-token path's DEQUANT half (weights F32, activations per-token
// INT8) - the integer weight walk (Q4_K / Q5_K / Q6_K / Q8_0) is tests/act_int8_test.cpp's on synthetic blocks,
// and the real Q4_K slice is the manager's (GL0.1's REPORT).  The attention core between attn_norm and
// attn_o_proj is GL0.3a's, so attn_o_proj is fed the golden's own attn_gated, exactly as linear_fixture_test
// is.  The fused entries' quantise halves (sandwich_i8's preq, swiglu_i8's actq, qkv_gate_i8's one quantise)
// are tests/act_int8_test.cpp's composition checks; this file runs them for their norms and residual.  The KL
// against the q8_1 path is tools/glimmer/act_int8.py's (the full forward incl. the output head, which this
// file does not run).
//
// Usage: act_int8_fixture_test [model.gguf] [golden.gld]  - the defaults are the committed tiny fixtures.
#include "glimmer/ref/fixture.hpp"

#include "glimmer/kernels/linear.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace glimmer::ref;
using namespace glimmer::kernels;

static int g_fail = 0, g_checks = 0;
static double g_worst_golden = 0.0, g_worst_model = 0.0;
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

// A weight tensor as the library takes it: the raw GGUF bytes and the type id, no decode here.
struct W {
    const uint8_t* p;
    int type;
    int64_t n_in, n_out;
};

static W tw(const Model& m, const std::string& name) {
    const auto s = m.shape(name);
    return {m.raw(name), (int) m.type(name), (int64_t) s[0], (int64_t) s[1]};
}

static void seam(const Golden& g, const std::vector<float>& got, const std::string& name, double bar,
                 double& worst) {
    if (!g.has("llama." + name)) {
        CHECK(false, "%s: no golden record", name.c_str());
        return;
    }
    const Array& a = g.at("llama." + name);
    if (got.size() != a.size()) {
        CHECK(false, "%s: %zu values vs the golden's %zu", name.c_str(), got.size(), a.size());
        return;
    }
    const Diff d = diff(got, a);
    worst = std::fmax(worst, d.rel());
    CHECK(d.rel() <= bar, "%s: rel %.3g > %.3g", name.c_str(), d.rel(), bar);
}

// The per-token quantise re-derived independently of the library (the float model's half): the row's amax in
// index order, the f32 scale amax / 127, the codes dividing it IN DOUBLE rounded half to even and clamped, the
// all-zero row's codes zero - linear_body.inc's rule written out again here, so comparing it to the library's
// quantize_act_i8 on the real activations is a check, not a tautology.
static void ref_quantize(const float* x, std::vector<int8_t>& codes, float& scale, int64_t n) {
    float amax = 0.0f;
    for (int64_t i = 0; i < n; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    scale = amax / 127.0f;
    codes.assign((size_t) n, 0);
    if (scale == 0.0f) return;
    for (int64_t i = 0; i < n; ++i) {
        int q = (int) std::nearbyint((double) x[i] / (double) scale);
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        codes[(size_t) i] = (int8_t) q;
    }
}

// The float model of one projection on the per-token path: the activation quantised per token, the F32 weight
// row exact, the activation expanded code * scale, the products accumulated in double ascending k.  On the F32
// tiny fixtures this is gemv_q_i8's dequant half's exact reference (the two land on it bit for bit).
static std::vector<float> ref_proj_i8(const W& w, const float* x, int64_t rows) {
    CHECK(w.type == 0, "the float model reads F32 weights, got type %d", w.type);
    std::vector<float> y((size_t) rows * (size_t) w.n_out), xa((size_t) w.n_in);
    for (int64_t r = 0; r < rows; ++r) {
        std::vector<int8_t> codes;
        float scale = 0.0f;
        ref_quantize(x + (size_t) r * (size_t) w.n_in, codes, scale, w.n_in);
        for (int64_t j = 0; j < w.n_in; ++j) xa[(size_t) j] = (float) codes[(size_t) j] * scale;
        for (int64_t o = 0; o < w.n_out; ++o) {
            const float* wrow = (const float*) (w.p + (std::size_t) o * (std::size_t) w.n_in * 4);
            double s = 0.0;
            for (int64_t k = 0; k < w.n_in; ++k) s += (double) wrow[k] * (double) xa[(std::size_t) k];
            y[(size_t) r * (size_t) w.n_out + (std::size_t) o] = (float) s;
        }
    }
    return y;
}

// One projection through the library's per-token path: the activation quantised per token once, gemv_q_i8's
// result, and mmq_i8 held to it bit for bit (the CPU's mmq_i8 is gemv_q_i8's too).
static std::vector<float> proj_i8(const W& w, const float* x, int64_t rows) {
    std::vector<uint8_t> xq(act_i8_bytes(w.n_in, rows));
    quantize_act_i8(x, xq.data(), w.n_in, rows, nullptr);
    std::vector<float> y((size_t) rows * (size_t) w.n_out), ym(y.size());
    gemv_q_i8(w.type, w.p, xq.data(), y.data(), w.n_in, w.n_out, rows, nullptr);
    mmq_i8(w.type, w.p, xq.data(), ym.data(), w.n_in, w.n_out, rows, nullptr);
    CHECK(std::memcmp(y.data(), ym.data(), y.size() * 4) == 0, "mmq_i8 != gemv_q_i8 (n_out %lld)",
          (long long) w.n_out);
    return y;
}

// Hold one projection two ways: the library's per-token output against the golden (when the seam exists) at the
// format bar, and against the independent float model at the tight bar.
static void hold_proj(const Golden& g, const W& w, const float* x, int64_t rows,
                      const std::vector<float>& got, const std::string& golden_seam, double bar_golden,
                      double bar_model) {
    if (!golden_seam.empty()) seam(g, got, golden_seam, bar_golden, g_worst_golden);
    const std::vector<float> ref = ref_proj_i8(w, x, rows);
    const Diff d = diff(got.data(), ref.data(), got.size());
    g_worst_model = std::fmax(g_worst_model, d.rel());
    CHECK(d.rel() <= bar_model, "%s vs the float model: rel %.3g > %.3g",
          golden_seam.empty() ? "proj" : golden_seam.c_str(), d.rel(), bar_model);
}

// The library's run of one layer's linear path on the per-token activation path, every seam it owns held
// against the golden (format bar); the projections also held against the float model (tight bar).
static void run(const Model& m, const Golden& g, const std::vector<int32_t>& toks, int64_t layers,
                double bar_golden, double bar_model) {
    const int64_t T = (int64_t) toks.size();
    const int64_t E = (int64_t) m.u("muse-glimmer.embedding_length");
    const int64_t FF = (int64_t) m.u("muse-glimmer.feed_forward_length");
    const float eps = (float) m.f("muse-glimmer.attention.layer_norm_rms_epsilon");
    const float post_eps = 1e-8f;  // muse-glimmer.cpp's fixed post_norm_eps

    std::vector<float> x((size_t) T * (size_t) E);
    embd_norm((int) m.type("token_embd.weight"), m.raw("token_embd.weight"), toks.data(), eps, E, T,
              x.data(), nullptr);
    seam(g, x, "embd_norm", bar_golden, g_worst_golden);

    for (int64_t il = 0; il < layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const std::string sfx = "-" + std::to_string(il);
        const std::vector<float> xin = x;

        std::vector<float> cur((size_t) T * (size_t) E);
        const std::vector<float> attn_norm_w = m.f32(p + "attn_norm.weight");
        rms_norm(x.data(), attn_norm_w.data(), eps, E, T, cur.data(), nullptr);
        seam(g, cur, "attn_norm" + sfx, bar_golden, g_worst_golden);

        const W wg = tw(m, p + "attn_gate.weight");
        hold_proj(g, wg, cur.data(), T, proj_i8(wg, cur.data(), T), "attn_gate_proj" + sfx, bar_golden,
                  bar_model);

        // the attention core is GL0.3a's: feed the golden's own gated output and continue from there
        const std::vector<float> gated = g.at("llama.attn_gated" + sfx).f;
        const W wo = tw(m, p + "attn_output.weight");
        const std::vector<float> y = proj_i8(wo, gated.data(), T);
        hold_proj(g, wo, gated.data(), T, y, "attn_o_proj" + sfx, bar_golden, bar_model);

        std::vector<float> pa((size_t) T * (size_t) E);
        const std::vector<float> post_attn_w = m.f32(p + "post_attention_norm.weight");
        rms_norm(y.data(), post_attn_w.data(), post_eps, E, T, pa.data(), nullptr);
        seam(g, pa, "attn_post_norm" + sfx, bar_golden, g_worst_golden);

        std::vector<float> res((size_t) T * (size_t) E), pn((size_t) T * (size_t) E);
        const std::vector<float> ffn_norm_w = m.f32(p + "ffn_norm.weight");
        sandwich_i8(y.data(), xin.data(), post_attn_w.data(), ffn_norm_w.data(), post_eps, eps, res.data(),
                    pn.data(), nullptr, E, T, nullptr);
        seam(g, res, "ffn_inp" + sfx, bar_golden, g_worst_golden);
        seam(g, pn, "ffn_norm" + sfx, bar_golden, g_worst_golden);

        const W wu = tw(m, p + "ffn_up.weight"), wgt = tw(m, p + "ffn_gate.weight");
        const std::vector<float> up = proj_i8(wu, pn.data(), T);
        const std::vector<float> gt = proj_i8(wgt, pn.data(), T);
        hold_proj(g, wu, pn.data(), T, up, "", bar_golden, bar_model);
        hold_proj(g, wgt, pn.data(), T, gt, "", bar_golden, bar_model);
        std::vector<float> act((size_t) T * (size_t) FF);
        swiglu_i8(gt.data(), up.data(), act.data(), nullptr, FF, T, nullptr);
        const W wd = tw(m, p + "ffn_down.weight");
        const std::vector<float> down = proj_i8(wd, act.data(), T);
        hold_proj(g, wd, act.data(), T, down, "ffn_out" + sfx, bar_golden, bar_model);

        std::vector<float> pf((size_t) T * (size_t) E);
        const std::vector<float> post_ffw_w = m.f32(p + "post_ffw_norm.weight");
        rms_norm(down.data(), post_ffw_w.data(), post_eps, E, T, pf.data(), nullptr);
        seam(g, pf, "ffn_post_norm" + sfx, bar_golden, g_worst_golden);

        std::vector<float> lout((size_t) T * (size_t) E), discard((size_t) T * (size_t) E);
        sandwich_i8(down.data(), res.data(), post_ffw_w.data(), nullptr, post_eps, eps, lout.data(),
                    discard.data(), nullptr, E, T, nullptr);
        seam(g, lout, "l_out" + sfx, bar_golden, g_worst_golden);
        x = lout;
    }
}

int main(int argc, char** argv) {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without GLIMMER_FIXTURE_DIR (link glimmer_ref)\n");
        return 1;
    }
    std::string model_path = fixture("tiny-glimmer.gguf");
    std::string gold_path = fixture("tiny-glimmer.full.gld");
    if (argc >= 2) model_path = argv[1];
    if (argc >= 3) gold_path = argv[2];
    try {
        const Golden g(gold_path);
        const Model m(model_path);
        const auto toks = g.tokens();
        const int64_t nb = (int64_t) m.u("muse-glimmer.block_count");

        run(m, g, toks, nb, 0.1, 1e-6);
        std::printf("glimmer_act_int8_fixture_test: %s, %lld layers, golden worst rel %.3g (bar 0.1), "
                    "float-model worst rel %.3g (bar 1e-6)\n",
                    model_path.c_str(), (long long) nb, g_worst_golden, g_worst_model);

        if (argc < 2) {
            g_worst_golden = 0.0;
            g_worst_model = 0.0;
            const Model cut(fixture("tiny-glimmer.slice.gguf"));
            const int64_t cnb = (int64_t) cut.u("muse-glimmer.block_count");
            CHECK(cnb == 2, "slice block_count %lld", (long long) cnb);
            run(cut, g, toks, cnb, 0.1, 1e-6);
            std::printf("glimmer_act_int8_fixture_test: %s, %lld layers, golden worst rel %.3g (bar 0.1), "
                        "float-model worst rel %.3g (bar 1e-6)\n",
                        "tiny-glimmer.slice.gguf", (long long) cnb, g_worst_golden, g_worst_model);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("glimmer_act_int8_fixture_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}