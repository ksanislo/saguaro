// The N0.7 MoE library against the tiny goldens (ctest `nemochonk_moe_parity`): every MoE seam of trunk blocks
// 2/3/5 and of the MTP block 7 - router (probs, scores, picks, weights, margin), the latent path, the experts,
// the shared expert and the block's ffn_out - in both layouts, plus the encodings' cross-checks against
// nemochonk/ref and the router's tie / bias-space / clamp rules and the wiring on a synthetic F32 layer.
// No GPU.
#include "nemochonk/moe/moe.hpp"
#include "nemochonk/ref/fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace nemochonk::moe;
using namespace nemochonk::ref;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                  \
    do {                                                               \
        ++g_checks;                                                    \
        if (!(c)) {                                                    \
            ++g_fail;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);  \
            std::fprintf(stderr, __VA_ARGS__);                         \
            std::fprintf(stderr, "\n");                                \
        }                                                              \
    } while (0)

static void seam(const std::vector<float>& got, const Array& want, double bar, const char* what) {
    CHECK(got.size() == want.size(), "%s: %zu vs %zu elements", what, got.size(), want.size());
    if (got.size() != want.size()) return;
    const Diff d = diff(got, want);
    CHECK(d.rel() <= bar, "%s: rel %.3g > %.3g", what, d.rel(), bar);
}
static void ids_seam(const std::vector<int32_t>& got, const Array& want, const char* what) {
    CHECK(got.size() == want.size(), "%s: %zu vs %zu elements", what, got.size(), want.size());
    if (got.size() != want.size()) return;
    for (size_t i = 0; i < got.size(); ++i)
        CHECK(got[i] == want.i[i], "%s: element %zu %d != %d", what, i, got[i], want.i[i]);
}

static LayerParams tiny_params(const Model& m) {
    LayerParams p;
    p.dim = (uint32_t)m.u("nemochonk.embedding_length");
    p.experts = (uint32_t)m.u("nemochonk.expert_count");
    p.top_k = (uint32_t)m.u("nemochonk.expert_used_count");
    p.latent = (uint32_t)m.u("nemochonk.moe_latent_size");
    p.routed_scale = (float)m.f("nemochonk.expert_weights_scale");
    p.renorm = m.u("nemochonk.expert_weights_norm") != 0;
    p.eps = (float)m.f("nemochonk.attention.layer_norm_rms_epsilon");
    p.clamp = 16.0f;   // params.json's squared_relu_tanh_clamp_scale: not a GGUF key (the loader sources it)
    const auto& md = m.gguf().metadata();
    const auto it = md.find("nemochonk.router_bias_space");
    CHECK(it != md.end() && it->second.s == "score", "router_bias_space is not \"score\"");
    p.bias_in_score_space = it != md.end() && it->second.s == "score";
    return p;
}
static uint32_t block_ffn(const Model& m, int il) {
    maya::MetaValue v;
    if (!m.gguf().get_full("nemochonk.expert_feed_forward_length", v)) return 0;
    return il < (int)v.items.size() ? (uint32_t)v.items[il].u : 0;
}

struct Weights {
    Layer L;
    std::vector<float> bias, norm;   // L.bias / L.routed_norm point into these
};
static Weights bundle(const Model& m, int il, const LayerParams& p) {
    Weights w;
    w.L.p = p;
    const std::string pre = "blk." + std::to_string(il) + ".";
    auto set = [&](const char* n) {
        const std::string full = pre + n;
        const uint32_t t = m.type(full);
        CHECK(type_supported(t), "%s: unsupported ggml type %u", full.c_str(), t);
        return std::make_pair(t, m.raw(full));
    };
    std::tie(w.L.t_gate, w.L.gate) = set("ffn_gate_inp.weight");
    std::tie(w.L.t_lat_down, w.L.lat_down) = set("ffn_latent_down.weight");
    std::tie(w.L.t_lat_up, w.L.lat_up) = set("ffn_latent_up.weight");
    std::tie(w.L.t_sh_up, w.L.sh_up) = set("ffn_up_shexp.weight");
    std::tie(w.L.t_sh_down, w.L.sh_down) = set("ffn_down_shexp.weight");
    std::tie(w.L.t_up, w.L.up) = set("ffn_up_exps.weight");
    std::tie(w.L.t_down, w.L.down) = set("ffn_down_exps.weight");
    w.bias = m.f32(pre + "exp_probs_b.bias");
    w.norm = m.f32(pre + "ffn_routed_norm.weight");
    w.L.bias = w.bias.data();
    w.L.routed_norm = w.norm.data();
    return w;
}

static void layout_moe(const std::string& lay, double bar) {
    const Golden g(fixture("tiny-" + lay + ".ncg"));
    const Model m(fixture("tiny-" + lay + ".blk.gguf"));
    const auto toks = g.tokens();
    const size_t T = toks.size();
    LayerParams p = tiny_params(m);
    CHECK(T == 40 && p.dim == 128 && p.experts == 16 && p.top_k == 4 && p.latent == 64,
          "%s: geometry T=%zu dim=%zu experts=%zu top_k=%zu latent=%zu", lay.c_str(), T, (size_t)p.dim,
          (size_t)p.experts, (size_t)p.top_k, (size_t)p.latent);
    p.ffn = block_ffn(m, 2);
    CHECK(p.ffn == 96, "%s: ffn %zu", lay.c_str(), (size_t)p.ffn);

    for (int il : {2, 3, 5}) {
        const std::string N = std::to_string(il);
        const Array &xa = g.at("ref.ffn_inp-" + N), &ra = g.at("ref.shortcut-" + N);
        CHECK(xa.dims[0] == T && xa.dims[1] == p.dim && ra.dims[0] == T && ra.dims[1] == p.dim,
              "%s blk.%d: input shapes", lay.c_str(), il);
        Weights w = bundle(m, il, p);
        MoeResult R;
        moe_forward(w.L, xa.f.data(), ra.f.data(), T, R);

        seam(R.logits, g.at("ref.moe_logits-" + N), bar, ("blk." + N + " logits vs ref").c_str());
        seam(R.probs, g.at("ref.moe_probs-" + N), bar, ("blk." + N + " probs vs ref").c_str());
        seam(R.probs, g.at("llama.ffn_moe_probs-" + N), bar, ("blk." + N + " probs vs llama").c_str());
        seam(R.sel, g.at("ref.moe_sel-" + N), bar, ("blk." + N + " scores vs ref").c_str());
        seam(R.margin, g.at("ref.moe_margin-" + N), bar, ("blk." + N + " margin vs ref").c_str());
        ids_seam(R.ids, g.at("ref.moe_ids_own-" + N), ("blk." + N + " ids vs ref own").c_str());
        ids_seam(R.ids, g.at("llama.ffn_moe_topk-" + N), ("blk." + N + " ids vs llama topk").c_str());
        seam(R.weights, g.at("ref.moe_w-" + N), bar, ("blk." + N + " weights vs ref").c_str());
        seam(R.weights, g.at("llama.ffn_moe_weights-" + N), bar, ("blk." + N + " weights vs llama").c_str());
        seam(R.latent, g.at("ref.moe_latent-" + N), bar, ("blk." + N + " latent vs ref").c_str());
        seam(R.routed, g.at("ref.moe_routed-" + N), bar, ("blk." + N + " routed vs ref").c_str());
        seam(R.shared, g.at("ref.moe_shared-" + N), bar, ("blk." + N + " shared vs ref").c_str());
        seam(R.y, g.at("ref.ffn_out-" + N), bar, ("blk." + N + " ffn_out vs ref").c_str());
        std::printf("%s blk.%d: router + experts + shared ok (picks exact vs llama)\n", lay.c_str(), il);
    }

    // the MTP block 7: its ffn input is rebuilt from the goldens (mtp_x, the DSA output, the two norms),
    // routed from mtp_x through ffn_pre_exp_norm - ref.py's mtp() on the record values
    const size_t Tm = T - 1;
    const Array &mx = g.at("ref.mtp.mtp_x"), &mo = g.at("ref.mtp.mixer_out-7");
    CHECK(mx.dims[0] == Tm && mx.dims[1] == p.dim && mo.dims[0] == Tm && mo.dims[1] == p.dim,
          "%s: mtp input shapes", lay.c_str());
    Weights w = bundle(m, 7, p);
    std::vector<float> resid(Tm * p.dim), cur(Tm * p.dim), routed(Tm * p.dim);
    for (size_t i = 0; i < resid.size(); ++i) resid[i] = mx.f[i] + mo.f[i];
    const std::vector<float> fn = m.f32("blk.7.ffn_norm.weight"), pn = m.f32("blk.7.ffn_pre_exp_norm.weight");
    for (size_t t = 0; t < Tm; ++t) {
        rms_norm(resid.data() + t * p.dim, cur.data() + t * p.dim, fn.data(), p.dim, p.eps);
        rms_norm(mx.f.data() + t * p.dim, routed.data() + t * p.dim, pn.data(), p.dim, p.eps);
    }
    MoeResult R;
    moe_forward(w.L, cur.data(), routed.data(), Tm, R);
    seam(R.probs, g.at("ref.mtp.moe_probs-7"), bar, "mtp probs vs ref");
    seam(R.probs, g.at("llama.mtp.ffn_moe_probs-7"), bar, "mtp probs vs llama");
    seam(R.sel, g.at("ref.mtp.moe_sel-7"), bar, "mtp scores vs ref");
    ids_seam(R.ids, g.at("ref.mtp.moe_ids_own-7"), "mtp ids vs ref own");
    ids_seam(R.ids, g.at("llama.mtp.ffn_moe_topk-7"), "mtp ids vs llama topk");
    seam(R.weights, g.at("ref.mtp.moe_w-7"), bar, "mtp weights vs ref");
    seam(R.weights, g.at("llama.mtp.ffn_moe_weights-7"), bar, "mtp weights vs llama");
    seam(R.latent, g.at("ref.mtp.moe_latent-7"), bar, "mtp latent vs ref");
    seam(R.routed, g.at("ref.mtp.moe_routed-7"), bar, "mtp routed vs ref");
    seam(R.shared, g.at("ref.mtp.moe_shared-7"), bar, "mtp shared vs ref");
    seam(R.y, g.at("ref.mtp.ffn_out-7"), bar, "mtp ffn_out vs ref");
    std::printf("%s blk.7 (mtp): router + experts + shared ok (picks exact vs llama)\n", lay.c_str());
}

// ---- the synthetic checks
static void encodings() {
    // row_bytes against ggml's own block sizes
    CHECK(nemochonk::moe::row_bytes(kTypeMXFP4, 256) == 256 / 32 * sizeof(block_mxfp4), "mxfp4 row bytes");
    CHECK(nemochonk::moe::row_bytes(kTypeQ8_0, 256) == 256 / 32 * sizeof(block_q8_0), "q8_0 row bytes");
    CHECK(nemochonk::moe::row_bytes(kTypeIQ3_S, 256) == sizeof(block_iq3_s), "iq3_s row bytes");
    CHECK(nemochonk::moe::row_bytes(kTypeBF16, 7) == 14 && nemochonk::moe::row_bytes(kTypeF32, 7) == 28,
          "bf16 / f32 row bytes");

    // the encodings against nemochonk/ref's, on values and on the ties ggml-cpu's rounding cares about
    uint32_t s = 12345;
    auto rnd = [&s]() {
        s = s * 1664525u + 1013904223u;
        return (float)((int)(s >> 8) % 2001) / 500.0f - 2.0f;
    };
    std::vector<float> x(32 * 64), y1(32 * 64), y2(32 * 64);
    for (auto& v : x) v = rnd();
    nemochonk::moe::round_q8_0(x.data(), y1.data(), x.size());
    ::nemochonk::ref::round_q8_0(x.data(), y2.data(), x.size());
    CHECK(y1 == y2, "round_q8_0 vs ref");
    std::vector<int8_t> c(x.size());
    std::vector<float> d(x.size() / 32);
    q8_0_quant(x.data(), x.size(), c.data(), d.data());
    std::vector<float> back(x.size());
    for (size_t i = 0; i < x.size(); ++i) back[i] = (float)c[i] * d[i / 32];
    CHECK(back == y1, "q8_0_quant codes x scale == round_q8_0");
    std::vector<int8_t> c2(x.size());
    std::vector<float> d2(x.size() / 32);
    q8_0_quant(y1.data(), y1.size(), c2.data(), d2.data());
    CHECK(c2 == c && d2 == d, "q8_0_quant idempotent");
    float t[32] = {127.0f, 14.5f, -14.5f, 15.5f}, ty[32];
    nemochonk::moe::round_q8_0(t, ty, 32);
    CHECK(ty[1] == 14 && ty[2] == -14 && ty[3] == 16 && ty[4] == 0, "q8_0 ties to even");
    float tiny[32];
    for (int i = 0; i < 32; ++i) tiny[i] = (i ? 1.0f : -1.0f) * 1e-30f;
    nemochonk::moe::round_q8_0(tiny, ty, 32);
    bool all_zero = true;
    for (int i = 0; i < 32; ++i) all_zero &= ty[i] == 0.0f;
    CHECK(all_zero, "tiny-amax block zeroes");
    for (int i = 0; i < 4096; ++i) {
        const float f = (float)i * 0.017f - 30.0f;
        CHECK(nemochonk::moe::round_bf16(f) == ::nemochonk::ref::round_bf16(f), "round_bf16 vs ref");
        CHECK(nemochonk::moe::f16_to_f32(nemochonk::moe::f32_to_f16(f)) == ::nemochonk::ref::f16_to_f32(::nemochonk::ref::f32_to_f16(f)),
              "f16 vs ref");
    }
    for (int i = 0; i < 256; ++i) CHECK(nemochonk::moe::e8m0_half((uint8_t)i) == ::nemochonk::ref::e8m0_half((uint8_t)i), "e8m0");

    // relu2_clamp: zero below, the clamp's square above, monotone between
    float z = 0;
    relu2_one(-3.0f, &z, 16.0f);
    CHECK(z == 0.0f, "relu2 negative");
    relu2_one(0.0f, &z, 16.0f);
    CHECK(z == 0.0f, "relu2 zero");
    relu2_one(1e9f, &z, 16.0f);
    CHECK(z == 256.0f, "relu2 clamped");
    float prev = -1.0f;
    for (int i = 0; i <= 200; ++i) {
        relu2_one((float)i * 0.2f, &z, 16.0f);
        CHECK(z >= prev, "relu2 monotone");
        prev = z;
    }
    CHECK(prev <= 256.0f, "relu2 bounded");
}

// a naive f64 matmul, the test's own view of ref.py's mm on F32 weights
static std::vector<float> naive_mm(const float* W, size_t out, size_t in, const float* x, size_t T) {
    std::vector<float> y(T * out);
    for (size_t t = 0; t < T; ++t)
        for (size_t o = 0; o < out; ++o) {
            double acc = 0;
            for (size_t k = 0; k < in; ++k) acc += (double)W[o * in + k] * x[t * in + k];
            y[t * out + o] = (float)acc;
        }
    return y;
}

static void router_rules() {
    // ties: equal scores to the lower index, ids ascending (ref.py's topk_set)
    const float scores[6] = {1.0f, 2.0f, 2.0f, 3.0f, 2.0f, 3.0f};
    int32_t ids[3];
    topk_row(scores, 6, 3, ids);
    CHECK(ids[0] == 1 && ids[1] == 3 && ids[2] == 5, "topk ties: %d %d %d", ids[0], ids[1], ids[2]);

    // the route weights: the f64 sum divided in f32, scaled; a zero row clamps at 2^-14
    const float probs[4] = {0.4f, 0.2f, 0.0f, 0.0f};
    const int32_t pids[2] = {0, 1}, zids[2] = {2, 3};
    float w[2];
    route_weights(probs, pids, w, 2, 3.16f, true);
    double s = (double)probs[0] + (double)probs[1];
    const float sf = (float)s;
    CHECK(w[0] == 0.4f / sf * 3.16f && w[1] == 0.2f / sf * 3.16f, "route weights: %g %g", w[0], w[1]);
    route_weights(probs, zids, w, 2, 3.16f, true);
    CHECK(w[0] == 0.0f && w[1] == 0.0f, "route weights zero row");
    const float tp[4] = {1e-6f, 1e-6f, 0, 0};
    route_weights(tp, pids, w, 2, 1.0f, true);
    CHECK(w[0] == 1e-6f / 6.103515625e-5f, "renorm clamp: %g", w[0]);

    // a whole layer on hand-built F32 weights: the two bias spaces, the sigmoid, the weights, and the wiring
    // (logits / latent / shared / y) against the test's own naive matmuls
    LayerParams p;
    p.dim = 32; p.latent = 32; p.ffn = 32; p.experts = 4; p.top_k = 2; p.routed_scale = 3.16f; p.renorm = true;
    p.clamp = 16.0f; p.eps = 1e-5f; p.bias_in_score_space = true;
    std::vector<float> gate(4 * 32), lat_down(32 * 32), lat_up(32 * 32), sh_up(32 * 32), sh_down(32 * 32),
        up(4 * 32 * 32), down(4 * 32 * 32), bias(4), norm(32, 1.0f), x(2 * 32), routed(2 * 32);
    uint32_t st = 777;
    auto rndw = [&st]() {
        st = st * 1103515245u + 12345u;
        return 0.02f * (float)((int)((st >> 16) % 2001) - 1000) / 1000.0f;
    };
    for (auto& v : gate) v = rndw();
    for (auto& v : lat_down) v = rndw();
    for (auto& v : lat_up) v = rndw();
    for (auto& v : sh_up) v = rndw();
    for (auto& v : sh_down) v = rndw();
    for (auto& v : up) v = rndw();
    for (auto& v : down) v = rndw();
    for (int e = 0; e < 4; ++e) bias[e] = 0.1f * (float)e;
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.05f * (float)((int)i % 7 - 3);
    routed = x;

    Weights wg;
    wg.bias = bias;
    wg.norm = norm;
    wg.L.p = p;
    wg.L.t_gate = wg.L.t_lat_down = wg.L.t_lat_up = wg.L.t_sh_up = wg.L.t_sh_down = kTypeF32;
    wg.L.t_up = wg.L.t_down = kTypeF32;
    wg.L.gate = (const uint8_t*)gate.data();
    wg.L.lat_down = (const uint8_t*)lat_down.data();
    wg.L.lat_up = (const uint8_t*)lat_up.data();
    wg.L.sh_up = (const uint8_t*)sh_up.data();
    wg.L.sh_down = (const uint8_t*)sh_down.data();
    wg.L.up = (const uint8_t*)up.data();
    wg.L.down = (const uint8_t*)down.data();
    wg.L.bias = bias.data();
    wg.L.routed_norm = norm.data();

    MoeResult R;
    moe_forward(wg.L, x.data(), routed.data(), 2, R);
    const auto lg = naive_mm(gate.data(), 4, 32, routed.data(), 2);
    CHECK(R.logits == lg, "logits vs naive mm");
    bool probs_ok = true;
    for (size_t i = 0; i < R.probs.size(); ++i) probs_ok &= R.probs[i] == sigmoid_f32(R.logits[i]);
    CHECK(probs_ok, "probs == sigmoid(logits)");
    bool sel_ok = true;
    for (size_t t = 0; t < 2; ++t)
        for (size_t e = 0; e < 4; ++e) sel_ok &= R.sel[t * 4 + e] == R.probs[t * 4 + e] + bias[e];
    CHECK(sel_ok, "score-space scores == probs + bias");
    for (size_t t = 0; t < 2; ++t)
        for (size_t j = 0; j < 2; ++j) {
            double ws = (double)R.probs[t * 4 + (size_t)R.ids[t * 2 + j]];
            ws += (double)R.probs[t * 4 + (size_t)R.ids[t * 2 + (1 - j)]];
            const float sf2 = (float)ws;
            CHECK(R.weights[t * 2 + j] == R.probs[t * 4 + (size_t)R.ids[t * 2 + j]] / sf2 * 3.16f,
                  "weights row %zu pick %zu", t, j);
        }
    CHECK(R.latent == naive_mm(lat_down.data(), 32, 32, routed.data(), 2), "latent vs naive mm");
    std::vector<float> si(2 * 32, 0.0f);
    relu2_clamp(naive_mm(sh_up.data(), 32, 32, x.data(), 2).data(), si.data(), si.size(), 16.0f);
    CHECK(R.shared == naive_mm(sh_down.data(), 32, 32, si.data(), 2), "shared vs naive mm (reads x)");
    CHECK(R.y == std::vector<float>([&]() {
              const auto ly = naive_mm(lat_up.data(), 32, 32, R.routed.data(), 2);
              std::vector<float> y(2 * 32);
              for (size_t i = 0; i < y.size(); ++i) y[i] = R.shared[i] + ly[i];
              return y;
          }()),
          "y == shared + latent_up . routed");

    // the logit space: the bias adds to the logits instead
    p.bias_in_score_space = false;
    wg.L.p = p;
    MoeResult R2;
    moe_forward(wg.L, x.data(), routed.data(), 2, R2);
    bool sel2_ok = true;
    for (size_t t = 0; t < 2; ++t)
        for (size_t e = 0; e < 4; ++e) sel2_ok &= R2.sel[t * 4 + e] == R2.logits[t * 4 + e] + bias[e];
    CHECK(sel2_ok, "logit-space scores == logits + bias");
    CHECK(R2.probs == R.probs && R2.latent == R.latent, "the bias space moves the picks, not the path");
}

int main() {
    if (fixture_dir().empty()) {
        std::fprintf(stderr, "built without NEMOCHONK_FIXTURE_DIR (link nemochonk_ref)\n");
        return 1;
    }
    try {
        encodings();
        router_rules();
        layout_moe("f32", 1e-5);
        layout_moe("mx", 1e-2);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk_moe_parity_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}