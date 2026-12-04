// src/ik2/metal/tests/ik2_metal_kernels_test.cpp - every Metal op against its CPU reference (ik2_metal_ref.hpp via
// CpuOps) on random inputs at Inkling-2-Mini's shapes, then the whole engine on the synthetic inkling2_loop GGUF:
// the Metal ops' greedy tokens and logits against the CPU ops'.  Needs a Metal GPU.
#include "ik2_metal_engine.hpp"
#include "ik2_synth_model.hpp"
#include "mtl_ops.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace ik2;
using metal::Buf;

namespace {

int g_fail = 0, g_checks = 0;
std::mt19937 g_rng(1234);

float rnd(float s = 1.0f) { return std::uniform_real_distribution<float>(-s, s)(g_rng); }

// the same bytes in a CPU buffer and a Metal one
struct Pair {
    Buf c, m;
};
Pair make(metal::CpuOps& co, metal::MetalOps& mo, size_t bytes) {
    Pair p{co.alloc(bytes), mo.alloc(bytes)};
    return p;
}
Pair f32s(metal::CpuOps& co, metal::MetalOps& mo, size_t n, float s = 1.0f) {
    Pair p = make(co, mo, n * 4);
    for (size_t i = 0; i < n; ++i) p.c.as<float>()[i] = p.m.as<float>()[i] = rnd(s);
    return p;
}
Pair f16s(metal::CpuOps& co, metal::MetalOps& mo, size_t n, float s = 1.0f) {
    Pair p = make(co, mo, n * 2);
    for (size_t i = 0; i < n; ++i) p.c.as<uint16_t>()[i] = p.m.as<uint16_t>()[i] = mref::f2h(rnd(s));
    return p;
}
// random blocks of a type (scales kept sane: a NVFP4 UE4M3 scale byte, a Q8_0 F16 scale)
Pair blocks(metal::CpuOps& co, metal::MetalOps& mo, int ty, int rows, int K) {
    const size_t rb = mref::row_bytes(ty, K), n = rb * rows;
    Pair p = make(co, mo, n);
    uint8_t* b = p.c.as<uint8_t>();
    for (size_t i = 0; i < n; ++i) b[i] = (uint8_t) (g_rng() & 0xFF);
    if (ty == mref::kNVFP4)
        for (size_t blk = 0; blk < n / 36; ++blk)
            for (int s = 0; s < 4; ++s) b[blk * 36 + s] = (uint8_t) (0x28 + (g_rng() % 24));   // 2^-3 .. 2^0
    if (ty == mref::kQ8_0)
        for (size_t blk = 0; blk < n / 34; ++blk) {
            const uint16_t h = mref::f2h(0.002f + 0.01f * std::fabs(rnd()));
            b[blk * 34] = (uint8_t) (h & 0xFF), b[blk * 34 + 1] = (uint8_t) (h >> 8);
        }
    std::memcpy(p.m.p, b, n);
    return p;
}

// max |a - b| / (max |a| + tiny) over n floats
void cmp(const char* what, const float* a, const float* b, size_t n, float tol) {
    double md = 0, ma = 0;
    size_t bad = n;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) a[i] - b[i]);
        if (!(d <= md)) md = d, bad = i;
        ma = std::fmax(ma, std::fabs(a[i]));
    }
    const double rel = md / (ma + 1e-30);
    ++g_checks;
    const bool ok = rel <= tol && std::isfinite(rel);
    if (!ok) ++g_fail;
    std::printf("%s %-28s max|d| %.3g  rel %.3g%s\n", ok ? "ok  " : "FAIL", what, md, rel,
                ok ? "" : (" at " + std::to_string(bad)).c_str());
}
void cmp16(const char* what, const uint16_t* a, const uint16_t* b, size_t n, float tol) {
    std::vector<float> x(n), y(n);
    for (size_t i = 0; i < n; ++i) x[i] = mref::h2f(a[i]), y[i] = mref::h2f(b[i]);
    cmp(what, x.data(), y.data(), n, tol);
}

void kernels(metal::MetalOps& mo) {
    metal::CpuOps co;
    const int C = 2304, H = 24, KV = 8, D = 128, E = 128, K = 8, F = 1152, d_rel = 16, R = 64;
    const float tol = 2e-5f;
    // products
    for (int ty : {mref::kQ8_0, mref::kNVFP4}) {
        Pair W = blocks(co, mo, ty, 3072, C), x = f32s(co, mo, C), y = make(co, mo, 3072 * 4);
        co.mv_blocks(ty, W.c, 3072, C, x.c, y.c);
        mo.mv_blocks(ty, W.m, 3072, C, x.m, y.m);
        mo.sync();
        cmp(ty == mref::kQ8_0 ? "mv_blocks Q8_0" : "mv_blocks NVFP4", y.c.as<float>(), y.m.as<float>(), 3072, tol);
    }
    {
        Pair W = f16s(co, mo, (size_t) E * C, 0.05f), x = f32s(co, mo, C), y = make(co, mo, E * 4);
        co.mv_f16(W.c, E, C, x.c, y.c);
        mo.mv_f16(W.m, E, C, x.m, y.m);
        mo.sync();
        cmp("mv_f16", y.c.as<float>(), y.m.as<float>(), E, tol);
    }
    {
        Pair W = blocks(co, mo, mref::kQ8_0, 40, C), y = make(co, mo, C * 4);
        co.emb_row(mref::kQ8_0, W.c, 17, C, y.c);
        mo.emb_row(mref::kQ8_0, W.m, 17, C, y.m);
        mo.sync();
        cmp("emb_row Q8_0", y.c.as<float>(), y.m.as<float>(), C, 0);
    }
    {
        Pair x = f32s(co, mo, 3 * C), w = f32s(co, mo, C), y = make(co, mo, 3 * C * 4);
        co.rms(x.c, w.c, 3, C, 1e-5f, y.c);
        mo.rms(x.m, w.m, 3, C, 1e-5f, y.m);
        mo.sync();
        cmp("rms", y.c.as<float>(), y.m.as<float>(), 3 * C, tol);
    }
    {   // the residuals: 5 states, 4 queries
        Pair st = f32s(co, mo, 5 * C), q = f32s(co, mo, 4 * C, 0.2f), o = make(co, mo, 4 * C * 4);
        co.attn_res(st.c, C * 4, 5, q.c, 4, C, 1e-6f, o.c);
        mo.attn_res(st.m, C * 4, 5, q.m, 4, C, 1e-6f, o.m);
        mo.sync();
        cmp("attn_res", o.c.as<float>(), o.m.as<float>(), 4 * C, tol);
    }
    {
        Pair x = f32s(co, mo, C), m = f32s(co, mo, C), Dw = f32s(co, mo, (size_t) R * 2 * C, 0.02f);
        Pair Fw = f32s(co, mo, (size_t) R * C, 0.05f), Gw = f32s(co, mo, (size_t) R * C, 0.05f), g = make(co, mo, R * 4);
        Pair y = make(co, mo, C * 4);
        co.loop_gate(x.c, m.c, Dw.c, Fw.c, Gw.c, C, R, 1e-6f, g.c, y.c);
        mo.loop_gate(x.m, m.m, Dw.m, Fw.m, Gw.m, C, R, 1e-6f, g.m, y.m);
        mo.sync();
        cmp("loop_gate", y.c.as<float>(), y.m.as<float>(), C, tol);
        co.loop_gate(x.c, m.c, Dw.c, Fw.c, Gw.c, C, R, 1e-6f, g.c, x.c);   // (in place, as the engine runs it)
        mo.loop_gate(x.m, m.m, Dw.m, Fw.m, Gw.m, C, R, 1e-6f, g.m, x.m);
        mo.sync();
        cmp("loop_gate in place", x.c.as<float>(), x.m.as<float>(), C, tol);
    }
    {
        const int ext = 1024;
        Pair r = f32s(co, mo, H * d_rel), pr = f32s(co, mo, (size_t) ext * d_rel), b = make(co, mo, (size_t) H * ext * 4);
        co.rel_bias(r.c, pr.c, H, d_rel, ext, b.c);
        mo.rel_bias(r.m, pr.m, H, d_rel, ext, b.m);
        mo.sync();
        cmp("rel_bias", b.c.as<float>(), b.m.as<float>(), (size_t) H * ext, tol);
    }
    // prep + attention over a ring cache: positions 0..N-1 written one at a time, then attention at the last
    for (int full = 0; full < 2; ++full) {
        const int cap = full ? 3000 : 1040, N = full ? 2900 : 1500, window = full ? (1 << 30) : 1024;
        const int ext = full ? 4096 : 1024, ring = full ? 0 : cap;
        Pair kc = make(co, mo, (size_t) cap * KV * D * 2), vc = make(co, mo, (size_t) cap * KV * D * 2);
        Pair qc = f32s(co, mo, H * D, 0.1f), rc = f32s(co, mo, H * d_rel, 0.3f), sw = f16s(co, mo, (size_t) H * C, 0.02f);
        Pair x = f32s(co, mo, C), sink = make(co, mo, H * 4), q = make(co, mo, H * D * 4), r = make(co, mo, H * d_rel * 4);
        Pair kin = make(co, mo, KV * D * 4), vin = make(co, mo, KV * D * 4);
        for (int pos = 0; pos < N; ++pos) {   // the cache by the CPU, the same bytes in both
            for (int i = 0; i < KV * D; ++i) kin.c.as<float>()[i] = rnd(3), vin.c.as<float>()[i] = rnd(1);
            std::memcpy(q.c.p, qc.c.p, H * D * 4);
            std::memcpy(r.c.p, rc.c.p, H * d_rel * 4);
            co.prep_qkv_r(x.c, q.c, Buf{}, kin.c, kc.c, vin.c, vc.c, r.c, Buf{}, pos, H, KV, D, d_rel, 2.5f, 3.0f,
                          1e-5f, full, 0.3f, 256.0f, ring, sw.c, C, sink.c);
        }
        std::memcpy(kc.m.p, kc.c.p, kc.c.bytes);
        std::memcpy(vc.m.p, vc.c.p, vc.c.bytes);
        // the last position's prep again on both (same inputs) - its K / V slot, clips and sink
        const int pos = N - 1;
        std::memcpy(kin.m.p, kin.c.p, KV * D * 4);
        std::memcpy(vin.m.p, vin.c.p, KV * D * 4);
        Pair qcl = f32s(co, mo, H * D, 1.5f), rcl = f32s(co, mo, H * d_rel, 1.5f);
        for (Buf* b : {&q.c, &q.m}) std::memcpy(b->p, qc.c.p, H * D * 4);
        for (Buf* b : {&r.c, &r.m}) std::memcpy(b->p, rc.c.p, H * d_rel * 4);
        co.prep_qkv_r(x.c, q.c, qcl.c, kin.c, kc.c, vin.c, vc.c, r.c, rcl.c, pos, H, KV, D, d_rel, 2.5f, 3.0f, 1e-5f,
                      full, 0.3f, 256.0f, ring, sw.c, C, sink.c);
        mo.prep_qkv_r(x.m, q.m, qcl.m, kin.m, kc.m, vin.m, vc.m, r.m, rcl.m, pos, H, KV, D, d_rel, 2.5f, 3.0f, 1e-5f,
                      full, 0.3f, 256.0f, ring, sw.m, C, sink.m);
        mo.sync();
        cmp(full ? "prep q (full)" : "prep q (sliding)", q.c.as<float>(), q.m.as<float>(), H * D, tol);
        cmp(full ? "prep r (full)" : "prep r (sliding)", r.c.as<float>(), r.m.as<float>(), H * d_rel, tol);
        cmp("prep sink", sink.c.as<float>(), sink.m.as<float>(), H, tol);
        cmp16("prep K/V cache", kc.c.as<uint16_t>(), kc.m.as<uint16_t>(), (size_t) cap * KV * D, 1e-3f);
        cmp16("prep V cache", vc.c.as<uint16_t>(), vc.m.as<uint16_t>(), (size_t) cap * KV * D, 1e-3f);
        std::memcpy(kc.m.p, kc.c.p, kc.c.bytes);   // (the one-ulp FP16 roundings out of the attention's check)
        std::memcpy(vc.m.p, vc.c.p, vc.c.bytes);
        Pair bias = f32s(co, mo, (size_t) H * ext, 0.5f), o = make(co, mo, H * D * 4);
        int k0 = 0, nk = pos + 1;
        if (!full && nk > cap) k0 = nk - cap, nk = cap;
        const float qs = 1.0f / std::sqrt((float) D);
        for (int cut : {1, 0}) {   // a short context too (one key), then the whole one
            const int k0c = cut ? 0 : k0, nkc = cut ? 1 : nk, qp = cut ? 0 : pos;
            co.attn_decode(q.c, bias.c, sink.c, kc.c, vc.c, ring, H, KV, D, k0c, nkc, qp, qs, ext, window, o.c);
            mo.attn_decode(q.m, bias.m, sink.m, kc.m, vc.m, ring, H, KV, D, k0c, nkc, qp, qs, ext, window, o.m);
            mo.sync();
            cmp(cut ? "attn_decode 1 key" : (full ? "attn_decode full" : "attn_decode window"), o.c.as<float>(),
                o.m.as<float>(), H * D, 1e-4f);
        }
    }
    {
        Pair o = f32s(co, mo, H * D), g = f32s(co, mo, H * D, 3);
        co.gate_mul(o.c, g.c, H * D);
        mo.gate_mul(o.m, g.m, H * D);
        mo.sync();
        cmp("gate_mul", o.c.as<float>(), o.m.as<float>(), H * D, tol);
    }
    for (int dyn = 0; dyn < 2; ++dyn) {
        const int Cc = dyn ? KV * D : C;
        Pair x = f32s(co, mo, Cc), h = f32s(co, mo, 3 * Cc), w = f32s(co, mo, 4 * Cc), dy = f32s(co, mo, KV * 4);
        Pair res = f32s(co, mo, Cc), y = make(co, mo, Cc * 4);
        co.conv4(x.c, h.c, w.c, dyn ? dy.c : Buf{}, KV, 1, Cc, dyn ? Buf{} : res.c, y.c);
        mo.conv4(x.m, h.m, w.m, dyn ? dy.m : Buf{}, KV, 1, Cc, dyn ? Buf{} : res.m, y.m);
        mo.sync();
        cmp(dyn ? "conv4 dyn" : "conv4 res", y.c.as<float>(), y.m.as<float>(), Cc, tol);
        cmp("conv4 history", h.c.as<float>(), h.m.as<float>(), 3 * Cc, 0);
    }
    {
        Pair lg = f32s(co, mo, E, 4), b = f32s(co, mo, E, 0.1f), top = make(co, mo, K * 4), w = make(co, mo, K * 4);
        co.route(lg.c, b.c, E, K, 8.0f, top.c, w.c);
        mo.route(lg.m, b.m, E, K, 8.0f, top.m, w.m);
        mo.sync();
        bool same = std::memcmp(top.c.p, top.m.p, K * 4) == 0;
        ++g_checks;
        if (!same) ++g_fail;
        std::printf("%s route picks\n", same ? "ok  " : "FAIL");
        cmp("route weights", w.c.as<float>(), w.m.as<float>(), K, tol);
    }
    for (int ty : {mref::kNVFP4, mref::kQ8_0}) {   // one expert: gate_up + SwiGLU, then down
        Pair gu = blocks(co, mo, ty, 2 * F, C), dn = blocks(co, mo, ty, C, F), x = f32s(co, mo, C, 0.5f);
        Pair h = make(co, mo, F * 2), y = make(co, mo, C * 4);
        const size_t rb = mref::row_bytes(ty, C);
        co.experts_gate_up_swiglu(gu.c, Buf::sub(gu.c, F * rb), ty, ty, x.c, C, F, 0.7f, 0.7f, 4.0f, 25.0f, h.c);
        mo.experts_gate_up_swiglu(gu.m, Buf::sub(gu.m, F * rb), ty, ty, x.m, C, F, 0.7f, 0.7f, 4.0f, 25.0f, h.m);
        mo.sync();
        cmp16(ty == mref::kNVFP4 ? "gate_up NVFP4" : "gate_up Q8_0", h.c.as<uint16_t>(), h.m.as<uint16_t>(), F, 2e-3f);
        std::memcpy(h.m.p, h.c.p, F * 2);
        co.experts_down(dn.c, ty, h.c, C, F, y.c);
        mo.experts_down(dn.m, ty, h.m, C, F, y.m);
        mo.sync();
        cmp(ty == mref::kNVFP4 ? "down NVFP4" : "down Q8_0", y.c.as<float>(), y.m.as<float>(), C, tol);
    }
    {
        Pair y = f32s(co, mo, (size_t) K * C), h = f32s(co, mo, 3 * C), w = f32s(co, mo, 4 * C), res = f32s(co, mo, C);
        Pair out = make(co, mo, C * 4);
        metal::PerSlot sel;
        for (int k = 0; k < K; ++k) sel.inv[k] = K - 1 - k, sel.wt[k] = rnd(2);
        co.moe_combine_conv(y.c, sel, K, C, h.c, w.c, res.c, out.c);
        mo.moe_combine_conv(y.m, sel, K, C, h.m, w.m, res.m, out.m);
        mo.sync();
        cmp("moe_combine_conv", out.c.as<float>(), out.m.as<float>(), C, tol);
    }
    {
        const size_t n = 200058;
        Pair x = f32s(co, mo, n, 40);
        co.softcap(x.c, n, 30);
        mo.softcap(x.m, n, 30);
        mo.sync();
        cmp("softcap", x.c.as<float>(), x.m.as<float>(), n, 1e-6f);
        x.m.as<float>()[123457] = x.c.as<float>()[123457] = 31.0f;   // (a tie at the top: the lower index wins)
        x.m.as<float>()[150001] = x.c.as<float>()[150001] = 31.0f;
        const int a = co.argmax(x.c, n), b = mo.argmax(x.m, n);
        ++g_checks;
        if (a != b || a != 123457) ++g_fail;
        std::printf("%s argmax %d / %d\n", a == b && a == 123457 ? "ok  " : "FAIL", a, b);
    }
}

// the whole engine: Metal ops against CPU ops on the synthetic model
void engine(mtl::Context& ctx) {
    const std::string path = (std::filesystem::temp_directory_path() / "ik2_metal_kernels_synth.gguf").string();
    std::string err;
    ik2_synth::write_model(path, err);
    if (!err.empty()) { std::printf("FAIL synth: %s\n", err.c_str()); ++g_fail; return; }
    auto run = [&](bool gpu, int n_prompt) {
        gguf::File f;
        metal::Ik2Config c;
        if (!f.open(path, err) || !metal::parse_config(f, c, err)) { std::printf("FAIL open: %s\n", err.c_str()); ++g_fail; return metal::Engine::Out{}; }
        metal::CpuOps co;
        metal::MetalOps mo(ctx);
        if (gpu) mo.wrap_mapping(f.mapped(), f.mapped_bytes(), f.mapped_bytes());
        metal::Engine e;
        if (!e.load(f, c, 40, gpu ? (metal::Ops&) mo : (metal::Ops&) co, err)) { std::printf("FAIL load: %s\n", err.c_str()); ++g_fail; return metal::Engine::Out{}; }
        std::vector<int> ids = {7, 13, 29, 3, 3, 41, 8, 0, 19, 22, 5, 6, 30, 31, 2, 17, 9, 11, 25, 40};
        ids.resize((size_t) n_prompt);
        return e.generate(ids, n_prompt == 1 ? 0 : 8, true);
    };
    for (int np : {1, 3}) {   // (the random synthetic weights amplify the kernels' last-bit sums and FP16 h roundings)
        const auto a = run(false, np), b = run(true, np);
        cmp(np == 1 ? "engine logits, 1 token" : "engine logits, 3 + 8 tokens", a.last_logits.data(),
            b.last_logits.data(), a.last_logits.size(), np == 1 ? 1e-3f : 1e-2f);
    }
    const auto a = run(false, 20), b = run(true, 20);
    ++g_checks;
    const bool same = a.tokens == b.tokens && !a.tokens.empty();
    if (!same) ++g_fail;
    std::printf("%s engine greedy tokens (CPU", same ? "ok  " : "FAIL");
    for (int t : a.tokens) std::printf(" %d", t);
    std::printf(" | Metal");
    for (int t : b.tokens) std::printf(" %d", t);
    std::printf(")\n");
    if (a.last_logits.size() == b.last_logits.size() && !a.last_logits.empty())
        cmp("engine logits, 20 + 8 tokens", a.last_logits.data(), b.last_logits.data(), a.last_logits.size(), 2e-2f);
}

}  // namespace

int main() {
    mtl::Context ctx;
    std::printf("device: %s\n", ctx.device_name().c_str());
    {
        metal::MetalOps mo(ctx);
        kernels(mo);
    }
    engine(ctx);
    std::printf("ik2_metal_kernels_test: %d checks, %d failed%s\n", g_checks, g_fail, g_fail ? " - FAILED" : "");
    return g_fail ? 1 : 0;
}
