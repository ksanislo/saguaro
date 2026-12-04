// src/ik2/metal/ik2_metal_engine.hpp - the Inkling-2-Mini Metal engine's host: config, weights, per-token forward.
//
// The first target's text path (the port plan): UD-Q4_K_XL (llama.cpp-master inkling2_loop layout), every expert
// resident, the scalar row-dot experts, FP16 K / V, the resident token path applied one token at a time (prompt and
// decode alike), greedy argmax.  The op sequence mirrors ik2_main.cu's fast_token_launches - the CUDA engine's one
// resident token - and every op's arithmetic is ik2_metal_ref.hpp's: the Ops face below has two implementations,
// CpuOps (here, the ref directly) and the Metal one (mtl_ops.cpp over engines/qfn/metal's mtl_rt).  All buffers are
// shared-storage (CPU-visible pointers + a device handle), so the host's byte-offset addressing works everywhere.
//
// Builds everywhere (no Metal headers here); the CPU path runs and is tested on Linux
// (tests/ik2_metal_engine_test.cpp, a synthetic GGUF: the whole pipeline end to end).
#pragma once

#include "gguf_ik2.hpp"
#include "ik2_metal_ref.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace ik2 {
namespace metal {

using mref::kQ8_0;
using mref::kNVFP4;

struct Ik2Config {
    int n_layer = 0, C = 0, H = 0, KV = 0, D = 0, E = 0, K = 0, F = 0;
    int window = 0, d_rel = 0, extent = 0, extent_swa = 0, block = 0, n_vocab = 0, n_rows = 0;
    float eps = 0, route_scale = 0, qk_clip = 0, rel_clip = 0, alpha = 0, n_floor = 0;
    float gate_cap = 0, up_cap = 0, logit_cap = 0;
    int n_visit = 0, n_pass = 1, core0 = 0, core1 = 0, rank = 0;
    std::vector<char> sliding;   // per layer
};

// master (inkling2_loop) keys under both layouts, as ik2_main.cu:11500 reads them
inline bool parse_config(const gguf::File& f, Ik2Config& c, std::string& err) {
    const gguf::Value* arch = f.get("general.architecture");
    const bool ml = arch && arch->str == "inkling2_loop";
    if (!arch) { err = "no general.architecture"; return false; }
    if (!ml && arch->str != "inkling2") { err = "architecture is not inkling2 / inkling2_loop: " + arch->str; return false; }
    const std::string a = ml ? "inkling2_loop." : "inkling2.";
    auto key = [&](const char* k1, const char* k2 = nullptr) -> double {
        const gguf::Value* v = f.get(a + k1);
        if (!v && k2) v = f.get(a + k2);
        return v ? (v->is_array() ? (v->items.empty() ? 0.0 : v->items[0].num) : v->num) : 0.0 / 0.0;
    };
    auto req = [&](double& into, const char* what) -> bool {
        if (std::isnan(into)) { err = "no metadata key " + a + what; return false; }
        return true;
    };
    double v;
    v = key("block_count");             if (!req(v, "block_count")) return false; c.n_visit = (int) v;
    v = key("embedding_length");        if (!req(v, "embedding_length")) return false; c.C = (int) v;
    v = key("attention.head_count");    if (!req(v, "attention.head_count")) return false; c.H = (int) v;
    v = key("attention.head_count_kv"); if (!req(v, "attention.head_count_kv")) return false; c.KV = (int) v;
    v = key("attention.key_length");    if (!req(v, "attention.key_length")) return false; c.D = (int) v;
    v = key("expert_count");            if (!req(v, "expert_count")) return false; c.E = (int) v;
    v = key("expert_used_count");       if (!req(v, "expert_used_count")) return false; c.K = (int) v;
    v = key("expert_feed_forward_length"); if (!req(v, "expert_feed_forward_length")) return false; c.F = (int) v;
    v = key("attention.sliding_window"); if (!req(v, "attention.sliding_window")) return false; c.window = (int) v;
    v = key("d_rel", "attention.relative_length"); if (!req(v, "d_rel")) return false; c.d_rel = (int) v;
    v = key("rel_extent", "attention.relative_extent"); if (!req(v, "rel_extent")) return false; c.extent = (int) v;
    c.extent_swa = f.get(a + "rel_extent_swa") ? (int) key("rel_extent_swa") : c.window;
    v = key("attn_res.block_size");     if (!req(v, "attn_res.block_size")) return false; c.block = (int) v;
    v = key("unpadded_vocab_size", "vocab_size_unpadded"); if (!req(v, "vocab_size_unpadded")) return false; c.n_vocab = (int) v;
    v = key("attention.layer_norm_rms_epsilon"); if (!req(v, "layer_norm_rms_epsilon")) return false; c.eps = (float) v;
    v = key("expert_weights_scale");    if (!req(v, "expert_weights_scale")) return false; c.route_scale = (float) v;
    v = key("qk_clip_threshold", "attention.qk_clip"); if (!req(v, "qk_clip_threshold")) return false; c.qk_clip = (float) v;
    v = key("rel_clip_threshold", "attention.relative_clip"); if (!req(v, "rel_clip_threshold")) return false; c.rel_clip = (float) v;
    v = key("log_scaling_alpha", "attention.log_scale_alpha"); if (!req(v, "log_scaling_alpha")) return false; c.alpha = (float) v;
    v = key("log_scaling_n_floor", "attention.log_scale_floor"); if (!req(v, "log_scaling_n_floor")) return false; c.n_floor = (float) v;
    v = key("mlp_gate_softcap", "activation.situ_beta"); if (!req(v, "mlp_gate_softcap")) return false; c.gate_cap = (float) v;
    v = key("mlp_up_softcap", "activation.situ_linear_beta"); if (!req(v, "mlp_up_softcap")) return false; c.up_cap = (float) v;
    v = key("final_logit_softcapping"); if (!req(v, "final_logit_softcapping")) return false; c.logit_cap = (float) v;
    if (f.get(a + "num_loops") || f.get(a + "loop.count")) c.n_pass = (int) key("num_loops", "loop.count");
    if (c.n_pass > 1) {
        v = key("loop.core_start", "loop.start"); if (!req(v, "loop.core_start")) return false; c.core0 = (int) v;
        v = key("loop.core_end", "loop.end");     if (!req(v, "loop.core_end")) return false; c.core1 = (int) v;
        v = key("loop.gate_rank");                if (!req(v, "loop.gate_rank")) return false; c.rank = (int) v;
        if (ml) {
            const gguf::Value* var = f.get(a + "loop.varying");
            if (var && var->num != 0) { err = "the looped core varies from pass to pass: not read"; return false; }
            c.n_visit += (c.n_pass - 1) * (c.core1 - c.core0);
        }
        if (c.core0 <= 0 || c.core1 <= c.core0 || c.core0 % c.block || (c.core1 - c.core0) % c.block || c.rank <= 0) {
            err = "the looped core must start after the first block and span whole blocks";
            return false;
        }
    }
    const int n_core = c.core1 - c.core0;
    c.n_layer = c.n_visit - (c.n_pass - 1) * n_core;
    {   // the sliding pattern: master writes a layer's, PR #32187 a visit's
        const gguf::Value* sp = f.get(a + "attention.sliding_window_pattern");
        if (!sp || !sp->is_array()) { err = "no sliding_window_pattern array"; return false; }
        const bool by_layer = ml && (int) sp->items.size() == c.n_layer;
        if (!by_layer && (int) sp->items.size() != c.n_visit) { err = "sliding_window_pattern length"; return false; }
        c.sliding.resize((size_t) c.n_layer);
        for (int l = 0; l < c.n_layer; ++l) {
            const int vi = by_layer ? l : (l < c.core1 ? l : l + (c.n_pass - 1) * n_core);
            c.sliding[(size_t) l] = sp->items[(size_t) vi].num != 0;
        }
    }
    if (c.C <= 0 || c.H <= 0 || c.KV <= 0 || c.D <= 0 || c.H % c.KV || c.E <= 0 || c.K > c.E || c.F <= 0 ||
        c.block <= 0 || c.n_layer <= 0 || c.n_visit < c.n_layer) {
        err = "the config's shapes do not fit this engine";
        return false;
    }
    return true;
}

// a buffer: a device handle (an id<MTLBuffer> on Metal, null on the CPU) and its CPU-visible address
struct Buf {
    void* dev = nullptr;
    uint8_t* p = nullptr;
    size_t bytes = 0;
    // (a Buf is a view: as<T>() yields a mutable pointer even through a const Buf - the storage is shared)
    template <class T> T* as(size_t off = 0) const { return (T*) (p + off); }
    bool nil() const { return p == nullptr; }
    static Buf sub(const Buf& b, size_t off) { Buf r = b; r.p = b.p + off; r.bytes = b.bytes - off; return r; }
};

struct PerSlot {   // the visit's route picks, mirrored to the host every visit (the first target's simplicity)
    int top[64];
    float sg[64], su[64], wt[64];
    int inv[64];
};

// One visit's MoE: route over the logits, the K picked experts' rows, the combine with its conv and the residual.
// Expert e's gate_up bytes start at gu + e * gu_per (gate's F rows, then up's), its down bytes at dn + e * dn_per.
struct MoeArgs {
    Buf logits, probs_b, gu_scale, dn_scale;     // [E] each; the scales are ones where the tensor has none
    const uint8_t *gu = nullptr, *dn = nullptr;
    size_t gu_per = 0, dn_per = 0, gu_rb = 0;
    int tygu = 0, tydn = 0, E = 0, K = 0, C = 0, F = 0;
    float route_scale = 0, gcap = 0, ucap = 0;
    Buf x, top, wgt, wt, sgu, h16, y32, hist, conv_w, res, out;
};

// The op face: every method's arithmetic is ik2_metal_ref.hpp's (the parity tests measure the MSL against it).
struct Ops {
    virtual ~Ops() = default;
    virtual Buf alloc(size_t bytes) = 0;                 // zeroed
    virtual void emb_row(int ty, const Buf& embd, uint64_t row, int K, const Buf& y) = 0;
    virtual void rms(const Buf& x, const Buf& w, int rows, int D, float eps, const Buf& y) = 0;
    virtual void mv_blocks(int ty, const Buf& W, int N, int K, const Buf& x, const Buf& y) = 0;
    virtual void mv_f16(const Buf& W, int N, int K, const Buf& x, const Buf& y) = 0;
    virtual void attn_res(const Buf& st, size_t st_stride, int n, const Buf& q, int nq, int C, float eps, const Buf& out) = 0;
    virtual void loop_gate(const Buf& x, const Buf& m, const Buf& D, const Buf& F, const Buf& G, int C, int R,
                           float eps, const Buf& g_scratch, const Buf& y) = 0;
    virtual void rel_bias(const Buf& r, const Buf& proj, int H, int d_rel, int extent, const Buf& bias) = 0;
    virtual void prep_qkv_r(const Buf& x, const Buf& q, const Buf& q_clip, const Buf& k_in, const Buf& kc,
                            const Buf& v_in, const Buf& vc, const Buf& r, const Buf& r_clip, int pos, int H, int KV,
                            int D, int d_rel, float qk_clip, float rel_clip, float eps, bool log_scale, float alpha,
                            float n_floor, int kv_cap, const Buf& sink_w, int sink_k, const Buf& sink_y) = 0;
    virtual void attn_decode(const Buf& q, const Buf& bias, const Buf& sink, const Buf& kc, const Buf& vc, int kv_cap,
                             int H, int Hkv, int D, int k0, int nk, int qpos, float qk_scale, int extent, int window,
                             const Buf& out) = 0;
    virtual void gate_mul(const Buf& o, const Buf& g, size_t n) = 0;
    virtual void conv4(const Buf& x, const Buf& hist, const Buf& w, const Buf& dyn, int heads, int T, int C,
                       const Buf& res, const Buf& y) = 0;   // w [C][4]; dyn null or [heads][4]; res null
    virtual void route(const Buf& logits, const Buf& bias, int E, int K, float scale, const Buf& top, const Buf& w) = 0;
    virtual void experts_gate_up_swiglu(const Buf& gate, const Buf& up, int tyg, int tyu, const Buf& x, int C, int F,
                                        float sg, float su, float gcap, float ucap, const Buf& h16) = 0;
    virtual void experts_down(const Buf& down, int ty, const Buf& h16, int C, int F, const Buf& y) = 0;
    virtual void moe_combine_conv(const Buf& y, const PerSlot& sel, int K, int C, const Buf& hist, const Buf& w,
                                  const Buf& res, const Buf& out) = 0;
    virtual void softcap(const Buf& x, size_t n, float cap) = 0;
    virtual void copy_f32(const Buf& src, size_t src_off, const Buf& dst, size_t dst_off, size_t n) = 0;
    virtual int argmax(const Buf& x, size_t n) = 0;
    virtual void sync() {}   // Metal: every committed dispatch has landed (shared storage then reads true)
    // the whole MoE of a visit; this default reads the picks back to the host (the CPU ops), Metal keeps them there
    virtual void moe(const MoeArgs& a) {
        route(a.logits, a.probs_b, a.E, a.K, a.route_scale, a.top, a.wgt);
        sync();
        PerSlot sel;
        for (int k = 0; k < a.K; ++k) {
            const int e = a.top.as<int>()[k];
            sel.top[k] = e, sel.inv[k] = k;
            sel.sg[k] = sel.su[k] = a.gu_scale.as<float>()[e];
            sel.wt[k] = a.wgt.as<float>()[k] * a.dn_scale.as<float>()[e];
        }
        const size_t C = (size_t) a.C;
        for (int k = 0; k < a.K; ++k) {
            const Buf gu = Buf::sub(Buf{nullptr, (uint8_t*) a.gu, 0}, (size_t) sel.top[k] * a.gu_per);
            const Buf dn = Buf::sub(Buf{nullptr, (uint8_t*) a.dn, 0}, (size_t) sel.top[k] * a.dn_per);
            experts_gate_up_swiglu(gu, Buf::sub(gu, (size_t) a.F * a.gu_rb), a.tygu, a.tygu, a.x, a.C, a.F, sel.sg[k],
                                   sel.su[k], a.gcap, a.ucap, Buf::sub(a.h16, (size_t) k * a.F * 2));
            experts_down(dn, a.tydn, Buf::sub(a.h16, (size_t) k * a.F * 2), a.C, a.F, Buf::sub(a.y32, (size_t) k * C * 4));
        }
        moe_combine_conv(a.y32, sel, a.K, a.C, a.hist, a.conv_w, a.res, a.out);
    }
};

// the CPU Ops: the ref, unchanged
struct CpuOps : Ops {
    std::vector<std::vector<uint8_t>> keep;
    Buf alloc(size_t bytes) override {
        keep.emplace_back(bytes);
        Buf b;
        b.p = keep.back().data();
        b.bytes = bytes;
        return b;
    }
    void emb_row(int ty, const Buf& embd, uint64_t row, int K, const Buf& y) override {
        const size_t rb = mref::row_bytes(ty, K);
        const uint8_t* w = embd.as<uint8_t>() + row * rb;
        for (int i = 0; i < K; ++i) y.as<float>()[i] = mref::decode_value(ty, w, (size_t) i);
    }
    void rms(const Buf& x, const Buf& w, int rows, int D, float eps, const Buf& y) override {
        mref::rms(x.as<float>(), w.nil() ? nullptr : w.as<float>(), rows, D, eps, y.as<float>());
    }
    void mv_blocks(int ty, const Buf& W, int N, int K, const Buf& x, const Buf& y) override {
        mref::mv_blocks(ty, W.as<uint8_t>(), N, K, x.as<float>(), y.as<float>());
    }
    void mv_f16(const Buf& W, int N, int K, const Buf& x, const Buf& y) override {
        mref::mv_f16(W.as<uint16_t>(), N, K, x.as<float>(), y.as<float>());
    }
    void attn_res(const Buf& st, size_t st_stride, int n, const Buf& q, int nq, int C, float eps, const Buf& out) override {
        std::vector<const float*> ptr((size_t) n);
        for (int i = 0; i < n; ++i) ptr[(size_t) i] = st.as<float>() + (size_t) i * st_stride / 4;
        mref::attn_res(ptr.data(), n, q.as<float>(), nq, C, eps, out.as<float>());
    }
    void loop_gate(const Buf& x, const Buf& m, const Buf& D, const Buf& F, const Buf& G, int C, int R, float eps,
                   const Buf& g_scratch, const Buf& y) override {
        mref::loop_gate(x.as<float>(), m.as<float>(), D.as<float>(), F.as<float>(), G.as<float>(), C, R, eps,
                        g_scratch.as<float>(), y.as<float>());
    }
    void rel_bias(const Buf& r, const Buf& proj, int H, int d_rel, int extent, const Buf& bias) override {
        mref::rel_bias(r.as<float>(), proj.as<float>(), H, d_rel, extent, bias.as<float>());
    }
    void prep_qkv_r(const Buf& x, const Buf& q, const Buf& q_clip, const Buf& k_in, const Buf& kc, const Buf& v_in,
                    const Buf& vc, const Buf& r, const Buf& r_clip, int pos, int H, int KV, int D, int d_rel,
                    float qk_clip, float rel_clip, float eps, bool log_scale, float alpha, float n_floor, int kv_cap,
                    const Buf& sink_w, int sink_k, const Buf& sink_y) override {
        mref::prep_qkv_r(x.as<float>(), q.as<float>(), q_clip.nil() ? nullptr : q_clip.as<float>(), k_in.as<float>(),
                         kc.as<uint16_t>(), v_in.as<float>(), vc.as<uint16_t>(), r.as<float>(),
                         r_clip.nil() ? nullptr : r_clip.as<float>(), pos, H, KV, D, d_rel, qk_clip, rel_clip, eps,
                         log_scale, alpha, n_floor, kv_cap, sink_w.nil() ? nullptr : sink_w.as<uint16_t>(), sink_k,
                         sink_y.as<float>());
    }
    void attn_decode(const Buf& q, const Buf& bias, const Buf& sink, const Buf& kc, const Buf& vc, int kv_cap, int H,
                     int Hkv, int D, int k0, int nk, int qpos, float qk_scale, int extent, int window,
                     const Buf& out) override {
        mref::attn_decode(q.as<float>(), bias.as<float>(), sink.as<float>(), kc.as<uint16_t>(), vc.as<uint16_t>(),
                          kv_cap, H, Hkv, D, k0, nk, qpos, qk_scale, extent, window, out.as<float>());
    }
    void gate_mul(const Buf& o, const Buf& g, size_t n) override { mref::gate_mul(o.as<float>(), g.as<float>(), n); }
    void conv4(const Buf& x, const Buf& hist, const Buf& w, const Buf& dyn, int heads, int T, int C, const Buf& res,
               const Buf& y) override {
        mref::conv4(x.as<float>(), hist.as<float>(), w.as<float>(), dyn.nil() ? nullptr : dyn.as<float>(), heads, T, C,
                    res.nil() ? nullptr : res.as<float>(), y.as<float>());
    }
    void route(const Buf& logits, const Buf& bias, int E, int K, float scale, const Buf& top, const Buf& w) override {
        mref::route(logits.as<float>(), bias.as<float>(), E, K, scale, top.as<int>(), w.as<float>());
    }
    void experts_gate_up_swiglu(const Buf& gate, const Buf& up, int tyg, int tyu, const Buf& x, int C, int F, float sg,
                                float su, float gcap, float ucap, const Buf& h16) override {
        mref::experts_gate_up_swiglu(gate.as<uint8_t>(), up.as<uint8_t>(), tyg, tyu, x.as<float>(), C, F, sg, su, gcap,
                                     ucap, h16.as<uint16_t>());
    }
    void experts_down(const Buf& down, int ty, const Buf& h16, int C, int F, const Buf& y) override {
        mref::experts_down(down.as<uint8_t>(), ty, h16.as<uint16_t>(), C, F, y.as<float>());
    }
    void moe_combine_conv(const Buf& y, const PerSlot& sel, int K, int C, const Buf& hist, const Buf& w,
                          const Buf& res, const Buf& out) override {
        mref::moe_combine_conv(y.as<float>(), sel.inv, sel.wt, K, C, hist.as<float>(), w.as<float>(),
                               res.nil() ? nullptr : res.as<float>(), out.as<float>());
    }
    void softcap(const Buf& x, size_t n, float cap) override { mref::softcap(x.as<float>(), n, cap); }
    void copy_f32(const Buf& src, size_t so, const Buf& dst, size_t dof, size_t n) override {
        std::memmove(dst.as<uint8_t>() + dof, src.as<uint8_t>() + so, n * 4);
    }
    int argmax(const Buf& x, size_t n) override { return mref::argmax(x.as<float>(), (int) n); }
};

// ---------------------------------------------------------------- the model

struct LayerW {
    // block-quantized projections: byte addresses in the mapped GGUF (Metal wraps the mapping)
    const uint8_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wr = nullptr, *wgate = nullptr, *wo = nullptr;
    int tyq = 0, tyk = 0, tyv = 0, tyr = 0, tygate = 0, tywo = 0;
    // the experts (whole layer tensors; the byte offsets are int64 tables, the port plan's MoeArgs way)
    const uint8_t *gu = nullptr, *dn = nullptr;
    size_t gu_per = 0, dn_per = 0, gu_rb = 0;   // an expert's gate_up / down bytes; one gate_up row's bytes
    int tygu = 0, tydn = 0;
    Buf gu_scale, dn_scale;                     // [E], ones when the tensor carries no .scale
    // small F32 weights (buffers through Ops::alloc so Metal can see them): norm, clip, bias, conv, loop
    Buf attn_norm, q_in_norm, k_in_norm, v_in_norm, ffn_norm;
    Buf q_clip, r_clip, rel_proj, res_score, ffn_res_score;
    Buf sc_k, sc_v, sc_attn, sc_mlp;            // [C'][4], residual + scale folded at load
    Buf sc_k_dyn, sc_v_dyn;                     // F16 [KV*4][C] (full layers)
    Buf sink16;                                 // F16 [H][C]
    Buf router16;                               // F16 [E][C]
    Buf probs_b;                                // [E]
    Buf lp_down[4], lp_forget[4], lp_gain[4], lp_query;   // core layers only
    int n_res_q = 0;
    bool sliding = false;
};

struct VisitSt {
    int l = 0, pass = 0, cap = 0;
    Buf kc, vc;               // [cap][KV][D] F16
    Buf h_k, h_v, h_attn, h_mlp;   // [3][row] F32
};

class Engine {
public:
    // ctx: the --max-context (full layers' cache rows; sliding: window + margin)
    bool load(gguf::File& f, const Ik2Config& c, int ctx, Ops& ops, std::string& err);
    // the resident path one token at a time: ids as the prompt, then n greedy tokens (logits optionally read back)
    struct Out { std::vector<int> tokens; std::vector<float> last_logits; };
    Out generate(const std::vector<int>& ids, int n, bool want_logits);
    // the same with a call per greedy token: cb(step, token, logits (null unless want_logits), rows)
    template <class Cb> void generate_cb(const std::vector<int>& ids, int n, Cb&& cb, bool want_logits) {
        int pos = 0;
        for (int id : ids) token(id, pos++);
        for (int i = 0; i < n; ++i) {
            const int next = head();
            cb(i, next, want_logits ? logits_.as<float>() : nullptr, c_.n_rows);
            if (i + 1 < n) token(next, pos++);
        }
    }
    const Ik2Config& config() const { return c_; }

    Engine() = default;

private:
    void token(int id, int pos);
    int head();

    Ik2Config c_;
    Ops* ops_ = nullptr;
    int ctx_ = 0;
    // mapped GGUF (the File stays open while the Engine lives)
    std::shared_ptr<gguf::File> file_;
    const uint8_t *embd_ = nullptr, *outw_ = nullptr;
    int tyembd_ = 0, tyoutw_ = 0;
    std::vector<LayerW> L_;
    std::vector<VisitSt> V_;
    Buf embd_norm_, out_norm_, out_res_score_, lp_query_all_;
    // work buffers
    Buf h_, tmp_, tmp2_, xq_, xk_, xv_, q_, kk_, kk2_, vv_, vv2_, rr_, gate_, dyn_, o_, r_, sink_, bias_;
    Buf lp_in_, lp_g_, lp_pre_, lp_bank_, lp_msg_all_, blocks_;
    Buf y32_, h16_, logits_, top_, wgt_, wt_, sgu_;
    int HD_ = 0, KD_ = 0, HR_ = 0, n_bank_max_ = 0;
};

// the folded conv weights: conv_w / dyn_host (ik2_main.cu:12184) for the rewrite layout
inline std::vector<float> fold_conv(const std::vector<float>& w, size_t Cc, bool rw, bool dynamic) {
    std::vector<float> t = w;
    if (rw) {
        const float sc = 1.0f / std::sqrt((float) ((dynamic ? 2 : 1) * 4 + 1));
        for (size_t i = 0; i < Cc; ++i) {
            for (int j = 0; j < 4; ++j) t[i * 4 + j] *= sc;
            t[i * 4 + 3] += sc;
        }
    }
    return t;
}

inline Buf put_f32(Ops& ops, const std::vector<float>& v) {
    Buf b = ops.alloc(v.size() * 4);
    if (!v.empty()) std::memcpy(b.p, v.data(), v.size() * 4);
    return b;
}
inline Buf put_f16(Ops& ops, const std::vector<float>& v) {
    Buf b = ops.alloc(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) b.as<uint16_t>()[i] = mref::f2h(v[i]);
    return b;
}

// a whole F32 tensor from the mapping (a small weight, host vector)
inline std::vector<float> host_f32(const gguf::File& f, const std::string& name, size_t n, std::string& err,
                                   bool opt = false) {
    const gguf::Tensor* ti = f.info(name);
    if (!ti) {
        if (opt) return {};
        err = "no tensor " + name;
        return {};
    }
    if (ti->type != gguf::kF32 || ti->elements() != n) {
        err = "tensor " + name + ": not " + std::to_string(n) + " F32";
        return {};
    }
    std::vector<float> v(n);
    std::memcpy(v.data(), f.data_of(*ti), n * 4);
    return v;
}

// block-quantized tensor bytes in the mapping
inline const uint8_t* map_tensor(const gguf::File& f, const std::string& name, int& type, std::string& err,
                                 bool opt = false) {
    const gguf::Tensor* ti = f.info(name);
    if (!ti) {
        if (opt) return nullptr;
        err = "no tensor " + name;
        return nullptr;
    }
    type = ti->type;
    return f.data_of(*ti);
}

inline bool Engine::load(gguf::File& f, const Ik2Config& c, int ctx, Ops& ops, std::string& err) {
    c_ = c, ops_ = &ops, ctx_ = ctx;
    const size_t C = (size_t) c.C, HD = (size_t) c.H * c.D, KD = (size_t) c.KV * c.D, HR = (size_t) c.H * c.d_rel;
    HD_ = (int) HD;
    KD_ = (int) KD;
    HR_ = (int) HR;
    // the layout: the rewrite's fused gate_up + its names (the engine reads only that one, the first target's file)
    const bool rw = f.info("blk.0.ffn_gate_up_exps.weight") != nullptr;
    if (!rw) { err = "this engine reads the llama.cpp-master (GGUF_shard_rewrite) layout only"; return false; }
    auto nm = [](const char* old) -> std::string { return old; };   // (the rewrite's names are the table's values)
    embd_ = map_tensor(f, "token_embd.weight", tyembd_, err);
    if (!embd_) return false;
    outw_ = map_tensor(f, "output.weight", tyoutw_, err);
    if (!outw_) return false;
    {
        const gguf::Tensor* ti = f.info("output.weight");
        c_.n_rows = (int) (ti->elements() / C);
    }
    if (mref::row_bytes(tyembd_, (int) C) == 0 || mref::row_bytes(tyoutw_, (int) C) == 0) {
        err = "token_embd / output: not a decoded type";
        return false;
    }
    auto f32 = [&](const std::string& n, size_t n_els, bool opt = false) {
        return host_f32(f, n, n_els, err, opt);
    };
    embd_norm_ = put_f32(ops, f32("token_embd_norm.weight", C));
    if (!err.empty()) return false;
    out_norm_ = put_f32(ops, f32("output_norm.weight", C));
    out_res_score_ = put_f32(ops, f32("output_res_query.weight", C));
    if (!err.empty()) return false;
    const int n_core = c.core1 - c.core0;
    std::vector<float> lp_all;
    L_.resize((size_t) c.n_layer);
    for (int l = 0; l < c.n_layer; ++l) {
        LayerW& Ly = L_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        Ly.sliding = c.sliding[(size_t) l] != 0;
        Ly.wq = map_tensor(f, b + "attn_q.weight", Ly.tyq, err);
        Ly.wk = map_tensor(f, b + "attn_k.weight", Ly.tyk, err);
        Ly.wv = map_tensor(f, b + "attn_v.weight", Ly.tyv, err);
        Ly.wr = map_tensor(f, b + nm("attn_rel.weight"), Ly.tyr, err);
        Ly.wgate = map_tensor(f, b + "attn_gate.weight", Ly.tygate, err);
        Ly.wo = map_tensor(f, b + "attn_output.weight", Ly.tywo, err);
        if (!err.empty()) return false;
        Ly.sink16 = put_f16(ops, f32(b + "attn_sink_proj.weight", (size_t) c.H * C));
        Ly.q_clip = put_f32(ops, f32(b + "attn_q_clip.weight", HD));
        Ly.r_clip = put_f32(ops, f32(b + "attn_rel_clip.weight", HR));
        const int ext = Ly.sliding ? c.extent_swa : c.extent;
        Ly.rel_proj = put_f32(ops, f32(b + "attn_rel_bias.weight", (size_t) ext * c.d_rel));
        Ly.ffn_res_score = put_f32(ops, f32(b + "ffn_res_query.weight", C));
        if (l > 0) {
            const gguf::Tensor* ti = f.info(b + "attn_res_query.weight");
            if (!ti) { err = "no " + b + "attn_res_query.weight"; return false; }
            Ly.n_res_q = (int) (ti->elements() / C);
            if (Ly.n_res_q < 1 || Ly.n_res_q > 3) { err = "attn_res_query rows"; return false; }
            Ly.res_score = put_f32(ops, f32(b + "attn_res_query.weight", (size_t) Ly.n_res_q * C));
        }
        if (Ly.sliding) {
            Ly.attn_norm = put_f32(ops, f32(b + "attn_norm.weight", C));
        } else {
            Ly.q_in_norm = put_f32(ops, f32(b + "attn_q_inp_norm.weight", C));
            Ly.k_in_norm = put_f32(ops, f32(b + "attn_k_inp_norm.weight", C));
            Ly.v_in_norm = put_f32(ops, f32(b + "attn_v_inp_norm.weight", C));
        }
        Ly.ffn_norm = put_f32(ops, f32(b + "ffn_norm.weight", C));
        if (!err.empty()) return false;
        Ly.sc_k = put_f32(ops, fold_conv(f32(b + "attn_k_conv.weight", KD * 4), KD, true, !Ly.sliding));
        Ly.sc_v = put_f32(ops, fold_conv(f32(b + "attn_v_conv.weight", KD * 4), KD, true, !Ly.sliding));
        Ly.sc_attn = put_f32(ops, fold_conv(f32(b + "attn_post_conv.weight", C * 4), C, true, false));
        Ly.sc_mlp = put_f32(ops, fold_conv(f32(b + "ffn_post_conv.weight", C * 4), C, true, false));
        if (!Ly.sliding) {
            auto kd = f32(b + "attn_k_conv_proj.weight", (size_t) c.KV * 4 * C);
            auto vd = f32(b + "attn_v_conv_proj.weight", (size_t) c.KV * 4 * C);
            if (err.empty() && rw)
                for (auto* w : {&kd, &vd}) for (auto& x : *w) x *= 1.0f / std::sqrt(9.0f);
            Ly.sc_k_dyn = put_f16(ops, kd);
            Ly.sc_v_dyn = put_f16(ops, vd);
        }
        Ly.router16 = put_f16(ops, f32(b + "ffn_gate_inp.weight", (size_t) c.E * C));
        Ly.probs_b = put_f32(ops, f32(b + "exp_probs_b.bias", (size_t) c.E));
        if (!err.empty()) return false;
        // the experts: gate_up [E][2F][C] (gate's rows first) and down [E][C][F], per-expert .scale
        {
            const gguf::Tensor* ti = f.info(b + "ffn_gate_up_exps.weight");
            if (!ti) { err = "no " + b + "ffn_gate_up_exps.weight"; return false; }
            if (ti->elements() != (uint64_t) c.E * 2 * c.F * C) { err = b + "ffn_gate_up_exps: shape"; return false; }
            Ly.tygu = ti->type;
            Ly.gu = f.data_of(*ti);
            Ly.gu_per = (size_t) f.info(b + "ffn_gate_up_exps.weight")->bytes / (size_t) c.E;
            Ly.gu_rb = mref::row_bytes(Ly.tygu, (int) C);
            if (Ly.gu_rb == 0) { err = b + "ffn_gate_up_exps: type not decoded"; return false; }
            std::vector<float> gs = f32(b + "ffn_gate_up_exps.scale", (size_t) c.E, true);
            if (!err.empty()) return false;
            if (gs.empty() && Ly.tygu == gguf::kNVFP4) { err = b + "ffn_gate_up_exps: NVFP4 without .scale"; return false; }
            if (gs.empty()) gs.assign((size_t) c.E, 1.0f);
            Ly.gu_scale = put_f32(ops, gs);
            const gguf::Tensor* td = f.info(b + "ffn_down_exps.weight");
            if (!td) { err = "no " + b + "ffn_down_exps.weight"; return false; }
            if (td->elements() != (uint64_t) c.E * C * c.F) { err = b + "ffn_down_exps: shape"; return false; }
            Ly.tydn = td->type;
            Ly.dn = f.data_of(*td);
            Ly.dn_per = (size_t) td->bytes / (size_t) c.E;
            if (mref::row_bytes(Ly.tydn, (int) c.F) == 0) { err = b + "ffn_down_exps: type not decoded"; return false; }
            std::vector<float> ds = f32(b + "ffn_down_exps.scale", (size_t) c.E, true);
            if (!err.empty()) return false;
            if (ds.empty() && Ly.tydn == gguf::kNVFP4) { err = b + "ffn_down_exps: NVFP4 without .scale"; return false; }
            if (ds.empty()) ds.assign((size_t) c.E, 1.0f);
            Ly.dn_scale = put_f32(ops, ds);
        }
        if (c.n_pass > 1 && l >= c.core0 && l < c.core1) {   // the loop gates and queries (master's *_ctrl_ names)
            static const char* mod[4] = {"q", "k", "v", "ffn"};
            for (int m = 0; m < 4; ++m) {
                const std::string p = b + "loop_" + mod[m] + "_ctrl_";
                Ly.lp_down[m] = put_f32(ops, f32(p + "down.weight", (size_t) c.rank * 2 * C));
                for (int fg = 0; fg < 2; ++fg) {   // the file's [C][rank] by rank -> [rank][C] (ik2_main.cu:12368)
                    auto w = f32(p + (fg ? "gain.weight" : "forget.weight"), C * (size_t) c.rank);
                    std::vector<float> t(w.size());
                    for (size_t ch = 0; ch < C; ++ch)
                        for (int r = 0; r < c.rank; ++r) t[(size_t) r * C + ch] = w[ch * c.rank + r];
                    (fg ? Ly.lp_gain[m] : Ly.lp_forget[m]) = put_f32(ops, t);
                }
            }
            if (!err.empty()) return false;
            std::vector<float> q = f32(b + "loop_msg_query.weight", 4 * C);
            if (!err.empty()) return false;
            Ly.lp_query = put_f32(ops, q);
            lp_all.insert(lp_all.end(), q.begin(), q.end());
        }
    }
    lp_query_all_ = put_f32(ops, lp_all);
    // the visits: their caches and conv histories
    V_.resize((size_t) c.n_visit);
    n_bank_max_ = c.n_layer / c.block + 2;
    for (int v = 0; v < c.n_visit; ++v) {
        VisitSt& Vi = V_[(size_t) v];
        if (c.n_pass == 1 || v < c.core0) Vi.l = v;
        else if (v < c.core0 + c.n_pass * n_core) Vi.l = c.core0 + (v - c.core0) % n_core, Vi.pass = (v - c.core0) / n_core;
        else Vi.l = v - (c.n_pass - 1) * n_core;
        const bool sl = c.sliding[(size_t) Vi.l] != 0;
        Vi.cap = sl ? std::min(ctx, c.window + 16) : ctx;
        Vi.kc = ops.alloc((size_t) Vi.cap * KD * 2);
        Vi.vc = ops.alloc((size_t) Vi.cap * KD * 2);
        Vi.h_k = ops.alloc(3 * KD * 4);
        Vi.h_v = ops.alloc(3 * KD * 4);
        Vi.h_attn = ops.alloc(3 * C * 4);
        Vi.h_mlp = ops.alloc(3 * C * 4);
    }
    // the work buffers
    h_ = ops.alloc(C * 4);
    tmp_ = ops.alloc(C * 4);
    tmp2_ = ops.alloc(C * 4);
    xq_ = ops.alloc(C * 4);
    xk_ = ops.alloc(C * 4);
    xv_ = ops.alloc(C * 4);
    q_ = ops.alloc(HD * 4);
    kk_ = ops.alloc(KD * 4);
    kk2_ = ops.alloc(KD * 4);
    vv_ = ops.alloc(KD * 4);
    vv2_ = ops.alloc(KD * 4);
    rr_ = ops.alloc(HR * 4);
    gate_ = ops.alloc(HD * 4);
    dyn_ = ops.alloc(2 * (size_t) c.KV * 4 * 4);
    o_ = ops.alloc(HD * 4);
    r_ = ops.alloc(C * 4);
    sink_ = ops.alloc((size_t) c.H * 4);
    bias_ = ops.alloc((size_t) c.H * std::max(c.extent, c.extent_swa) * 4);
    lp_in_ = ops.alloc(3 * C * 4);
    lp_g_ = ops.alloc((size_t) std::max(c.rank, 1) * 4);
    lp_pre_ = ops.alloc(C * 4);
    lp_bank_ = ops.alloc((size_t) n_bank_max_ * C * 4);
    lp_msg_all_ = ops.alloc((size_t) std::max(n_core, 0) * 4 * C * 4);
    blocks_ = ops.alloc((size_t) std::max(n_bank_max_, 1) * C * 4);
    y32_ = ops.alloc((size_t) c.K * C * 4);
    h16_ = ops.alloc((size_t) c.K * c.F * 2);
    logits_ = ops.alloc((size_t) c_.n_rows * 4);
    top_ = ops.alloc((size_t) c.K * 4);
    wgt_ = ops.alloc((size_t) c.K * 4);
    wt_ = ops.alloc((size_t) c.K * 4);
    sgu_ = ops.alloc((size_t) c.K * 4);
    return true;
}

inline void Engine::token(int id, int pos) {
    Ops& ops = *ops_;
    const Ik2Config& c = c_;
    const size_t C = (size_t) c.C;
    const size_t HD = (size_t) HD_, KD = (size_t) KD_, HR = (size_t) HR_;
    const int n_core = c.core1 - c.core0;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    // the embedding row, RMS-normed
    ops.emb_row(tyembd_, Buf{nullptr, (uint8_t*) embd_, 0}, (uint64_t) id, c.C, tmp_);
    ops.rms(tmp_, embd_norm_, 1, c.C, c.eps, h_);
    int nb = 0, nb_pre = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = V_[(size_t) vis].l, pass = V_[(size_t) vis].pass;
#ifdef IK2_MENGINE_DEBUG
        fprintf(stderr, "[vis] vis=%d l=%d pass=%d nb=%d n_pass=%d core0=%d core1=%d block=%d n_layer=%d n_visit=%d\n",
                vis, l, pass, nb, c.n_pass, c.core0, c.core1, c.block, c.n_layer, c.n_visit);
#endif
        LayerW& Ly = L_[(size_t) l];
        VisitSt& Vi = V_[(size_t) vis];
        Buf msg = {};
        if (c.n_pass > 1 && l == c.core0) {
            if (pass == 0) {
                nb_pre = nb;
                ops.copy_f32(h_, 0, lp_pre_, 0, C);
            } else {
                int n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    ops.copy_f32(blocks_, (size_t) i * C * 4, lp_bank_, (size_t) n_bank * C * 4, C);
                ops.copy_f32(h_, 0, lp_bank_, (size_t) n_bank * C * 4, C);
                ++n_bank;
                ops.copy_f32(lp_pre_, 0, h_, 0, C);
                nb = nb_pre;
                ops.attn_res(lp_bank_, C * 4, n_bank, lp_query_all_, 4 * n_core, c.C, 1e-6f, lp_msg_all_);
            }
        }
        if (pass > 0) msg = Buf::sub(lp_msg_all_, (size_t) (l - c.core0) * 4 * C * 4);
        // the attention's inputs, normed
        const bool sep = !Ly.sliding;
        Buf x3[3] = {xq_, xk_, xv_};
        Buf nw[3];
        if (Ly.sliding) nw[0] = nw[1] = nw[2] = Ly.attn_norm;
        else nw[0] = Ly.q_in_norm, nw[1] = Ly.k_in_norm, nw[2] = Ly.v_in_norm;
        {
            // st = the block states + h: one gather stride - copy h into blocks_[nb] as the last row
            ops.copy_f32(h_, 0, blocks_, (size_t) nb * C * 4, C);
            const Buf st = blocks_;
            const int nst = nb + 1;
            if (!msg.nil()) {
                ops.attn_res(st, C * 4, nst, Ly.res_score, Ly.n_res_q, c.C, 1e-6f, lp_in_);
                for (int j = 0; j < 3; ++j) {
                    const int xi = Ly.n_res_q == 3 ? j : 0;
                    ops.loop_gate(Buf::sub(lp_in_, (size_t) xi * C * 4), Buf::sub(msg, (size_t) j * C * 4),
                                  Ly.lp_down[j], Ly.lp_forget[j], Ly.lp_gain[j], c.C, c.rank, 1e-6f, lp_g_, x3[j]);
                    ops.rms(x3[j], nw[j], 1, c.C, c.eps, x3[j]);
                }
            } else if (l > 0) {
                for (int j = 0; j < (Ly.n_res_q == 1 ? 1 : Ly.n_res_q); ++j) {
                    Buf one = Buf::sub(lp_in_, (size_t) j * C * 4);
                    ops.attn_res(st, C * 4, nst, Buf::sub(Ly.res_score, (size_t) j * C * 4), 1, c.C, 1e-6f, one);
                    ops.rms(one, nw[j], 1, c.C, c.eps, x3[j]);
                }
            } else {
                ops.rms(h_, nw[0], 1, c.C, c.eps, xq_);
                if (sep) ops.rms(h_, nw[1], 1, c.C, c.eps, xk_), ops.rms(h_, nw[2], 1, c.C, c.eps, xv_);
            }
        }
        // the projections (and the short convs on k / v: full layers with their per-token dynamic taps)
        ops.mv_blocks(Ly.tyq, Buf{nullptr, (uint8_t*) Ly.wq, 0}, (int) HD, c.C, xq_, q_);
        {
            const Buf ik = sep ? xk_ : xq_;
            ops.mv_blocks(Ly.tyk, Buf{nullptr, (uint8_t*) Ly.wk, 0}, (int) KD, c.C, ik, kk_);
            if (Ly.sliding) {
                ops.conv4(kk_, Vi.h_k, Ly.sc_k, Buf{}, c.KV, 1, (int) KD, Buf{}, kk2_);
            } else {
                ops.mv_f16(Ly.sc_k_dyn, c.KV * 4, c.C, xk_, Buf::sub(dyn_, 0));
                ops.conv4(kk_, Vi.h_k, Ly.sc_k, Buf::sub(dyn_, 0), c.KV, 1, (int) KD, Buf{}, kk2_);
            }
            const Buf iv = sep ? xv_ : xq_;
            ops.mv_blocks(Ly.tyv, Buf{nullptr, (uint8_t*) Ly.wv, 0}, (int) KD, c.C, iv, vv_);
            if (Ly.sliding) {
                ops.conv4(vv_, Vi.h_v, Ly.sc_v, Buf{}, c.KV, 1, (int) KD, Buf{}, vv2_);
            } else {
                ops.mv_f16(Ly.sc_v_dyn, c.KV * 4, c.C, xv_, Buf::sub(dyn_, (size_t) c.KV * 4 * 4));
                ops.conv4(vv_, Vi.h_v, Ly.sc_v, Buf::sub(dyn_, (size_t) c.KV * 4 * 4), c.KV, 1, (int) KD, Buf{}, vv2_);
            }
        }
        ops.mv_blocks(Ly.tyr, Buf{nullptr, (uint8_t*) Ly.wr, 0}, (int) HR, c.C, xq_, rr_);
        ops.mv_blocks(Ly.tygate, Buf{nullptr, (uint8_t*) Ly.wgate, 0}, (int) HD, c.C, xq_, gate_);
        // the clips, the token's K / V into the cache, the sink, the attention
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int ring = Ly.sliding ? Vi.cap : 0;
        ops.prep_qkv_r(xq_, q_, Ly.q_clip, kk2_, Vi.kc, vv2_, Vi.vc, rr_, Ly.r_clip, pos, c.H, c.KV, c.D, c.d_rel,
                       c.qk_clip, c.rel_clip, c.eps, !Ly.sliding, c.alpha, c.n_floor, ring, Ly.sink16, c.C, sink_);
        ops.rel_bias(rr_, Ly.rel_proj, c.H, c.d_rel, extent, bias_);
        int k0 = 0, nk = pos + 1;
        if (Ly.sliding && nk > Vi.cap) k0 = nk - Vi.cap, nk = Vi.cap;
        ops.attn_decode(q_, bias_, sink_, Vi.kc, Vi.vc, ring, c.H, c.KV, c.D, k0, nk, pos, qk_scale, extent, window, o_);
        ops.gate_mul(o_, gate_, HD);
        // the output projection with its conv and the stream; a block's first layer starts a block state
        const bool first = l % c.block == 0;
        ops.mv_blocks(Ly.tywo, Buf{nullptr, (uint8_t*) Ly.wo, 0}, (int) C, (int) HD, o_, tmp_);
        ops.conv4(tmp_, Vi.h_attn, Ly.sc_attn, Buf{}, 1, 1, (int) C, first ? Buf{} : h_, r_);
        if (first) {
            ops.copy_f32(h_, 0, blocks_, (size_t) nb * C * 4, C);
            ++nb;
        }
        // the MoE's input
#ifdef IK2_MENGINE_DEBUG
        fprintf(stderr, "[moe] vis=%d l=%d first=%d nb=%d blocks=%p off=%zu\n",
                vis, l, (int) first, nb, (void*) blocks_.as<uint8_t>(), (size_t) nb * C * 4);
#endif
        ops.copy_f32(r_, 0, blocks_, (size_t) nb * C * 4, C);
        {
            const int nst = nb + 1;
            if (!msg.nil()) {
                ops.attn_res(blocks_, C * 4, nst, Ly.ffn_res_score, 1, c.C, 1e-6f, xq_);
                ops.loop_gate(xq_, Buf::sub(msg, (size_t) 3 * C * 4), Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3],
                              c.C, c.rank, 1e-6f, lp_g_, xq_);
                ops.rms(xq_, Ly.ffn_norm, 1, c.C, c.eps, xq_);
            } else {
                ops.attn_res(blocks_, C * 4, nst, Ly.ffn_res_score, 1, c.C, 1e-6f, tmp2_);
                ops.rms(tmp2_, Ly.ffn_norm, 1, c.C, c.eps, xq_);
            }
        }
        // the router, the picked experts, the combine (Metal: the picks never leave the GPU)
        ops.mv_f16(Ly.router16, c.E, c.C, xq_, tmp_);
        MoeArgs ma;
        ma.logits = tmp_, ma.probs_b = Ly.probs_b, ma.gu_scale = Ly.gu_scale, ma.dn_scale = Ly.dn_scale;
        ma.gu = Ly.gu, ma.dn = Ly.dn, ma.gu_per = Ly.gu_per, ma.dn_per = Ly.dn_per, ma.gu_rb = Ly.gu_rb;
        ma.tygu = Ly.tygu, ma.tydn = Ly.tydn, ma.E = c.E, ma.K = c.K, ma.C = c.C, ma.F = c.F;
        ma.route_scale = c.route_scale, ma.gcap = c.gate_cap, ma.ucap = c.up_cap;
        ma.x = xq_, ma.top = top_, ma.wgt = wgt_, ma.wt = wt_, ma.sgu = sgu_, ma.h16 = h16_, ma.y32 = y32_;
        ma.hist = Vi.h_mlp, ma.conv_w = Ly.sc_mlp, ma.res = r_, ma.out = h_;
        ops.moe(ma);
    }
}

inline int Engine::head() {
    Ops& ops = *ops_;
    const Ik2Config& c = c_;
    const size_t C = (size_t) c.C;
    int nb = c.n_layer / c.block;
    ops.copy_f32(h_, 0, blocks_, (size_t) nb * C * 4, C);
    ops.attn_res(blocks_, C * 4, nb + 1, out_res_score_, 1, c.C, 1e-6f, tmp_);
    ops.rms(tmp_, out_norm_, 1, c.C, c.eps, xq_);
    ops.mv_blocks(tyoutw_, Buf{nullptr, (uint8_t*) outw_, 0}, c_.n_rows, c.C, xq_, logits_);
    ops.softcap(logits_, (size_t) c_.n_rows, c.logit_cap);
    ops.sync();
    return ops.argmax(logits_, (size_t) c_.n_rows);
}

inline Engine::Out Engine::generate(const std::vector<int>& ids, int n, bool want_logits) {
    Out out;
    int pos = 0;
    for (int id : ids) token(id, pos++);
    for (int i = 0; i < n; ++i) {
        const int next = head();
        out.tokens.push_back(next);
        token(next, pos++);
    }
    if (want_logits) {
        head();
        ops_->sync();
        out.last_logits.assign(logits_.as<float>(), logits_.as<float>() + c_.n_rows);
    }
    return out;
}

}  // namespace metal
}  // namespace ik2
