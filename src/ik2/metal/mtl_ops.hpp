// src/ik2/metal/mtl_ops.hpp - the engine's op face on Metal (kernels/ik2.metal over engines/qfn/metal's mtl_rt).
//
// Every Buf the engine hands in is found by its CPU address: buffers from alloc() and the wrapped GGUF mapping are
// registered with their range, so the host's pointer arithmetic (an expert's rows, a cache slot) is a byte offset
// here.  Dispatches queue up and run as one serial command buffer at sync(): a token is one or two commits.
#pragma once

#include "ik2_metal_engine.hpp"
#include "mtl_rt.h"
#include "resource_path.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <vector>

#ifndef IK2_METAL_KERNELS_DEFAULT
#define IK2_METAL_KERNELS_DEFAULT ""
#endif

namespace ik2 {
namespace metal {

class MetalOps : public Ops {
public:
    explicit MetalOps(mtl::Context& ctx) : ctx_(ctx) {
        const int lib = ctx_.compile({kernel_path()}, "#define NO_GGML_COMMON 1\n");
        auto P = [&](const char* n) { return ctx_.pipeline(lib, n); };
        mv_blocks_ = P("ik2_mv_blocks"), mv_f16_ = P("ik2_mv_f16"), emb_ = P("ik2_emb_row"), rms_ = P("ik2_rms");
        softcap_ = P("ik2_softcap"), gate_mul_ = P("ik2_gate_mul"), copy_ = P("ik2_copy"), argmax_ = P("ik2_argmax");
        l2clip_ = P("ik2_l2clip"), kv_write_ = P("ik2_kv_write"), rel_bias_ = P("ik2_rel_bias");
        attn_split_ = P("ik2_attn_split"), attn_comb_ = P("ik2_attn_combine"), conv4_ = P("ik2_conv4");
        attn_res_ = P("ik2_attn_res"), lg_g_ = P("ik2_loop_gate_g"), lg_y_ = P("ik2_loop_gate_y");
        route_ = P("ik2_route"), gate_up_ = P("ik2_experts_gate_up"), down_ = P("ik2_experts_down");
        combine_ = P("ik2_moe_combine_conv");
        argmax_out_ = alloc(16);
        dummy_ = alloc(256);
    }
    ~MetalOps() override {
        for (auto& kv : reg_) ctx_.free(*kv.second.buf);
    }

    // where kernels/ik2.metal is: SAGUARO_IK2_METAL_KERNELS, <exe dir>/metal/ik2.metal (an install), the source tree
    static std::string kernel_path() {
        if (const char* e = std::getenv("SAGUARO_IK2_METAL_KERNELS")) return e;
        struct stat st;
        const std::string inst = strata_metal::exe_dir() + "/metal/ik2.metal";
        if (stat(inst.c_str(), &st) == 0) return inst;
        return std::string(IK2_METAL_KERNELS_DEFAULT) + "/ik2.metal";
    }

    // the GGUF mapping wrapped without a copy (max_span: the largest tensor, for the chunks past maxBufferLength)
    void wrap_mapping(const void* p, size_t bytes, size_t max_span) {
        const size_t pg = 16384, len = (bytes + pg - 1) / pg * pg;
        auto b = std::make_unique<mtl::Buffer>(ctx_.wrap(const_cast<void*>(p), len, max_span));
        add(p, len, std::move(b));
    }

    Buf alloc(size_t bytes) override {
        auto b = std::make_unique<mtl::Buffer>(ctx_.alloc(bytes ? bytes : 16));
        Buf r;
        r.p = b->as<uint8_t>();
        r.bytes = bytes;
        r.dev = b->handle;
        add(r.p, bytes ? bytes : 16, std::move(b));
        return r;
    }

    void emb_row(int ty, const Buf& embd, uint64_t row, int K, const Buf& y) override {
        struct { int K, ty; uint64_t row; } a{K, ty, row};
        go(emb_, {V(a), B(embd), B(y)}, (K + 255) / 256, 256);
    }
    void rms(const Buf& x, const Buf& w, int rows, int D, float eps, const Buf& y) override {
        struct { int D; float eps; int has_w; } a{D, eps, w.nil() ? 0 : 1};
        go(rms_, {V(a), B(x), B(w.nil() ? dummy_ : w), B(y)}, rows, 256);
    }
    void mv_blocks(int ty, const Buf& W, int N, int K, const Buf& x, const Buf& y) override {
        struct { int N, K, ty; } a{N, K, ty};
        go(mv_blocks_, {V(a), B(W), B(x), B(y)}, (N + 7) / 8, 256);
    }
    void mv_f16(const Buf& W, int N, int K, const Buf& x, const Buf& y) override {
        struct { int N, K, ty; } a{N, K, 0};
        go(mv_f16_, {V(a), B(W), B(x), B(y)}, (N + 7) / 8, 256);
    }
    void attn_res(const Buf& st, size_t st_stride, int n, const Buf& q, int nq, int C, float eps, const Buf& out) override {
        if (n > 16) die("attn_res: more than 16 states");
        struct { int n, C, st_stride; float eps; } a{n, C, (int) (st_stride / 4), eps};
        go(attn_res_, {V(a), B(st), B(q), B(out)}, nq, 256);
    }
    void loop_gate(const Buf& x, const Buf& m, const Buf& D, const Buf& F, const Buf& G, int C, int R, float eps,
                   const Buf& g_scratch, const Buf& y) override {
        struct { int C, R; float eps; } a{C, R, eps};
        go(lg_g_, {V(a), B(x), B(m), B(D), B(g_scratch)}, 1, 256);
        go(lg_y_, {V(a), B(x), B(m), B(F), B(G), B(g_scratch), B(y)}, (C + 255) / 256, 256);
    }
    void rel_bias(const Buf& r, const Buf& proj, int H, int d_rel, int extent, const Buf& bias) override {
        struct { int H, d_rel, extent; } a{H, d_rel, extent};
        go(rel_bias_, {V(a), B(r), B(proj), B(bias)}, (H * extent + 255) / 256, 256);
    }
    void prep_qkv_r(const Buf& x, const Buf& q, const Buf& q_clip, const Buf& k_in, const Buf& kc, const Buf& v_in,
                    const Buf& vc, const Buf& r, const Buf& r_clip, int pos, int H, int KV, int D, int d_rel,
                    float qk_clip, float rel_clip, float eps, bool log_scale, float alpha, float n_floor, int kv_cap,
                    const Buf& sink_w, int sink_k, const Buf& sink_y) override {
        const float tau =
            log_scale ? 1.0f + alpha * std::log(std::fmax(1.0f, ((float) pos + 1.0f) / n_floor)) : 1.0f;
        struct ClipA { int G, D; float th, tau; int has_sc; };
        const ClipA aq{H, D, qk_clip, tau, q_clip.nil() ? 0 : 1};
        go(l2clip_, {V(aq), B(q), B(q_clip.nil() ? dummy_ : q_clip)}, (H + 7) / 8, 256);
        if (!sink_w.nil()) mv_f16(sink_w, H, sink_k, x, sink_y);
        const ClipA ar{H, d_rel, rel_clip, tau, r_clip.nil() ? 0 : 1};
        go(l2clip_, {V(ar), B(r), B(r_clip.nil() ? dummy_ : r_clip)}, (H + 7) / 8, 256);
        struct { int KV, D, slot; float th, eps; } ak{KV, D, kv_cap > 0 ? pos % kv_cap : pos, qk_clip, eps};
        if (KV > 32) die("kv_write: more than 32 K/V heads");
        go(kv_write_, {V(ak), B(k_in), B(v_in), B(kc), B(vc)}, 1, (uint32_t) KV * 32);
    }
    void attn_decode(const Buf& q, const Buf& bias, const Buf& sink, const Buf& kc, const Buf& vc, int kv_cap, int H,
                     int Hkv, int D, int k0, int nk, int qpos, float qk_scale, int extent, int window,
                     const Buf& out) override {
        if (D > 128 || D % 4) die("attn_decode: the head width must be a multiple of 4, at most 128");
        const int chunk = std::max(64, (nk + kMaxSplit - 1) / kMaxSplit), nsplit = (nk + chunk - 1) / chunk;
        if (part_.nil() || part_.bytes < (size_t) H * kMaxSplit * (D + 2) * 4)
            part_ = alloc((size_t) H * kMaxSplit * (D + 2) * 4);
        struct { int H, Hkv, D, k0, nk, qpos, kv_cap, extent, window, chunk, nsplit; float qk_scale; } a{
            H, Hkv, D, k0, nk, qpos, kv_cap, extent, window, chunk, nsplit, qk_scale};
        go(attn_split_, {V(a), B(q), B(bias), B(kc), B(vc), B(part_)}, (uint32_t) H, 128, (uint32_t) nsplit);
        go(attn_comb_, {V(a), B(part_), B(sink), B(out)}, (uint32_t) H, (uint32_t) D);
    }
    void gate_mul(const Buf& o, const Buf& g, size_t n) override {
        struct { uint32_t n; float cap; } a{(uint32_t) n, 0};
        go(gate_mul_, {V(a), B(o), B(g)}, (uint32_t) ((n + 255) / 256), 256);
    }
    void conv4(const Buf& x, const Buf& hist, const Buf& w, const Buf& dyn, int heads, int T, int C, const Buf& res,
               const Buf& y) override {
        struct { int C, T, heads, has_dyn, has_res; } a{C, T, heads, dyn.nil() ? 0 : 1, res.nil() ? 0 : 1};
        go(conv4_, {V(a), B(x), B(hist), B(w), B(dyn.nil() ? dummy_ : dyn), B(res.nil() ? dummy_ : res), B(y)},
           (C + 255) / 256, 256);
    }
    void route(const Buf& logits, const Buf& bias, int E, int K, float scale, const Buf& top, const Buf& w) override {
        // (the standalone route: the scales are ones; the MoE path folds the tensors' in)
        if (ones_.nil() || ones_.bytes < (size_t) E * 4) {
            ones_ = alloc((size_t) E * 4);
            for (int e = 0; e < E; ++e) ones_.as<float>()[e] = 1.0f;
            scratch_k_ = alloc(64 * 4 * 2);
        }
        route_impl(logits, bias, ones_, ones_, E, K, scale, top, w, scratch_k_, Buf::sub(scratch_k_, 256));
    }
    void experts_gate_up_swiglu(const Buf& gate, const Buf& up, int tyg, int tyu, const Buf& x, int C, int F, float sg,
                                float su, float gcap, float ucap, const Buf& h16) override {
        // (one expert at the given rows: the parity tests' entry; the engine's path is moe())
        (void) up, (void) tyu, (void) su;
        Buf top = small_i(0), s = small_f(sg);
        struct { int C, F, ty; uint64_t per, rb; float gcap, ucap; } a{C, F, tyg, 0, mref::row_bytes(tyg, C), gcap, ucap};
        go(gate_up_, {V(a), B(gate), B(top), B(s), B(x), B(h16)}, (uint32_t) (F + 7) / 8, 256, 1);
    }
    void experts_down(const Buf& down, int ty, const Buf& h16, int C, int F, const Buf& y) override {
        Buf top = small_i(0);
        struct { int C, F, ty; uint64_t per, rb; float gcap, ucap; } a{C, F, ty, 0, mref::row_bytes(ty, F), 0, 0};
        go(down_, {V(a), B(down), B(top), B(h16), B(y)}, (uint32_t) (C + 7) / 8, 256, 1);
    }
    void moe_combine_conv(const Buf& y, const PerSlot& sel, int K, int C, const Buf& hist, const Buf& w, const Buf& res,
                          const Buf& out) override {
        Buf wt = alloc_tmp((size_t) K * 4);
        Buf yy = alloc_tmp((size_t) K * C * 4);
        // (the slots in sel.inv order, as the ref reads them)
        for (int k = 0; k < K; ++k) {
            wt.as<float>()[k] = sel.wt[k];
            copy_f32(y, (size_t) sel.inv[k] * C * 4, yy, (size_t) k * C * 4, (size_t) C);
        }
        combine(yy, wt, K, C, hist, w, res, out);
    }
    void softcap(const Buf& x, size_t n, float cap) override {
        struct { uint32_t n; float cap; } a{(uint32_t) n, cap};
        go(softcap_, {V(a), B(x)}, (uint32_t) ((n + 255) / 256), 256);
    }
    void copy_f32(const Buf& src, size_t so, const Buf& dst, size_t dof, size_t n) override {
        struct { uint32_t n; float cap; } a{(uint32_t) n, 0};
        go(copy_, {V(a), B(Buf::sub(src, so)), B(Buf::sub(dst, dof))}, (uint32_t) ((n + 255) / 256), 256);
    }
    int argmax(const Buf& x, size_t n) override {
        struct { uint32_t n; float cap; } a{(uint32_t) n, 0};
        go(argmax_, {V(a), B(x), B(argmax_out_)}, 1, 1024);
        sync();
        return argmax_out_.as<int>()[0];
    }
    void sync() override {
        if (q_.empty()) return;
        gpu_s_ += ctx_.run(q_, 1, false, false);
        q_.clear();
        tmp_used_ = 0;
    }
    void moe(const MoeArgs& m) override {
        static const bool host = std::getenv("SAGUARO_IK2_METAL_HOST_MOE") != nullptr;   // (debug: the picks via the host)
        if (host) return Ops::moe(m);
        route_impl(m.logits, m.probs_b, m.gu_scale, m.dn_scale, m.E, m.K, m.route_scale, m.top, m.wgt, m.wt, m.sgu);
        struct { int C, F, ty; uint64_t per, rb; float gcap, ucap; } ag{m.C, m.F, m.tygu, m.gu_per, m.gu_rb, m.gcap, m.ucap};
        go(gate_up_, {V(ag), B(Buf{nullptr, (uint8_t*) m.gu, 0}), B(m.top), B(m.sgu), B(m.x), B(m.h16)},
           (uint32_t) (m.F + 7) / 8, 256, (uint32_t) m.K);
        struct { int C, F, ty; uint64_t per, rb; float gcap, ucap; } ad{m.C, m.F, m.tydn, m.dn_per,
                                                                       mref::row_bytes(m.tydn, m.F), 0, 0};
        go(down_, {V(ad), B(Buf{nullptr, (uint8_t*) m.dn, 0}), B(m.top), B(m.h16), B(m.y32)},
           (uint32_t) (m.C + 7) / 8, 256, (uint32_t) m.K);
        combine(m.y32, m.wt, m.K, m.C, m.hist, m.conv_w, m.res, m.out);
    }

    double gpu_seconds() const { return gpu_s_; }

private:
    static constexpr int kMaxSplit = 32;
    struct Entry { size_t bytes; std::unique_ptr<mtl::Buffer> buf; };

    void add(const void* p, size_t bytes, std::unique_ptr<mtl::Buffer> b) {
        reg_[(uintptr_t) p] = Entry{bytes, std::move(b)};
    }
    [[noreturn]] static void die(const char* m) {
        std::fprintf(stderr, "ik2-metal: %s\n", m);
        std::exit(6);
    }
    // a Buf's registered buffer and the offset of its address in it
    mtl::Arg B(const Buf& b) {
        auto it = reg_.upper_bound((uintptr_t) b.p);
        if (it == reg_.begin()) die("a buffer outside every registered range");
        --it;
        const size_t off = (uintptr_t) b.p - it->first;
        if (off >= it->second.bytes) die("a buffer past its registered range");
        return mtl::Arg::B(*it->second.buf, off);
    }
    template <class T> static mtl::Arg V(const T& v) { return mtl::Arg::V(v); }
    void go(const mtl::Pipeline& p, std::vector<mtl::Arg> args, uint32_t gx, uint32_t tx, uint32_t gy = 1) {
        mtl::Dispatch d;
        d.p = &p;
        d.args = std::move(args);
        d.grid[0] = gx, d.grid[1] = gy;
        d.tg[0] = tx;
        mtl::require_fit(d, p.name.c_str());
        q_.push_back(std::move(d));
    }
    void route_impl(const Buf& logits, const Buf& bias, const Buf& gs, const Buf& ds, int E, int K, float scale,
                    const Buf& top, const Buf& w, const Buf& wt, const Buf& sgu) {
        if (E > 256 || K > 64) die("route: more than 256 experts or 64 picks");
        struct { int E, K; float scale; } a{E, K, scale};
        go(route_, {V(a), B(logits), B(bias), B(gs), B(ds), B(top), B(w), B(wt), B(sgu)}, 1, 32);
    }
    void combine(const Buf& y, const Buf& wt, int K, int C, const Buf& hist, const Buf& w, const Buf& res, const Buf& out) {
        struct { int K, C, has_res; } a{K, C, res.nil() ? 0 : 1};
        go(combine_, {V(a), B(y), B(wt), B(hist), B(w), B(res.nil() ? dummy_ : res), B(out)}, (C + 255) / 256, 256);
    }
    // small host-written buffers for the single-expert test entries (live until the next sync)
    Buf alloc_tmp(size_t bytes) {
        if (tmp_.nil()) tmp_ = alloc(1 << 22);
        bytes = (bytes + 255) / 256 * 256;
        if (tmp_used_ + bytes > tmp_.bytes) die("tmp arena full");
        Buf r = Buf::sub(tmp_, tmp_used_);
        r.bytes = bytes;
        tmp_used_ += bytes;
        return r;
    }
    Buf small_i(int v) { Buf b = alloc_tmp(4); b.as<int>()[0] = v; return b; }
    Buf small_f(float v) { Buf b = alloc_tmp(4); b.as<float>()[0] = v; return b; }

    mtl::Context& ctx_;
    std::map<uintptr_t, Entry> reg_;
    std::vector<mtl::Dispatch> q_;
    mtl::Pipeline mv_blocks_, mv_f16_, emb_, rms_, softcap_, gate_mul_, copy_, argmax_, l2clip_, kv_write_, rel_bias_;
    mtl::Pipeline attn_split_, attn_comb_, conv4_, attn_res_, lg_g_, lg_y_, route_, gate_up_, down_, combine_;
    Buf argmax_out_, dummy_, part_, ones_, scratch_k_, tmp_;
    size_t tmp_used_ = 0;
    double gpu_s_ = 0;
};

}  // namespace metal
}  // namespace ik2
