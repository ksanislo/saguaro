// models/glimmer/glm_model.cpp - the Muse Glimmer family's Model (glm_model.hpp has the contract).
//
// The walk, per ref.py's forward() (tools/glimmer, transcribed from llama.cpp 3cf03257's muse-glimmer.cpp),
// over M slots at once (a decode step's rows x cells, or a read's sub-batch):
//
//   x   = embd_norm(token)                         the embedding row (host) + the weightless RMS-norm
//   cur = rms_norm(x, attn_norm[0])
//   per layer il:
//         [x is the tap of target layer il]        copied into the step's taps for the drafter
//         q, gate, k, v = projections(cur)         qkv_gate (q8_1 path) or four gemv (f32 path)
//         gated = glm_attn_decode_step(...)        QK-norm -> RoPE (local) -> append -> split-K -> gate
//         y   = o_proj(gated)
//         res, pre = sandwich(y, x, post_attn_norm, ffn_norm)
//         act = swiglu(ffn_gate(pre), ffn_up(pre));  down = ffn_down(act)
//         x, cur = sandwich(down, res, post_ffw_norm, attn_norm[il + 1] | output_norm)
//   logits = head(cur)                             the scale + tanh softcap in the head's epilogue
//
// Every slot carries its own position and its own conversation's stores (built from the SeqView's parts
// per layer, the global store's depth = the slot's position), so the cells of one row are causal among
// themselves and rows never meet (SCHED-1).
#include "glm_model.hpp"

#include "glm_mem.hpp"
#include "glm_spec.hpp"

#include "glimmer/kernels/dflash2.hpp"
#include "glimmer/kernels/glm_attn.hpp"
#include "glimmer/kernels/glm_store.hpp"
#include "glimmer/kernels/head.hpp"
#include "glimmer/loader/gguf_loader.hpp"
#include "maya/kernels/glimmer_linear.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace saguaro::model::glimmer {

namespace gk = ::glimmer::kernels;
namespace gl = ::glimmer::loader;
namespace gm = ::glimmer::model;
namespace mk = maya::kernels;
namespace sm = saguaro::model;

namespace {

constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
// A read's sub-batch: the ring's slack (capacity - window = 16), so one layer call's appends never
// overwrite a position its own rows still read.
constexpr int64_t kReadSub = 16;

struct LayerW {
    const float *attn_norm = nullptr, *post_attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr,
                *ffn_norm = nullptr, *post_ffw_norm = nullptr;
    const void *w_q = nullptr, *w_k = nullptr, *w_v = nullptr, *w_gate = nullptr, *w_o = nullptr,
               *w_up = nullptr, *w_gg = nullptr, *w_down = nullptr;
    int type_qkvg = 0, type_o = 0, type_up = 0, type_gg = 0, type_down = 0;
};

sm::Status fail(const std::string& m) { return sm::Status::fail("glimmer: " + m); }

size_t tensor_bytes(const maya::TensorInfo& t) {
    int elems = 0, bytes = 0;
    if (!maya::block_geometry(t.type, elems, bytes) || elems <= 0)
        throw std::runtime_error(t.name + ": ggml type " + std::to_string(t.type) + " has no block geometry");
    return (size_t) (t.elements() / (uint64_t) elems) * (size_t) bytes;
}

// A growable device buffer (host memory on the CPU backend).
struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    void ensure(size_t want) {
        if (want <= bytes) return;
        gm::dev_free(p);
        p = nullptr;
        bytes = 0;
        p = gm::dev_alloc(want);
        bytes = want;
    }
    ~DevBuf() { gm::dev_free(p); }
    float* f() const { return (float*) p; }
};

}  // namespace

// ---- the drafter (ARCH 8's model-provided drafter over GL0.7's Dflash2) --------------------------------

class GlimmerDrafter final : public sm::spec::ModelDrafter {
public:
    gk::Dflash2* d = nullptr;
    gk::DFlash2Head head;   // the target's head; win set per call
    int64_t E = 0;
    DevBuf fn, win, drafts, probs;
    std::vector<int32_t> h_drafts;
    std::vector<float> h_probs;

    sm::DraftKind kind() const override { return sm::DraftKind::dflash; }
    int max_drafts() const override { return d ? d->geom().block - 1 : 0; }

    sm::Status propose(std::span<const sm::spec::DraftReq> reqs, sm::spec::DraftOut& out) override {
        if (!d) return fail("the drafter is not bound");
        const int64_t B = d->geom().block, V = head.vocab;
        if (out.n.size() < reqs.size()) return fail("the draft output's counts are fewer than the requests");
        try {
            fn.ensure((size_t) B * (size_t) E * sizeof(float));
            win.ensure((size_t) (B - 1) * (size_t) V * sizeof(float));
            drafts.ensure((size_t) (B - 1) * sizeof(int32_t));
            probs.ensure((size_t) (B - 1) * sizeof(float));
            h_drafts.resize((size_t) (B - 1));
            h_probs.resize((size_t) (B - 1));
            for (size_t i = 0; i < reqs.size(); ++i) {
                const sm::spec::DraftReq& r = reqs[i];
                const int want = std::min<int>(r.max_drafts, (int) (B - 1));
                out.n[i] = 0;
                if (want <= 0) continue;
                if ((size_t) want > (size_t) out.stride ||
                    (i + 1) * (size_t) out.stride > out.tokens.size() ||
                    (!out.q.empty() && (i + 1) * (size_t) out.stride > out.q.size()))
                    return fail("the draft output's buffers are smaller than the requests");
                if ((int) r.row.kv.parts.size() <= kPartDrafter)
                    return fail("conversation " + std::to_string(r.row.conv) + " carries no drafter_kv part");
                const sm::PartView& pv = r.row.kv.parts[(size_t) kPartDrafter];
                if (!pv.vram.base || pv.vram.bytes < d->ring_bytes())
                    return fail("conversation " + std::to_string(r.row.conv) + "'s drafter_kv part is below " +
                                std::to_string(d->ring_bytes()) + " B");
                if (r.row.pos < 1) return fail("a draft needs at least one position of context");
                d->use_ring((float*) pv.vram.base);
                d->block(nullptr, 0, r.row.pos, r.anchor, fn.f());
                gk::DFlash2Head hd = head;
                hd.width = 1;
                hd.win = win.f();
                d->select(fn.f(), r.anchor, hd, (int32_t*) drafts.p, probs.f());
                d->use_ring(nullptr);
                gm::d2h(h_drafts.data(), drafts.p, (size_t) (B - 1) * sizeof(int32_t));
                gm::d2h(h_probs.data(), probs.p, (size_t) (B - 1) * sizeof(float));
                for (int k = 0; k < want; ++k) {
                    out.tokens[i * (size_t) out.stride + (size_t) k] = h_drafts[(size_t) k];
                    if (!out.q.empty()) out.q[i * (size_t) out.stride + (size_t) k] = h_probs[(size_t) k];
                }
                out.n[i] = want;
            }
        } catch (const std::exception& e) {
            if (d) d->use_ring(nullptr);
            return fail(e.what());
        }
        return {};
    }
};

// ---- the model --------------------------------------------------------------------------------------------

struct GlimmerModel::Impl {
    Impl(const sm::ModelConfig& c, const KvOverride& o) : cfg(c), kv_override(o) {}
    ~Impl() {
        drafter.reset();
        for (void* p : uploads) gm::dev_free(p);
        gm::pinned_free(pos);
    }

    const sm::ModelConfig cfg;
    const KvOverride kv_override;
    bool bound = false;
    gl::Pack pack;
    sm::ModelSpec spec = empty_spec();

    // the geometry
    int64_t E = 0, V = 0, FF = 0, n_layer = 0, n_head = 0, n_kv = 0, hd = 0, qdim = 0, kdim = 0;
    int64_t window = 0, capacity = 0, ctx = 0;
    std::vector<char> is_local;
    std::vector<int64_t> local_idx, global_idx;   // per layer: the index within its kind
    float eps = 0, post_eps = 1e-8f, rope_base = 0, logit_scale = 1, softcap = 0;
    KvFormats fmt;
    int64_t ring_block = 0;   // kv_local: one (layer, side) ring's bytes

    // the weights (the backend's pointer space; the embedding host)
    bool quant_path = false;
    std::vector<void*> uploads;
    const void* w_embd = nullptr;
    int type_embd = 0;
    const float* output_norm = nullptr;
    const void* w_head = nullptr;
    int type_head = 0;
    std::vector<LayerW> layers;

    // the drafter
    std::unique_ptr<gk::Dflash2> df2;
    std::unique_ptr<GlimmerDrafter> drafter;
    std::vector<int64_t> tap_of_layer;   // per trunk layer: its tap index, or -1
    int64_t n_taps = 0;

    // the workspace, sized to `cap` slots
    int64_t cap = 0;
    DevBuf x, x2, cur, y, res, pre, down, q, gate, attn_out, gated, qn, kn, kk, vv, up, gt, act, partials,
        taps, xq, preq, gatedq, actq, hq, views, plan;
    std::vector<float> x_host;
    int64_t* pos = nullptr;   // pinned: the attention kernels read it on both sides
    std::vector<mk::GlmKvView> views_host;
    std::vector<gk::GlmAppendPlan> plan_host;
    std::vector<gk::GlmRingStore> rings;
    std::vector<gk::GlmGlobalStore> globals;
    std::vector<const sm::PartView*> slot_parts;

    // ---- bind

    const void* upload(const gl::LoadedFile& f, const std::string& name, int* type) {
        const maya::TensorInfo* t = f.tensors.at(name);
        if (type) *type = (int) t->type;
        const void* src = f.file->tensor_data(*t);
        if (!gm::device_backend()) return src;
        const size_t nb = tensor_bytes(*t);
        void* d = gm::dev_alloc(nb);
        uploads.push_back(d);
        gm::h2d(d, src, nb);
        return d;
    }
    const float* upload_f32(const gl::LoadedFile& f, const std::string& name) {
        const maya::TensorInfo* t = f.tensors.at(name);
        if ((int) t->type == kTypeBF16) {
            // the drafter's BF16 pieces, widened to F32 at load (GL0.7's load rule; exact)
            const size_t n = (size_t) t->elements();
            std::vector<float> w(n);
            gk::df2_widen_bf16((const uint16_t*) f.file->tensor_data(*t), w.data(), (int64_t) n);
            void* d = gm::dev_alloc(n * sizeof(float));
            uploads.push_back(d);
            gm::h2d(d, w.data(), n * sizeof(float));
            return (const float*) d;
        }
        int type = 0;
        const void* p = upload(f, name, &type);
        if (type != kTypeF32)
            throw std::runtime_error(name + ": type " + std::to_string(type) + " where F32 (or BF16) is read");
        return (const float*) p;
    }

    void bind_drafter() {
        const gl::DFlashGeometry& d = pack.dgeo;
        const gl::LoadedFile& f = pack.drafter;
        gk::DFlash2Geometry g;
        g.n_embd = d.embd;
        g.n_ff = d.ffn;
        g.n_layer = (int) d.n_layer;
        g.q_heads = (int) d.n_head;
        g.kv_heads = (int) d.n_kv;
        g.head_dim = (int) d.head_dim;
        g.block = (int) d.block_size;
        g.window = (int) d.window;
        g.conv_kernel = (int) d.conv_kernel;
        g.conv_group = (int) d.conv_group;
        g.rank = (int) d.selector_rank;
        g.top_k = (int) d.selector_top_k;
        for (int64_t t : d.target_layers) g.taps.push_back((int) t);
        g.rope_theta = (float) d.freq_base;
        g.eps = (float) d.norm_eps;
        g.vocab = V;
        g.causal = d.causal;
        // the block's mask token: the target's tokenizer key when the pack carries it, else the last id
        // (the tiny fixture's choice - the goldens record 255; the real pack's <mask> is 201818, so a
        // real pack without the key is named in the report's owed checks)
        g.mask_token = V - 1;
        if (const auto* mv = pack.model.file->get("tokenizer.ggml.mask_token_id")) g.mask_token = (int64_t) mv->u;
        if (d.embd != E) throw std::runtime_error("the drafter's hidden differs from the trunk's");

        gk::DFlash2Weights w;
        w.fc = upload(f, "fc.weight", &w.matrix_type);
        w.enc_norm = upload_f32(f, "enc.output_norm.weight");
        w.out_norm = upload_f32(f, "output_norm.weight");
        for (int64_t l = 0; l < d.n_layer; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            auto mat = [&](const char* n) {
                int t = 0;
                const void* p = upload(f, b + n, &t);
                if (t != w.matrix_type)
                    throw std::runtime_error(b + n + ": the drafter's matrices do not share one type");
                return p;
            };
            w.q.push_back(mat("attn_q.weight"));
            w.k.push_back(mat("attn_k.weight"));
            w.v.push_back(mat("attn_v.weight"));
            w.o.push_back(mat("attn_output.weight"));
            w.gate.push_back(mat("ffn_gate.weight"));
            w.up.push_back(mat("ffn_up.weight"));
            w.down.push_back(mat("ffn_down.weight"));
            w.attn_norm.push_back(upload_f32(f, b + "attn_norm.weight"));
            w.ffn_norm.push_back(upload_f32(f, b + "ffn_norm.weight"));
            w.q_norm.push_back(upload_f32(f, b + "attn_q_norm.weight"));
            w.k_norm.push_back(upload_f32(f, b + "attn_k_norm.weight"));
            w.attn_conv_proj.push_back(upload_f32(f, b + "attn_conv_proj.weight"));
            w.ffn_conv_proj.push_back(upload_f32(f, b + "ffn_conv_proj.weight"));
            w.attn_conv_base.push_back(upload_f32(f, b + "attn_conv_base"));
            w.ffn_conv_base.push_back(upload_f32(f, b + "ffn_conv_base"));
        }
        w.sel_hidden = upload_f32(f, "selector_hidden.weight");
        w.pred_cb = upload_f32(f, "selector_predecessor.weight");
        w.succ_cb = upload_f32(f, "selector_successor.weight");

        df2 = std::make_unique<gk::Dflash2>(g);
        df2->bind_weights(w);
        df2->bind_target(type_embd, w_embd);
        if ((int64_t) df2->ring_bytes() != drafter_ring_bytes(d))
            throw std::runtime_error("the drafter's ring disagrees with the declaration");

        drafter = std::make_unique<GlimmerDrafter>();
        drafter->d = df2.get();
        drafter->E = E;
        // the head: the target's output weight with the drafter's own output transforms (llama.cpp's
        // dflash.cpp applies the scale only when nonzero and the cap only above zero)
        const auto* vls = f.file->get("dflash.logit_scale");
        const auto* vcap = f.file->get("dflash.final_logit_softcapping");
        const float dscale = vls ? (float) vls->num() : 0.0f;
        drafter->head.type = type_head;
        drafter->head.w = w_head;
        drafter->head.vocab = V;
        drafter->head.width = 1;
        drafter->head.logit_scale = dscale != 0.0f ? dscale : 1.0f;
        drafter->head.softcap = vcap ? (float) vcap->num() : 0.0f;

        tap_of_layer.assign((size_t) n_layer, -1);
        for (size_t k = 0; k < g.taps.size(); ++k) tap_of_layer[(size_t) g.taps[k]] = (int64_t) k;
        n_taps = (int64_t) g.taps.size();
    }

    sm::Status do_bind() {
        pack = gl::load_pack(cfg.pack, "", "");
        const gl::Geometry& g = pack.geo;
        E = g.embd;
        V = g.vocab;
        FF = g.ffn;
        n_layer = g.n_layer;
        n_head = g.n_head;
        n_kv = g.n_kv;
        hd = g.head_dim;
        qdim = n_head * hd;
        kdim = n_kv * hd;
        window = g.window;
        capacity = gk::glm_ring_capacity(g.window);
        eps = (float) g.norm_eps;
        post_eps = (float) g.post_eps;
        rope_base = (float) g.freq_base_swa;
        logit_scale = (float) g.logit_scale;
        softcap = (float) g.softcap;
        is_local.assign(g.is_swa.begin(), g.is_swa.end());
        ctx = cfg.max_context > 0 ? std::min(cfg.max_context, g.context) : g.context;
        local_idx.assign((size_t) n_layer, -1);
        global_idx.assign((size_t) n_layer, -1);
        for (int64_t il = 0, nl = 0, ng = 0; il < n_layer; ++il)
            (is_local[(size_t) il] ? local_idx[(size_t) il] = nl++ : global_idx[(size_t) il] = ng++);
        fmt = kv_formats(pack, kv_override);
        quant_path = !f32_path(pack);
        ring_block = ring_block_bytes(g, fmt.ring);

        const gl::LoadedFile& mf = pack.model;
        layers.resize((size_t) n_layer);
        for (int64_t il = 0; il < n_layer; ++il) {
            LayerW& W = layers[(size_t) il];
            const std::string b = "blk." + std::to_string(il) + ".";
            W.attn_norm = upload_f32(mf, b + "attn_norm.weight");
            W.post_attn_norm = upload_f32(mf, b + "post_attention_norm.weight");
            W.q_norm = upload_f32(mf, b + "attn_q_norm.weight");
            W.k_norm = upload_f32(mf, b + "attn_k_norm.weight");
            W.ffn_norm = upload_f32(mf, b + "ffn_norm.weight");
            W.post_ffw_norm = upload_f32(mf, b + "post_ffw_norm.weight");
            int tq = 0, tk = 0, tv = 0, tg = 0;
            W.w_q = upload(mf, b + "attn_q.weight", &tq);
            W.w_k = upload(mf, b + "attn_k.weight", &tk);
            W.w_v = upload(mf, b + "attn_v.weight", &tv);
            W.w_gate = upload(mf, b + "attn_gate.weight", &tg);
            W.w_o = upload(mf, b + "attn_output.weight", &W.type_o);
            W.w_up = upload(mf, b + "ffn_up.weight", &W.type_up);
            W.w_gg = upload(mf, b + "ffn_gate.weight", &W.type_gg);
            W.w_down = upload(mf, b + "ffn_down.weight", &W.type_down);
            // qkv_gate's contract: the four projections share one type (the published packs do)
            if (tk != tq || tv != tq || tg != tq)
                throw std::runtime_error("layer " + std::to_string(il) +
                                         ": the attention projections do not share one weight type");
            W.type_qkvg = tq;
            for (int t : {tq, W.type_o, W.type_up, W.type_gg, W.type_down})
                if ((t == kTypeF32) != !quant_path)
                    throw std::runtime_error("layer " + std::to_string(il) +
                                             ": an F32 pack must be F32 throughout (the f32 path), a quantised "
                                             "pack quantised throughout (the q8_1 path)");
        }
        {
            const maya::TensorInfo* t = mf.tensors.at("token_embd.weight");
            w_embd = mf.file->tensor_data(*t);   // host: embd_norm dequantises rows on the host
            type_embd = (int) t->type;
        }
        output_norm = upload_f32(mf, "output_norm.weight");
        w_head = upload(mf, "output.weight", &type_head);

        if (pack.has_drafter && cfg.drafter) bind_drafter();

        spec = describe(pack, kv_override);
        if (spec.info.layers != n_layer) throw std::runtime_error("the declaration failed on a loaded pack");
        if (!cfg.drafter && pack.has_drafter) {
            // the declaration follows the config: no drafter, no drafter part
            spec.caps.drafts.clear();
            spec.state.resize((size_t) kPartDrafter);
        }
        bound = true;
        return {};
    }

    // ---- the workspace

    void grow(int64_t m) {
        if (m <= cap) return;
        auto f = [&](DevBuf& b, int64_t per) { b.ensure((size_t) m * (size_t) per * sizeof(float)); };
        f(x, E); f(x2, E); f(cur, E); f(y, E); f(res, E); f(pre, E); f(down, E);
        f(q, qdim); f(gate, qdim); f(attn_out, qdim); f(gated, qdim); f(qn, qdim);
        f(kn, kdim); f(kk, kdim); f(vv, kdim);
        f(up, FF); f(gt, FF); f(act, FF);
        partials.ensure((size_t) mk::glimmer_attn_partials_elems(m, n_kv, mk::kGlmMaxSplits, n_head / n_kv, hd) *
                        sizeof(float));
        if (n_taps) f(taps, n_taps * E);
        if (quant_path) {
            xq.ensure(mk::q8_1_bytes(E, m));
            preq.ensure(mk::q8_1_bytes(E, m));
            gatedq.ensure(mk::q8_1_bytes(qdim, m));
            actq.ensure(mk::q8_1_bytes(FF, m));
            hq.ensure(mk::q8_1_bytes(E, m));
        }
        views.ensure((size_t) m * (size_t) n_kv * sizeof(mk::GlmKvView));
        plan.ensure((size_t) m * sizeof(gk::GlmAppendPlan));
        x_host.resize((size_t) m * (size_t) E);
        gm::pinned_free(pos);
        pos = nullptr;
        pos = (int64_t*) gm::pinned_alloc((size_t) m * sizeof(int64_t));
        views_host.resize((size_t) m * (size_t) n_kv);
        plan_host.resize((size_t) m);
        rings.resize((size_t) m);
        globals.resize((size_t) m);
        slot_parts.resize((size_t) m);
        cap = m;
    }

    // ---- the state parts: one row's view against the declaration, for positions [p0, p0 + n)

    sm::Status check_row(const sm::SeqView& r, int64_t n) const {
        const std::string who = "conversation " + std::to_string(r.conv);
        if (r.pos < 0) return fail(who + ": a negative position");
        if (r.pos + n > ctx)
            return fail(who + ": positions up to " + std::to_string(r.pos + n) + " are past the context " +
                        std::to_string(ctx));
        if (r.kv.parts.size() < 2) return fail(who + ": the call carries no kv_global / kv_local parts");
        const sm::PartView& lp = r.kv.parts[(size_t) kPartLocal];
        if (!lp.vram.base || lp.vram.bytes < spec.state[(size_t) kPartLocal].fixed_bytes)
            return fail(who + ": kv_local is below its " +
                        std::to_string(spec.state[(size_t) kPartLocal].fixed_bytes) + " B");
        const sm::PartView& gp = r.kv.parts[(size_t) kPartGlobal];
        const uint64_t bpc = spec.state[(size_t) kPartGlobal].bytes_per_cell;
        if (gp.split < 0 || gp.host.cells < gp.split || gp.vram.cells < 0)
            return fail(who + ": kv_global's split / cells are inconsistent");
        if ((gp.split > 0 && (!gp.host.base || gp.host.bytes < (uint64_t) gp.host.cells * bpc)) ||
            (gp.vram.cells > 0 && (!gp.vram.base || gp.vram.bytes < (uint64_t) gp.vram.cells * bpc)))
            return fail(who + ": a kv_global region is smaller than its cells");
        if (r.pos + n > gp.split + gp.vram.cells)
            return fail(who + ": kv_global holds " + std::to_string(gp.split + gp.vram.cells) +
                        " positions, the call writes up to " + std::to_string(r.pos + n));
        return {};
    }

    // The slot's stores for layer il, from its row's parts (glm_spec.hpp's layouts).
    void stage_stores(int64_t il, int64_t m) {
        const bool local = is_local[(size_t) il] != 0;
        for (int64_t s = 0; s < m; ++s) {
            const sm::PartView* parts = slot_parts[(size_t) s];
            if (local) {
                const int64_t li = local_idx[(size_t) il];
                char* base = (char*) parts[kPartLocal].vram.base;
                gk::GlmRingStore& st = rings[(size_t) s];
                st.k = base + (size_t) (li * 2 + 0) * (size_t) ring_block;
                st.v = base + (size_t) (li * 2 + 1) * (size_t) ring_block;
                st.capacity = capacity;
                st.window = window;
                st.fmt = fmt.ring;
            } else {
                const int64_t gi = global_idx[(size_t) il];
                const sm::PartView& gp = parts[kPartGlobal];
                const int64_t hb = global_block_bytes(pack.geo, fmt.global, gp.host.cells);
                const int64_t vb = global_block_bytes(pack.geo, fmt.global, gp.vram.cells);
                // the kernels want four region bases; an empty region (no host tier, or no vram window)
                // takes the other's base - it is never read (its cells are 0)
                char* hbase = (char*) (gp.host.base ? gp.host.base : gp.vram.base);
                char* vbase = (char*) (gp.vram.base ? gp.vram.base : gp.host.base);
                gk::GlmGlobalStore& st = globals[(size_t) s];
                st.host_k = hbase + (size_t) (gi * 2 + 0) * (size_t) hb;
                st.host_v = hbase + (size_t) (gi * 2 + 1) * (size_t) hb;
                st.vram_k = vbase + (size_t) (gi * 2 + 0) * (size_t) vb;
                st.vram_v = vbase + (size_t) (gi * 2 + 1) * (size_t) vb;
                st.host_cap = gp.host.cells;
                st.vram_cap = gp.vram.cells;
                st.split = gp.split;
                st.n = pos[s];   // the slot's own depth: it sees positions below it, then its own append
                st.fmt = fmt.global;
            }
        }
    }

    // ---- the walk over m slots: tokens (host) at pos[0..m) with slot_parts set; the final norm in cur

    void walk(const int32_t* tokens, int64_t m) {
        mk::embd_norm(type_embd, w_embd, tokens, eps, E, m, x_host.data(), nullptr);
        gm::h2d(x.p, x_host.data(), (size_t) m * (size_t) E * sizeof(float));
        mk::rms_norm(x.f(), layers[0].attn_norm, eps, E, m, cur.f(), nullptr);
        float* xin = x.f();
        float* xout = x2.f();
        const mk::GlmAttnShapes shapes{m, n_head, n_kv, hd};
        for (int64_t il = 0; il < n_layer; ++il) {
            const LayerW& W = layers[(size_t) il];
            const bool local = is_local[(size_t) il] != 0;
            if (n_taps && tap_of_layer[(size_t) il] >= 0)
                gm::d2d_2d(taps.f() + (size_t) tap_of_layer[(size_t) il] * (size_t) E,
                           (size_t) (n_taps * E) * sizeof(float), xin, (size_t) E * sizeof(float),
                           (size_t) E * sizeof(float), (size_t) m);
            if (quant_path) {
                mk::qkv_gate(W.type_qkvg, W.w_q, W.w_gate, W.w_k, W.w_v, cur.f(), xq.p, q.f(), gate.f(), kk.f(),
                             vv.f(), E, qdim, qdim, kdim, kdim, m, nullptr);
            } else {
                mk::gemv(W.type_qkvg, W.w_q, cur.f(), q.f(), E, qdim, m, nullptr);
                mk::gemv(W.type_qkvg, W.w_gate, cur.f(), gate.f(), E, qdim, m, nullptr);
                mk::gemv(W.type_qkvg, W.w_k, cur.f(), kk.f(), E, kdim, m, nullptr);
                mk::gemv(W.type_qkvg, W.w_v, cur.f(), vv.f(), E, kdim, m, nullptr);
            }
            stage_stores(il, m);
            gk::GlmStepBufs bufs;
            bufs.q_normed = qn.f();
            bufs.k_normed = kn.f();
            bufs.views = (mk::GlmKvView*) views.p;
            bufs.views_host = views_host.data();
            bufs.plan = (gk::GlmAppendPlan*) plan.p;
            bufs.plan_host = plan_host.data();
            bufs.partials = partials.f();
            gk::glm_attn_decode_step(q.f(), kk.f(), vv.f(), gate.f(), W.q_norm, W.k_norm, pos, local, rope_base, eps,
                                     local ? rings.data() : nullptr, local ? nullptr : globals.data(), shapes,
                                     local ? fmt.ring : fmt.global, 0, bufs, attn_out.f(), gated.f(), nullptr,
                                     nullptr);
            if (quant_path) {
                mk::quantize_q8_1(gated.f(), gatedq.p, qdim, m, nullptr);
                mk::gemv_q(W.type_o, W.w_o, gatedq.p, y.f(), qdim, E, m, nullptr);
            } else {
                mk::gemv(W.type_o, W.w_o, gated.f(), y.f(), qdim, E, m, nullptr);
            }
            mk::sandwich(y.f(), xin, W.post_attn_norm, W.ffn_norm, post_eps, eps, res.f(), pre.f(),
                         quant_path ? preq.p : nullptr, E, m, nullptr);
            if (quant_path) {
                mk::gemv_q(W.type_up, W.w_up, preq.p, up.f(), E, FF, m, nullptr);
                mk::gemv_q(W.type_gg, W.w_gg, preq.p, gt.f(), E, FF, m, nullptr);
                mk::swiglu(gt.f(), up.f(), act.f(), actq.p, FF, m, nullptr);
                mk::gemv_q(W.type_down, W.w_down, actq.p, down.f(), FF, E, m, nullptr);
            } else {
                mk::gemv(W.type_up, W.w_up, pre.f(), up.f(), E, FF, m, nullptr);
                mk::gemv(W.type_gg, W.w_gg, pre.f(), gt.f(), E, FF, m, nullptr);
                mk::swiglu(gt.f(), up.f(), act.f(), nullptr, FF, m, nullptr);
                mk::gemv(W.type_down, W.w_down, act.f(), down.f(), FF, E, m, nullptr);
            }
            // l_out + the next block's pre-norm (the next layer's attn_norm, or the output norm)
            const float* next_w = il + 1 < n_layer ? layers[(size_t) il + 1].attn_norm : output_norm;
            mk::sandwich(down.f(), res.f(), W.post_ffw_norm, next_w, post_eps, eps, xout, cur.f(), nullptr, E, m,
                         nullptr);
            std::swap(xin, xout);
        }
    }

    // The head over slots [first, first + n) of cur into win (n rows x vocab).
    void head_into(int64_t first, int64_t n, float* win) {
        const float* h = cur.f() + (size_t) first * (size_t) E;
        if (quant_path) {
            mk::quantize_q8_1(h, hq.p, E, n, nullptr);
            gk::head_q(type_head, w_head, hq.p, win, E, V, n, 1, 0, V, logit_scale, softcap, nullptr);
        } else {
            gk::head(type_head, w_head, h, win, E, V, n, 1, 0, V, logit_scale, softcap, nullptr);
        }
    }

    // Every position's taps into its row's drafter ring (rows' slots contiguous: [first, first + n)).
    void feed_drafter(const sm::SeqView& r, int64_t first, int64_t n) {
        if (!df2 || (int) r.kv.parts.size() <= kPartDrafter) return;
        const sm::PartView& dp = r.kv.parts[(size_t) kPartDrafter];
        if (!dp.vram.base || dp.vram.bytes < df2->ring_bytes())
            throw std::runtime_error("conversation " + std::to_string(r.conv) + "'s drafter_kv part is below " +
                                     std::to_string(df2->ring_bytes()) + " B");
        df2->use_ring((float*) dp.vram.base);
        try {
            df2->context(taps.f() + (size_t) first * (size_t) (n_taps * E), n, pos[first]);
        } catch (...) {
            df2->use_ring(nullptr);
            throw;
        }
        df2->use_ring(nullptr);
    }

    sm::Status do_prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& rc) {
        if (!bound) return fail("not bound");
        if (chunk.empty()) return fail("an empty prefill chunk");
        if (sm::Status st = check_row(row, (int64_t) chunk.size()); !st.ok) return st;
        if (rc.logits) {
            if (!rc.logits->rows || rc.logits->vocab != V || rc.logits->n_rows < 1)
                return fail("the read's logits window is null, holds no row or carries vocab " +
                            std::to_string(rc.logits->vocab) + " (the model's is " + std::to_string(V) + ")");
        }
        for (int32_t t : chunk)
            if (t < 0 || t >= V) return fail("token " + std::to_string(t) + " is outside the vocabulary");
        grow(kReadSub);
        const int64_t n = (int64_t) chunk.size();
        for (int64_t t0 = 0; t0 < n; t0 += kReadSub) {
            const int64_t m = std::min<int64_t>(kReadSub, n - t0);
            for (int64_t s = 0; s < m; ++s) {
                pos[s] = row.pos + t0 + s;
                slot_parts[(size_t) s] = row.kv.parts.data();
            }
            walk(chunk.data() + t0, m);
            feed_drafter(row, 0, m);
            if (t0 + m == n && rc.logits) head_into(m - 1, 1, const_cast<float*>(rc.logits->rows));
        }
        gm::sync();
        return {};
    }

    sm::Status do_decode(const sm::Step& step, sm::StepOut& out) {
        if (!bound) return fail("not bound");
        const int64_t rows = (int64_t) step.rows.size(), w = step.shape.width;
        if (rows == 0 || step.shape.rows != rows) return fail("a step takes at least one row, shape.rows its rows");
        if (w < 1 || w > kReadSub)
            return fail("a step's width is 1 .. " + std::to_string(kReadSub) + " (the ring's slack), not " +
                        std::to_string(w));
        const int64_t m = rows * w;
        if ((int64_t) step.tokens.size() != m) return fail("the step's tokens are not rows x width");
        if (!out.logits.rows) return fail("the step's logits window is null");
        if (out.logits.vocab != V || out.logits.width != w || out.logits.n_rows < rows)
            return fail("the step's logits window is " + std::to_string(out.logits.n_rows) + " x " +
                        std::to_string(out.logits.width) + " x " + std::to_string(out.logits.vocab) +
                        ", the step needs " + std::to_string(rows) + " x " + std::to_string(w) + " x " +
                        std::to_string(V));
        for (int32_t t : step.tokens)
            if (t < 0 || t >= V) return fail("token " + std::to_string(t) + " is outside the vocabulary");
        for (int64_t r = 0; r < rows; ++r)
            if (sm::Status st = check_row(step.rows[(size_t) r], w); !st.ok) return st;
        grow(m);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < w; ++c) {
                pos[r * w + c] = step.rows[(size_t) r].pos + c;
                slot_parts[(size_t) (r * w + c)] = step.rows[(size_t) r].kv.parts.data();
            }
        walk(step.tokens.data(), m);
        for (int64_t r = 0; r < rows; ++r) feed_drafter(step.rows[(size_t) r], r * w, w);
        head_into(0, m, const_cast<float*>(out.logits.rows));
        gm::sync();
        return {};
    }
};

GlimmerModel::GlimmerModel(const sm::ModelConfig& cfg, const KvOverride& kv)
    : p_(std::make_unique<Impl>(cfg, kv)) {}

GlimmerModel::~GlimmerModel() = default;

sm::Status GlimmerModel::bind(const sm::Model::BindInput& in) {
    (void) in;   // the planner's verdict / the exec plan: the planner-sized bind is GL1.2's
    if (p_->bound) return fail("already bound");
    try {
        return p_->do_bind();
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

sm::Status GlimmerModel::prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) {
    try {
        return p_->do_prefill(row, chunk, ctx);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

sm::Status GlimmerModel::decode(const sm::Step& step, sm::StepOut& out) {
    try {
        return p_->do_decode(step, out);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

sm::spec::ModelDrafter* GlimmerModel::drafter() { return p_->drafter.get(); }

const sm::ModelSpec& GlimmerModel::spec() const { return p_->spec; }

}  // namespace saguaro::model::glimmer
