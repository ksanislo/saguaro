// models/nemochonk/model/nc_model.cpp - the NemoChonk family's Model (nc_model.hpp): the weights bound from the
// GGUF (either name scheme - N0.2's loader maps both, Q8; the release's two-file layout: the MTP block's tensors
// from the second file, cfg_.mtp_pack, when the pack carries none), the forward pass over a batch of rows, the
// GDP layer (projections, conv, the recurrence by token steps or the chunked WY scan, the gated norm), the DSA
// layer (the indexer's scores and picks over the row's own store, the sparse MQA), the MoE / dense FFNs, the
// head, the MTP head's entries behind the trunk and its draft chain.  Every op is an N0 library's (nc_ops.hpp
// says which).
#include "nemochonk/model/nc_model.hpp"

#include "nemochonk/kernels/gdp_chunk.hpp"
#include "nemochonk/kernels/hc.hpp"
#include "nemochonk/kernels/mm.hpp"
#include "nemochonk/model/nc_spec.hpp"
#include "nemochonk/moe/moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <set>
#include <stdexcept>

namespace nemochonk::model {

namespace k = nemochonk::kernels;

// ---------------------------------------------------------------------------------------------- the weights
struct NcModel::Weights {
    struct Blk {
        int index = -1;
        char mixer = 'g', ffn = 'n';
        bool mtp = false;
        int slot = -1;   // the GDP or attention slot
        const float *attn_read = nullptr, *attn_write = nullptr, *attn_mix = nullptr;
        const float *ffn_read = nullptr, *ffn_write = nullptr, *ffn_mix = nullptr, *moe_read = nullptr;
        const float *attn_norm = nullptr, *ffn_norm = nullptr, *pre_exp_norm = nullptr;
        ops::Mat q, kk, v, o;                     // both mixers' projections
        ops::Mat gate, alpha, beta;               // GDP
        const float *conv_w = nullptr, *ssm_a = nullptr, *dt_bias = nullptr, *ssm_norm = nullptr;
        ops::Mat iq, ik, iw;                      // DSA indexer
        const float *qn_w = nullptr, *qn_b = nullptr, *kn_w = nullptr, *kn_b = nullptr;
        ops::Mat up, down;                        // dense FFN
        ops::MoeLayerPtr moe;
        ops::Mat eh;                              // MTP
        const float *enorm = nullptr, *hnorm = nullptr, *shn = nullptr;
    };
    std::vector<Blk> blk;
    int mtp_blk = -1;
    ops::Mat head;
    const float *head_read = nullptr, *out_norm = nullptr, *zero_mix = nullptr, *ones = nullptr;
    const uint8_t* emb = nullptr;
    uint32_t emb_type = 0;
    size_t emb_row = 0;
    std::deque<std::vector<float>> host;   // the decoded small tensors (host copies; moe reads two of them)
    std::deque<dev::Buf> bufs;             // the backend's copies
};

namespace {

enum Slot : int {
    S_EMB, S_STREAMS, S_MID, S_CUR, S_SHORT, S_FIN, S_Y, S_H, S_UP, S_LOG, S_PIN, S_POUT,
    G_QP, G_KP, G_VP, G_QKV, G_MIX, G_Q, G_K, G_V, G_BETA, G_ALPHA, G_GG, G_O, G_GATE, G_NORMED, G_BSTATE, G_BCONV,
    A_Q, A_K, A_V, A_IK0, A_IK, A_XQ, A_IQ, A_IW, A_O, A_SCORE, A_PICKS, A_MARGIN,
    MT_EMB, MT_HIN, MT_E, MT_HH, MT_CAT, MT_X, MT_CUR, MT_ATT, MT_RES, MT_CUR2, MT_ROUT, MT_MOE, MT_Y, MT_MH, MT_LOG,
    kSlots
};

int64_t numel(const maya::TensorInfo& t) { return (int64_t) t.elements(); }

}  // namespace

// --------------------------------------------------------------------------------------------- the drafter
namespace {
class NcDrafter final : public sm::spec::ModelDrafter {
public:
    explicit NcDrafter(NcModel& m) : m_(m) {}
    sm::DraftKind kind() const override { return sm::DraftKind::mtp; }
    int max_drafts() const override { return std::max(1, m_.layout().max_window - 1); }
    sm::Status propose(std::span<const sm::spec::DraftReq> reqs, sm::spec::DraftOut& out) override {
        for (size_t i = 0; i < reqs.size(); ++i) {
            const int depth = std::min({reqs[i].max_drafts, max_drafts(), out.stride});
            std::vector<int32_t> toks;
            std::vector<float> q;
            if (depth > 0) {
                const sm::Status s = m_.draft(reqs[i].row, reqs[i].anchor, depth, toks, &q);
                if (!s.ok) return s;
            }
            for (size_t j = 0; j < toks.size(); ++j) {
                out.tokens[i * (size_t) out.stride + j] = toks[j];
                if (!out.q.empty()) out.q[i * (size_t) out.stride + j] = q[j];
            }
            out.n[i] = (int) toks.size();
        }
        return {};
    }

private:
    NcModel& m_;
};
}  // namespace

// ------------------------------------------------------------------------------------------------- set up
NcModel::NcModel(sm::ModelConfig cfg, NcOptions opt) : cfg_(std::move(cfg)), opt_(opt) {
    scratch_.resize(kSlots);
}
NcModel::~NcModel() = default;

float* NcModel::f(int slot, size_t n) { return static_cast<float*>(raw(slot, n * sizeof(float))); }
void* NcModel::raw(int slot, size_t bytes) {
    dev::Buf& b = scratch_[(size_t) slot];
    if (b.size() < bytes) {
        size_t c = std::max<size_t>(bytes, 256);
        b = dev::Buf(c + c / 4);
    }
    return b.get();
}

sm::spec::ModelDrafter* NcModel::drafter() { return mtp_on_ ? drafter_.get() : nullptr; }

size_t NcModel::weight_device_bytes() const {
    if (!w_ || !dev::on_device()) return 0;
    size_t n = 0;
    for (const auto& b : w_->bufs) n += b.size();
    for (const auto& b : w_->blk)
        if (b.moe) n += ops::moe_device_bytes(*b.moe);
    return n;
}

sm::Status NcModel::bind(const BindInput&) {
    try {
        loaded_ = std::make_unique<loader::Loaded>(loader::load(cfg_.pack, "", "", ""));
        // The release's two-file layout: the pack carries no MTP tensors and mtp_pack names the MTP block's own
        // GGUF. The block is appended to the geometry (the block walk and the state layout see it as the last
        // attention slot); its tensors resolve from the second file below. A pack that carries the MTP block
        // keeps it and ignores mtp_pack.
        if (!loaded_->geo.has_mtp && !cfg_.mtp_pack.empty()) {
            mtp_loaded_ = std::make_unique<loader::MtpLoaded>(loader::load_mtp(cfg_.mtp_pack, loaded_->geo));
            loaded_->geo = loader::with_mtp_block(loaded_->geo);
        }
        const loader::Geometry& g = loaded_->geo;
        if (g.n_kv_heads != 1) return sm::Status::fail("nemochonk: the sparse attention is MQA (one K/V head)");
        geo_.E = g.dim;
        geo_.S = g.n_stream;
        geo_.V = g.vocab_size;
        geo_.H = g.hidden_dim;
        geo_.eps = (float) g.norm_eps;
        geo_.dsa_eps = (float) g.idx_norm_eps;
        geo_.gs.d = g.gdp_qk_dim;
        geo_.gs.h = g.gdp_qk_heads;
        geo_.gs.v = g.gdp_v_dim;
        geo_.gs.r = g.num_householder;
        geo_.gs.conv = g.conv_kernel;
        geo_.C = k::gdp_channels(geo_.gs);
        geo_.decay_floor = g.has_decay_min && g.decay_min < 0;
        geo_.decay_lo = g.decay_min;
        geo_.nh = (int) g.n_heads;
        geo_.hd = (int) g.head_dim;
        geo_.ih = (int) g.idx_heads;
        geo_.idim = (int) g.idx_dim;
        geo_.topk = (int) g.idx_topk;
        geo_.blocks = g.blocks;
        geo_.n_trunk = g.n_trunk();
        geo_.has_mtp = g.has_mtp;
        if (geo_.C != g.gdp_channels()) return sm::Status::fail("nemochonk: the GDP channel count disagrees");
        mtp_on_ = cfg_.drafter && g.has_mtp;
        layout_ = make_layout(g, opt_.kv_f32_ref, opt_.kv_f32_ref || opt_.keys_f32_ref, mtp_on_, opt_.windows, opt_.max_width);

        w_ = std::make_unique<Weights>();
        Weights& W = *w_;
        // A tensor resolves from the main pack, or from the MTP file when the two-file layout put it there; the
        // pair carries the owning file so tensor_data reads the right mapping (the MoE rows point into them).
        auto resolve = [&](const std::string& n) -> const std::pair<const maya::GgufFile*, const maya::TensorInfo*> {
            auto it = loaded_->tensors.find(n);
            if (it != loaded_->tensors.end() && it->second) return {loaded_->file.get(), it->second};
            if (mtp_loaded_) {
                auto j = mtp_loaded_->tensors.find(n);
                if (j != mtp_loaded_->tensors.end() && j->second) return {mtp_loaded_->file.get(), j->second};
            }
            return {nullptr, nullptr};
        };
        auto info = [&](const std::string& n) -> const maya::TensorInfo& {
            auto r = resolve(n);
            if (!r.second) throw std::runtime_error("no tensor " + n);
            return *r.second;
        };
        auto has = [&](const std::string& n) { return resolve(n).second != nullptr; };
        auto tdata = [&](const std::string& n) -> const uint8_t* {
            auto r = resolve(n);
            return r.first->tensor_data(*r.second);
        };
        auto hostvec = [&](const std::string& n) -> const float* {
            const maya::TensorInfo& t = info(n);
            std::vector<float>& h = W.host.emplace_back((size_t) numel(t));
            if (!moe::type_supported(t.type) && t.type != moe::kTypeF16)
                throw std::runtime_error(n + ": no decode for ggml type " + std::to_string(t.type));
            moe::decode_row(t.type, tdata(n), h.size(), h.data());
            return h.data();
        };
        auto put = [&](const std::vector<float>& h) -> const float* {
            W.bufs.push_back(dev::upload(h.data(), h.size() * sizeof(float)));
            return W.bufs.back().as<const float>();
        };
        auto vec = [&](const std::string& n) -> const float* {
            hostvec(n);
            return put(W.host.back());
        };
        auto mat = [&](const std::string& n) -> ops::Mat {
            const maya::TensorInfo& t = info(n);
            ops::Mat m;
            m.type = t.type;
            m.in = (int64_t) t.shape.at(0);
            m.out = numel(t) / m.in;
            if (!ops::mat_supported(t.type))
                throw std::runtime_error(n + ": ggml type " + std::to_string(t.type) +
                                         " has no dense matmul on this backend");
            W.bufs.push_back(dev::upload(tdata(n), moe::row_bytes(t.type, (size_t) m.in) * (size_t) m.out));
            m.w = W.bufs.back().get();
            return m;
        };

        {
            const maya::TensorInfo& e = info("token_embd.weight");
            W.emb = tdata("token_embd.weight");
            W.emb_type = e.type;
            W.emb_row = moe::row_bytes(e.type, (size_t) geo_.E);
            if (!moe::type_supported(e.type) && e.type != moe::kTypeF16)
                throw std::runtime_error("token_embd.weight: no decode for its ggml type");
        }
        W.head = mat("output.weight");
        W.head_read = vec("hc_head_read.weight");
        W.out_norm = vec("output_norm.weight");
        W.zero_mix = put(W.host.emplace_back((size_t) (geo_.S * geo_.S), 0.0f));   // kept: the CPU build borrows
        W.ones = put(W.host.emplace_back((size_t) geo_.S, 1.0f));

        const size_t max_T = (size_t) std::max(opt_.max_chunk, opt_.max_rows * opt_.max_width);
        int n_gdp = 0, n_attn = 0;
        W.blk.resize(g.blocks.size());
        for (const loader::Block& b : g.blocks) {
            Weights::Blk& B = W.blk[(size_t) b.index];
            const std::string p = "blk." + std::to_string(b.index) + ".";
            B.index = b.index;
            B.mixer = b.mixer;
            B.ffn = b.ffn;
            B.mtp = b.mtp;
            if (b.mtp) {
                W.mtp_blk = b.index;
                if (!mtp_on_) continue;
                B.slot = layout_.n_attn - 1;
                B.eh = mat(p + "nextn.eh_proj.weight");
                B.enorm = vec(p + "nextn.enorm.weight");
                B.hnorm = vec(p + "nextn.hnorm.weight");
                B.shn = vec(p + "nextn.shared_head_norm.weight");
            } else {
                B.slot = b.mixer == 'g' ? n_gdp++ : n_attn++;
                B.attn_read = vec(p + "hc_attn_read.weight");
                B.attn_write = vec(p + "hc_attn_write.weight");
                B.attn_mix = vec(p + "hc_attn_mix.weight");
            }
            B.attn_norm = vec(p + "attn_norm.weight");
            B.q = mat(p + "attn_q.weight");
            B.kk = mat(p + "attn_k.weight");
            B.v = mat(p + "attn_v.weight");
            B.o = mat(p + "attn_output.weight");
            if (b.mixer == 'g') {
                B.gate = mat(p + "attn_gate.weight");
                B.alpha = mat(p + "ssm_alpha.weight");
                B.beta = mat(p + "ssm_beta.weight");
                B.conv_w = vec(p + "ssm_conv1d.weight");
                B.ssm_a = vec(p + "ssm_a.weight");
                B.dt_bias = vec(p + "ssm_dt.bias");
                B.ssm_norm = vec(p + "ssm_norm.weight");
            } else {
                B.iq = mat(p + "indexer.attn_q_b.weight");
                B.ik = mat(p + "indexer.attn_k.weight");
                B.iw = mat(p + "indexer.proj.weight");
                B.qn_w = vec(p + "indexer.q_norm.weight");
                B.qn_b = vec(p + "indexer.q_norm.bias");
                B.kn_w = vec(p + "indexer.k_norm.weight");
                B.kn_b = vec(p + "indexer.k_norm.bias");
            }
            if (b.ffn == 'n') continue;
            B.ffn_norm = vec(p + "ffn_norm.weight");
            if (!b.mtp) {
                B.ffn_read = vec(p + "hc_ffn_read.weight");
                B.ffn_write = vec(p + "hc_ffn_write.weight");
                B.ffn_mix = vec(p + "hc_ffn_mix.weight");
            }
            if (b.ffn == 'd') {
                B.up = mat(p + "ffn_up.weight");
                B.down = mat(p + "ffn_down.weight");
                continue;
            }
            if (!b.mtp) B.moe_read = vec(p + "hc_moe_read.weight");
            if (has(p + "ffn_pre_exp_norm.weight")) B.pre_exp_norm = vec(p + "ffn_pre_exp_norm.weight");
            moe::Layer Lm;
            moe::LayerParams& mp = Lm.p;
            mp.dim = (uint32_t) g.dim;
            mp.latent = (uint32_t) g.latent;
            mp.experts = (uint32_t) g.n_experts;
            mp.top_k = (uint32_t) g.topk;
            mp.ffn = (uint32_t) info(p + "ffn_up_exps.weight").shape.at(1);
            mp.routed_scale = (float) g.routed_scale;
            mp.renorm = g.renorm_normalized;
            mp.clamp = (float) g.relu2_clamp_scale;
            mp.eps = (float) g.norm_eps;
            mp.bias_in_score_space = g.router_bias_space == "score";
            auto raw2 = [&](const std::string& n, uint32_t& t, const uint8_t*& ptr) {
                const maya::TensorInfo& ti = info(p + n);
                t = ti.type;
                if (!moe::type_supported(t))
                    throw std::runtime_error(p + n + ": the MoE library has no rows for ggml type " + std::to_string(t));
                ptr = tdata(p + n);
            };
            raw2("ffn_gate_inp.weight", Lm.t_gate, Lm.gate);
            raw2("ffn_latent_down.weight", Lm.t_lat_down, Lm.lat_down);
            raw2("ffn_latent_up.weight", Lm.t_lat_up, Lm.lat_up);
            raw2("ffn_up_shexp.weight", Lm.t_sh_up, Lm.sh_up);
            raw2("ffn_down_shexp.weight", Lm.t_sh_down, Lm.sh_down);
            raw2("ffn_up_exps.weight", Lm.t_up, Lm.up);
            raw2("ffn_down_exps.weight", Lm.t_down, Lm.down);
            Lm.bias = hostvec(p + "exp_probs_b.bias");
            Lm.routed_norm = hostvec(p + "ffn_routed_norm.weight");
            B.moe = ops::moe_make(Lm, max_T);
        }
        if (n_gdp != layout_.n_gdp || n_attn + (mtp_on_ ? 1 : 0) != layout_.n_attn)
            return sm::Status::fail("nemochonk: the block walk and the state layout disagree");
        if (mtp_on_) drafter_ = std::make_unique<NcDrafter>(*this);
        bound_ = true;
        return {};
    } catch (const std::exception& e) {
        bound_ = false;
        return sm::Status::fail(std::string("nemochonk bind: ") + e.what());
    }
}

// ------------------------------------------------------------------------------------------------- helpers
void NcModel::embed(const int32_t* tokens, int64_t n, float* out) {
    const int64_t E = geo_.E;
    std::vector<float> h((size_t) (n * E));
    for (int64_t t = 0; t < n; ++t) {
        const int32_t id = tokens[t];
        if (id < 0 || id >= geo_.V) throw std::runtime_error("nemochonk: token id " + std::to_string(id) + " outside the vocabulary");
        moe::decode_row(w_->emb_type, w_->emb + (size_t) id * w_->emb_row, (size_t) E, h.data() + t * E);
    }
    dev::h2d(out, h.data(), h.size() * sizeof(float));
}

// Bind one row and bring its recurrent parts to `pos` (nc_model.hpp's contract).
sm::Status NcModel::begin(Row& r, const sm::SeqView& sv, int n) {
    sm::Status st = bind_view(layout_, sv.kv, r.v);
    if (!st.ok) return st;
    Meta& m = *r.v.meta;
    const StateLayout& L = layout_;
    const size_t slot = L.gdp_slot_bytes(), ge = (size_t) L.gdp_elems * 4, ce = (size_t) L.conv_elems * 4;
    if (sv.pos < 0) return sm::Status::fail("nemochonk: a negative position");
    if (sv.pos == 0) {
        for (GdpSlot& g : r.v.gdp) {
            dev::zero(g.state, ge);
            dev::zero(g.conv, ce);
        }
        m.len = 0;
        m.has_pend = 0;
    } else if (sv.pos != m.len) {
        const bool in_win = m.win_n > 0 && sv.pos >= m.win_base && sv.pos < m.win_base + m.win_n &&
                            m.win_base + m.win_n == m.len;
        if (!in_win)
            return sm::Status::fail("nemochonk: conversation " + std::to_string(sv.conv) + " holds " +
                                    std::to_string(m.len) + " positions; a call at " + std::to_string(sv.pos) +
                                    " is neither its next position, 0, nor inside its last step's window");
        const int64_t j = sv.pos - m.win_base;
        for (GdpSlot& g : r.v.gdp) {
            const char* w = reinterpret_cast<const char*>(g.win) + (size_t) j * slot;
            dev::d2d(g.state, w, ge);
            dev::d2d(g.conv, w + ge, ce);
        }
        if (L.mtp) {
            const int64_t E = L.h_dim;
            dev::d2d(r.v.mtp_h, r.v.mtp_h + (1 + j) * E, (size_t) E * 4);
            m.has_pend = j == 0 ? m.has_pend_win0 : 1;
        }
        m.len = sv.pos;
    }
    m.win_base = -1;
    m.win_n = 0;
    r.pos = sv.pos;
    r.n = n;
    for (int a = 0; a < L.n_attn; ++a) {
        const bool mtp_slot = L.mtp && a == L.n_attn - 1;
        const int64_t need = mtp_slot ? sv.pos + n - 1 : sv.pos + n;
        if (need > r.v.attn[(size_t) a].cells)
            return sm::Status::fail("nemochonk: conversation " + std::to_string(sv.conv) + "'s parts hold " +
                                    std::to_string(r.v.attn[(size_t) a].cells) + " cells, the call needs " +
                                    std::to_string(need));
    }
    return {};
}

// --------------------------------------------------------------------------------------------- the GDP layer
// cur (T, E) in the pass's row-major order; y (T, E).  Rows x w tokens: a read is one row; a decode step's rows
// all have the step's width.  The layer runs position-major (position j's rows adjacent) so the conv and the
// recurrence step every row's state at once.
void NcModel::gdp_layer(int blk, int gi, const float* cur, float* y, std::vector<Row>& rows, int T, bool window) {
    const Weights::Blk& B = w_->blk[(size_t) blk];
    const k::GdpShapes& s = geo_.gs;
    const int64_t E = geo_.E, C = geo_.C, h = s.h, d = s.d, v = s.v, r = s.r, K = s.conv;
    const int64_t hd = h * d, rhd = r * h * d, rhv = r * h * v, hv = h * v;
    const int R = (int) rows.size(), w = T / R;
    const bool perm = R > 1 && w > 1;
    const StateLayout& L = layout_;
    const size_t ge = (size_t) L.gdp_elems, ce = (size_t) L.conv_elems, slot = ge + ce;

    const float* in = cur;
    if (perm) {
        float* p = f(S_PIN, (size_t) T * E);
        for (int ri = 0; ri < R; ++ri)
            for (int j = 0; j < w; ++j)
                dev::d2d(p + ((size_t) j * R + ri) * E, cur + ((size_t) ri * w + j) * E, (size_t) E * 4);
        in = p;
    }
    float* qp = f(G_QP, (size_t) T * hd);
    float* kp = f(G_KP, (size_t) T * rhd);
    float* vp = f(G_VP, (size_t) T * rhv);
    float* qkv = f(G_QKV, (size_t) T * C);
    float* mix = f(G_MIX, (size_t) T * C);
    ops::matmul(B.q, in, qp, T);
    ops::matmul(B.kk, in, kp, T);
    ops::matmul(B.v, in, vp, T);
    dev::copy2d(qkv, C * 4, qp, hd * 4, hd * 4, T);
    dev::copy2d(qkv + hd, C * 4, kp, rhd * 4, rhd * 4, T);
    dev::copy2d(qkv + hd + rhd, C * 4, vp, rhv * 4, rhv * 4, T);

    // the rows' states, batched (one row: in place)
    float *bstate, *bconv;
    if (R == 1) {
        bstate = rows[0].v.gdp[(size_t) gi].state;
        bconv = rows[0].v.gdp[(size_t) gi].conv;
    } else {
        bstate = f(G_BSTATE, (size_t) R * ge);
        bconv = f(G_BCONV, (size_t) R * ce);
        for (int ri = 0; ri < R; ++ri) {
            dev::d2d(bstate + ri * ge, rows[(size_t) ri].v.gdp[(size_t) gi].state, ge * 4);
            dev::d2d(bconv + ri * ce, rows[(size_t) ri].v.gdp[(size_t) gi].conv, ce * 4);
        }
    }
    if (window)
        for (int ri = 0; ri < R; ++ri) {
            float* wn = rows[(size_t) ri].v.gdp[(size_t) gi].win;
            dev::d2d(wn, bstate + ri * ge, ge * 4);
            dev::d2d(wn + ge, bconv + ri * ce, ce * 4);
        }
    for (int j = 0; j < w; ++j) {
        k::gdp_conv_step(bconv, qkv + (size_t) j * R * C, B.conv_w, mix + (size_t) j * R * C, R, C, K, nullptr);
        if (window)
            for (int ri = 0; ri < R; ++ri)
                dev::d2d(rows[(size_t) ri].v.gdp[(size_t) gi].win + (size_t) (j + 1) * slot + ge, bconv + ri * ce,
                         ce * 4);
    }
    k::gdp_silu_inplace(mix, (int64_t) T * C, nullptr);
    float* q = f(G_Q, (size_t) T * hd);
    float* kk = f(G_K, (size_t) T * rhd);
    float* vv = f(G_V, (size_t) T * rhv);
    dev::copy2d(q, hd * 4, mix, C * 4, hd * 4, T);
    dev::copy2d(kk, rhd * 4, mix + hd, C * 4, rhd * 4, T);
    dev::copy2d(vv, rhv * 4, mix + hd + rhd, C * 4, rhv * 4, T);
    k::gdp_l2_norm(q, (int64_t) T * h, d, 1e-6, nullptr);
    k::gdp_l2_norm(kk, (int64_t) T * r * h, d, 1e-6, nullptr);
    float* beta = f(G_BETA, (size_t) T * r * h);
    float* alpha = f(G_ALPHA, (size_t) T * h);
    float* gg = f(G_GG, (size_t) T * h);
    ops::matmul(B.beta, in, beta, T);
    k::gdp_beta_gate(beta, (int64_t) T * r * h, nullptr);
    ops::matmul(B.alpha, in, alpha, T);
    k::gdp_decay_prep(gg, alpha, B.dt_bias, B.ssm_a, T, h, geo_.decay_lo, geo_.decay_floor, nullptr);

    float* o = f(G_O, (size_t) T * hv);
    const bool chunk_shape = d == k::kGdpChunkD && v == k::kGdpChunkV && r == k::kGdpChunkR;
    if (!window && R == 1 && T > 1 && opt_.gdp_chunk && chunk_shape) {
        k::gdp_chunk_prefill(bstate, q, kk, vv, gg, beta, o, s, 1, T, k::gdp_chunk_path(), nullptr);
    } else {
        for (int j = 0; j < w; ++j) {
            const size_t b0 = (size_t) j * R;
            k::gdp_step(bstate, q + b0 * hd, kk + b0 * rhd, vv + b0 * rhv, gg + b0 * h, beta + b0 * r * h,
                        o + b0 * hv, s, R, nullptr, 0, nullptr);
            if (window)
                for (int ri = 0; ri < R; ++ri)
                    dev::d2d(rows[(size_t) ri].v.gdp[(size_t) gi].win + (size_t) (j + 1) * slot, bstate + ri * ge,
                             ge * 4);
        }
    }
    if (R > 1)
        for (int ri = 0; ri < R; ++ri) {
            dev::d2d(rows[(size_t) ri].v.gdp[(size_t) gi].state, bstate + ri * ge, ge * 4);
            dev::d2d(rows[(size_t) ri].v.gdp[(size_t) gi].conv, bconv + ri * ce, ce * 4);
        }
    float* gate = f(G_GATE, (size_t) T * hv);
    float* normed = f(G_NORMED, (size_t) T * hv);
    ops::matmul(B.gate, in, gate, T);
    k::gdp_silu_inplace(gate, (int64_t) T * hv, nullptr);
    k::gdp_out_norm(o, gate, B.ssm_norm, normed, T, s, geo_.eps, nullptr);
    if (!perm) {
        ops::matmul(B.o, normed, y, T);
        return;
    }
    float* po = f(S_POUT, (size_t) T * E);
    ops::matmul(B.o, normed, po, T);
    for (int ri = 0; ri < R; ++ri)
        for (int j = 0; j < w; ++j)
            dev::d2d(y + ((size_t) ri * w + j) * E, po + ((size_t) j * R + ri) * E, (size_t) E * 4);
}

// --------------------------------------------------------------------------------------------- the DSA layer
// rows[i] covers tokens [off, off + n) of cur at store cells [pos, pos + n) of attention slot a.
void NcModel::attn_layer(int blk, int a, const float* cur, float* y, const std::vector<Row>& rows, int T,
                         bool) {
    const Weights::Blk& B = w_->blk[(size_t) blk];
    const int nh = geo_.nh, hd = geo_.hd, ih = geo_.ih, idim = geo_.idim, topk = geo_.topk;
    const int64_t E = geo_.E;
    const StateLayout& L = layout_;
    float* q = f(A_Q, (size_t) T * nh * hd);
    float* kk = f(A_K, (size_t) T * hd);
    float* vv = f(A_V, (size_t) T * hd);
    float* ik0 = f(A_IK0, (size_t) T * idim);
    float* ik = f(A_IK, (size_t) T * idim);
    float* xq = f(A_XQ, (size_t) T * E);
    float* iq = f(A_IQ, (size_t) T * ih * idim);
    float* iw = f(A_IW, (size_t) T * ih);
    float* o = f(A_O, (size_t) T * nh * hd);
    int* picks = static_cast<int*>(raw(A_PICKS, (size_t) T * topk * sizeof(int)));
    float* margin = f(A_MARGIN, (size_t) T);
    ops::matmul(B.q, cur, q, T);
    ops::matmul(B.kk, cur, kk, T);
    ops::matmul(B.v, cur, vv, T);
    ops::matmul(B.ik, cur, ik0, T);
    ops::layer_norm_rows(ik0, B.kn_w, B.kn_b, ik, T, idim, geo_.dsa_eps);
    ops::layer_norm_rows(cur, B.qn_w, B.qn_b, xq, T, E, geo_.dsa_eps);
    ops::matmul(B.iq, xq, iq, T);
    ops::matmul(B.iw, cur, iw, T);
    ops::scale(iw, (float) (1.0 / std::sqrt((double) idim * (double) ih)), (int64_t) T * ih);

    mqa::Config mc;
    mc.heads = nh;
    mc.dim = hd;
    mc.scale = (float) (1.0 / std::sqrt((double) hd));
    mc.topk = topk;
    const size_t kv_row = L.kv_row();
    for (const Row& r : rows) {
        if (r.n <= 0) continue;
        const AttnSlot& st = r.v.attn[(size_t) a];
        const int n0 = (int) r.pos, n = r.n, off = r.off;
        char* kvb = static_cast<char*>(st.kv);
        if (L.f32_kv) {
            dev::d2d(static_cast<float*>(st.kv) + (size_t) n0 * hd, kk + (size_t) off * hd, (size_t) n * hd * 4);
            dev::d2d(static_cast<float*>(st.kv_v) + (size_t) n0 * hd, vv + (size_t) off * hd, (size_t) n * hd * 4);
        } else {
            ops::kv_store(reinterpret_cast<std::int8_t*>(kvb + (size_t) n0 * kv_row), (long long) kv_row,
                          reinterpret_cast<float*>(kvb + (size_t) n0 * kv_row + 2 * (size_t) hd),
                          (long long) (kv_row / 4), kk + (size_t) off * hd, vv + (size_t) off * hd, n, hd);
        }
        if (L.f32_keys)
            dev::d2d(static_cast<float*>(st.keys) + (size_t) n0 * idim, ik + (size_t) off * idim,
                     (size_t) n * idim * 4);
        else
            ops::key_store(static_cast<std::int8_t*>(st.keys) + (size_t) n0 * idim, st.scales + n0,
                           ik + (size_t) off * idim, n, idim);
        const int64_t total = (int64_t) n0 + n;
        const int tile = (int) std::max<int64_t>(1, std::min<int64_t>(n, opt_.score_budget / std::max<int64_t>(1, total)));
        for (int t0 = 0; t0 < n; t0 += tile) {
            const int tt = std::min(tile, n - t0), nc = n0 + t0 + tt;
            float* score = f(A_SCORE, (size_t) tt * nc);
            const float* iqr = iq + (size_t) (off + t0) * ih * idim;
            const float* iwr = iw + (size_t) (off + t0) * ih;
            if (L.f32_keys)
                ops::index_scores_f32(iqr, iwr, static_cast<const float*>(st.keys), n0 + t0, tt, nc, ih, idim, score);
            else
                ops::index_scores_i8(iqr, iwr, static_cast<const std::int8_t*>(st.keys), st.scales, n0 + t0, tt, nc,
                                     ih, idim, score);
            ops::index_picks(score, nc, n0 + t0, tt, topk, picks + (size_t) (off + t0) * topk, margin + off + t0);
        }
        if (L.f32_kv)
            ops::attn_f32(q + (size_t) off * nh * hd, static_cast<const float*>(st.kv),
                          static_cast<const float*>(st.kv_v), picks + (size_t) off * topk, n, nh, hd, topk,
                          o + (size_t) off * nh * hd);
        else
            ops::mqa_i8(q + (size_t) off * nh * hd, reinterpret_cast<const std::int8_t*>(kvb), (long long) kv_row,
                        reinterpret_cast<const float*>(kvb + 2 * (size_t) hd), (long long) (kv_row / 4),
                        picks + (size_t) off * topk, n0, n, mc, opt_.mqa_splits, o + (size_t) off * nh * hd);
    }
    ops::matmul(B.o, o, y, T);
}

// -------------------------------------------------------------------------------------------- the MTP head
// M entries: emb (M, E) the entries' token rows, hin (M, E) their trunk h rows; rows[i] covers entries
// [off, off + n) at the head's store cells [pos, pos + n).  mh (M, E) = the shared head norm's rows.
void NcModel::mtp_block(const float* emb, const float* hin, const std::vector<Row>& rows, int M, float* mh) {
    const Weights::Blk& B = w_->blk[(size_t) w_->mtp_blk];
    const int64_t E = geo_.E;
    const float eps = geo_.eps;
    float* e = f(MT_E, (size_t) M * E);
    float* hh = f(MT_HH, (size_t) M * E);
    float* cat = f(MT_CAT, (size_t) M * 2 * E);
    float* x = f(MT_X, (size_t) M * E);
    float* cur = f(MT_CUR, (size_t) M * E);
    float* att = f(MT_ATT, (size_t) M * E);
    float* res = f(MT_RES, (size_t) M * E);
    float* cur2 = f(MT_CUR2, (size_t) M * E);
    float* rout = f(MT_ROUT, (size_t) M * E);
    float* mo = f(MT_MOE, (size_t) M * E);
    float* yv = f(MT_Y, (size_t) M * E);
    ops::rms_norm_rows(emb, B.enorm, e, M, E, eps);
    ops::rms_norm_rows(hin, B.hnorm, hh, M, E, eps);
    dev::copy2d(cat, 2 * E * 4, e, E * 4, E * 4, M);
    dev::copy2d(cat + E, 2 * E * 4, hh, E * 4, E * 4, M);
    ops::matmul(B.eh, cat, x, M);
    ops::rms_norm_rows(x, B.attn_norm, cur, M, E, eps);
    attn_layer(B.index, B.slot, cur, att, rows, M, true);
    ops::add(res, x, att, M * E);
    ops::rms_norm_rows(res, B.ffn_norm, cur2, M, E, eps);
    const float* routed = cur2;
    if (B.pre_exp_norm) {
        ops::rms_norm_rows(x, B.pre_exp_norm, rout, M, E, eps);
        routed = rout;
    }
    ops::moe_run(*B.moe, cur2, routed, (size_t) M, mo);
    ops::add(yv, res, mo, M * E);
    ops::rms_norm_rows(yv, B.shn, mh, M, E, eps);
}

// The head's entries behind a trunk pass: the token at position p >= 1 with h[p - 1] (the pending row for the
// row's first token, this pass's rows after it), at cell p - 1.  Then the pending row (and its window) moves on.
void NcModel::mtp_entries(std::vector<Row>& rows, const int32_t* tokens, const float* h, int T, bool window,
                          float* mtp_logits) {
    (void) T;
    const int64_t E = geo_.E;
    std::vector<int32_t> etok;
    std::vector<Row> mrows;
    struct Src { const float* p; };
    std::vector<Src> src;
    for (Row& r : rows) {
        Row m = r;
        m.off = (int) etok.size();
        m.n = 0;
        const bool pend = r.v.meta->has_pend && r.pos >= 1;
        int64_t first = -1;
        for (int j = 0; j < r.n; ++j) {
            const int64_t p = r.pos + j;
            if (p < 1) continue;
            const float* hp = j == 0 ? (pend ? r.v.mtp_h : nullptr) : h + (size_t) (r.off + j - 1) * E;
            if (!hp) continue;
            if (first < 0) first = p - 1;
            etok.push_back(tokens[r.off + j]);
            src.push_back({hp});
            ++m.n;
        }
        m.pos = first < 0 ? 0 : first;
        mrows.push_back(m);
    }
    const int M = (int) etok.size();
    if (M > 0) {
        float* emb = f(MT_EMB, (size_t) M * E);
        float* hin = f(MT_HIN, (size_t) M * E);
        embed(etok.data(), M, emb);
        for (int i = 0; i < M; ++i) dev::d2d(hin + (size_t) i * E, src[(size_t) i].p, (size_t) E * 4);
        float* mh = f(MT_MH, (size_t) M * E);
        mtp_block(emb, hin, mrows, M, mh);
        if (mtp_logits) {
            float* lg = f(MT_LOG, (size_t) M * geo_.V);
            ops::matmul(w_->head, mh, lg, M);
            dev::d2h(mtp_logits, lg, (size_t) M * geo_.V * 4);
        }
    }
    for (Row& r : rows) {
        if (r.n <= 0) continue;
        Meta& m = *r.v.meta;
        if (window) {
            dev::d2d(r.v.mtp_h + E, r.v.mtp_h, (size_t) E * 4);
            for (int j = 1; j <= r.n; ++j)
                dev::d2d(r.v.mtp_h + (size_t) (1 + j) * E, h + (size_t) (r.off + j - 1) * E, (size_t) E * 4);
            m.has_pend_win0 = m.has_pend;
        }
        dev::d2d(r.v.mtp_h, h + (size_t) (r.off + r.n - 1) * E, (size_t) E * 4);
        m.has_pend = 1;
    }
}

// ----------------------------------------------------------------------------------------- the forward pass
// tokens (T, host) in row-major order; on return S_H holds the T trunk h rows.
void NcModel::pass(std::vector<Row>& rows, const int32_t* tokens, int T, bool window, float*, bool,
                   float* mtp_logits) {
    const int64_t E = geo_.E, S = geo_.S;
    const double eps = geo_.eps;
    const Weights& W = *w_;
    float* x0 = f(S_EMB, (size_t) T * E);
    float* streams = f(S_STREAMS, (size_t) T * S * E);
    float* mid = f(S_MID, (size_t) T * S * E);
    embed(tokens, T, x0);
    dev::zero(mid, (size_t) T * S * E * 4);
    k::hc_write(mid, W.zero_mix, W.ones, x0, streams, T, S, E, nullptr);   // the embedding on every stream
    if (tap_) {
        tap_("embd", x0, (size_t) T * E);
        tap_("streams0", streams, (size_t) T * S * E);
    }
    float* cur = f(S_CUR, (size_t) T * E);
    float* sh = f(S_SHORT, (size_t) T * E);
    float* fin = f(S_FIN, (size_t) T * E);
    float* y = f(S_Y, (size_t) T * E);
    for (const Weights::Blk& B : W.blk) {
        if (B.mtp) continue;
        k::hc_read_norm(streams, B.attn_read, B.attn_norm, cur, T, S, E, eps, k::MmAct::None, nullptr);
        if (B.ffn == 'm')
            k::hc_read_norm(streams, B.moe_read, B.pre_exp_norm, sh, T, S, E, eps, k::MmAct::None, nullptr);
        if (tap_) tap_("pre_attn_norm-" + std::to_string(B.index), cur, (size_t) T * E);
        if (B.mixer == 'g') gdp_layer(B.index, B.slot, cur, y, rows, T, window);
        else attn_layer(B.index, B.slot, cur, y, rows, T, false);
        if (tap_) {
            tap_("attn_norm-" + std::to_string(B.index), cur, (size_t) T * E);
            tap_("mixer_out-" + std::to_string(B.index), y, (size_t) T * E);
        }
        k::hc_write(streams, B.attn_mix, B.attn_write, y, mid, T, S, E, nullptr);
        if (B.ffn == 'n') {
            if (tap_) tap_("l_out-" + std::to_string(B.index), mid, (size_t) T * S * E);
            std::swap(streams, mid);
            continue;
        }
        k::hc_read_norm(mid, B.ffn_read, B.ffn_norm, fin, T, S, E, eps, k::MmAct::None, nullptr);
        if (tap_) {
            tap_("ffn_inp-" + std::to_string(B.index), fin, (size_t) T * E);
            if (B.ffn == 'm') tap_("shortcut-" + std::to_string(B.index), sh, (size_t) T * E);
        }
        if (B.ffn == 'm') {
            ops::moe_run(*B.moe, fin, sh, (size_t) T, y);
        } else {
            float* up = f(S_UP, (size_t) T * B.up.out);
            ops::matmul(B.up, fin, up, T);
            k::ffn_relu2_clamp(up, (size_t) T * B.up.out, 16.0f, nullptr);
            ops::matmul(B.down, up, y, T);
        }
        k::hc_write(mid, B.ffn_mix, B.ffn_write, y, streams, T, S, E, nullptr);
        if (tap_) {
            tap_("ffn_out-" + std::to_string(B.index), y, (size_t) T * E);
            tap_("l_out-" + std::to_string(B.index), streams, (size_t) T * S * E);
        }
    }
    float* h = f(S_H, (size_t) T * E);
    k::hc_read_norm(streams, W.head_read, W.out_norm, h, T, S, E, eps, k::MmAct::None, nullptr);
    if (tap_) tap_("result_norm", h, (size_t) T * E);
    if (mtp_on_) mtp_entries(rows, tokens, h, T, window, mtp_logits);
    for (Row& r : rows) {
        Meta& m = *r.v.meta;
        m.len = r.pos + r.n;
        if (window) {
            m.win_base = r.pos;
            m.win_n = r.n;
        }
    }
}

// ----------------------------------------------------------------------------------------------- the calls
sm::Status NcModel::prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) {
    if (!bound_) return sm::Status::fail("nemochonk: prefill before bind");
    if (chunk.empty()) return {};
    try {
        const int step = std::max(1, opt_.max_chunk);
        for (size_t done = 0; done < chunk.size(); done += (size_t) step) {
            const int n = (int) std::min(chunk.size() - done, (size_t) step);
            std::vector<Row> rows(1);
            sm::SeqView sv = row;
            sv.pos = row.pos + (int64_t) done;
            sm::Status st = begin(rows[0], sv, n);
            if (!st.ok) return st;
            rows[0].off = 0;
            pass(rows, chunk.data() + done, n, false, nullptr, false, nullptr);
            if (done + (size_t) n == chunk.size() && ctx.logits && ctx.logits->rows)
                ops::matmul(w_->head, f(S_H, 0) + (size_t) (n - 1) * geo_.E, const_cast<float*>(ctx.logits->rows),
                            1);
        }
        return {};
    } catch (const std::exception& e) {
        return sm::Status::fail(std::string("nemochonk prefill: ") + e.what());
    }
}

sm::Status NcModel::prefill_logits(const sm::SeqView& row, std::span<const int32_t> chunk,
                                   std::vector<float>& logits, std::vector<float>* mtp_logits) {
    if (!bound_) return sm::Status::fail("nemochonk: prefill before bind");
    logits.clear();
    if (mtp_logits) mtp_logits->clear();
    try {
        const int step = std::max(1, opt_.max_chunk);
        const int64_t V = geo_.V;
        for (size_t done = 0; done < chunk.size(); done += (size_t) step) {
            const int n = (int) std::min(chunk.size() - done, (size_t) step);
            std::vector<Row> rows(1);
            sm::SeqView sv = row;
            sv.pos = row.pos + (int64_t) done;
            sm::Status st = begin(rows[0], sv, n);
            if (!st.ok) return st;
            std::vector<float> ml;
            if (mtp_logits && mtp_on_) ml.resize((size_t) n * V);
            pass(rows, chunk.data() + done, n, false, nullptr, false, ml.empty() ? nullptr : ml.data());
            float* lg = f(S_LOG, (size_t) n * V);
            ops::matmul(w_->head, f(S_H, 0), lg, n);
            const size_t at = logits.size();
            logits.resize(at + (size_t) n * V);
            dev::d2h(logits.data() + at, lg, (size_t) n * V * 4);
            if (!ml.empty()) {
                // the entries this pass made: n, or n - 1 at the conversation's first position
                const size_t made = (size_t) (sv.pos == 0 ? n - 1 : n);
                mtp_logits->insert(mtp_logits->end(), ml.begin(), ml.begin() + (ptrdiff_t) (made * V));
            }
        }
        return {};
    } catch (const std::exception& e) {
        return sm::Status::fail(std::string("nemochonk prefill: ") + e.what());
    }
}

sm::Status NcModel::decode(const sm::Step& step, sm::StepOut& out) {
    if (!bound_) return sm::Status::fail("nemochonk: decode before bind");
    const int R = step.shape.rows, w = step.shape.width;
    if (R <= 0 || w <= 0) return sm::Status::fail("nemochonk: an empty step shape");
    if ((int) step.rows.size() != R || step.tokens.size() != (size_t) R * w)
        return sm::Status::fail("nemochonk: the step's rows / tokens do not match its shape");
    const bool window = layout_.windows && w > 1;
    if (window && w > layout_.max_window)
        return sm::Status::fail("nemochonk: a step " + std::to_string(w) + " tokens wide; the verify window holds " +
                                std::to_string(layout_.max_window));
    saguaro::sample::LogitsWindow& lw = out.logits;
    if (!lw.rows || lw.n_rows < R || lw.width < w || lw.vocab != geo_.V)
        return sm::Status::fail("nemochonk: the logits window does not cover the step");
    try {
        std::set<uint64_t> seen;
        std::vector<Row> rows((size_t) R);
        for (int r = 0; r < R; ++r) {
            if (!seen.insert(step.rows[(size_t) r].conv).second)
                return sm::Status::fail("nemochonk: one conversation twice in a step");
            sm::Status st = begin(rows[(size_t) r], step.rows[(size_t) r], w);
            if (!st.ok) return st;
            rows[(size_t) r].off = r * w;
        }
        const int T = R * w;
        pass(rows, step.tokens.data(), T, window, nullptr, false, nullptr);
        const float* h = f(S_H, 0);
        if (lw.width == w) {
            ops::matmul(w_->head, h, const_cast<float*>(lw.rows), T);
        } else {
            for (int r = 0; r < R; ++r)
                ops::matmul(w_->head, h + (size_t) r * w * geo_.E, const_cast<float*>(lw.cell_at(r, 0)), w);
        }
        return {};
    } catch (const std::exception& e) {
        return sm::Status::fail(std::string("nemochonk decode: ") + e.what());
    }
}

sm::Status NcModel::draft(const sm::SeqView& row, int32_t anchor, int depth, std::vector<int32_t>& tokens,
                          std::vector<float>* q, std::vector<float>* logits) {
    tokens.clear();
    if (q) q->clear();
    if (logits) logits->clear();
    if (!bound_ || !mtp_on_) return sm::Status::fail("nemochonk: no MTP head bound");
    try {
        Row r;
        sm::Status st = bind_view(layout_, row.kv, r.v);
        if (!st.ok) return st;
        const Meta& m = *r.v.meta;
        // the pending row h[pos - 1]: the conversation's own at its depth, or the window's after a verify step
        // whose drafts were rejected (the next decode rolls the state back to pos; the drafter reads only)
        const float* pend = nullptr;
        if (row.pos >= 1 && row.pos == m.len && m.has_pend) pend = r.v.mtp_h;
        else if (row.pos >= 1 && m.win_n > 0 && row.pos >= m.win_base && row.pos < m.win_base + m.win_n &&
                 m.win_base + m.win_n == m.len && (row.pos > m.win_base || m.has_pend_win0))
            pend = r.v.mtp_h + (size_t) (1 + row.pos - m.win_base) * geo_.E;
        if (!pend) return {};   // nothing to draft from
        const AttnSlot& ms = r.v.attn[(size_t) layout_.n_attn - 1];
        depth = (int) std::min<int64_t>(depth, ms.cells - (row.pos - 1));
        const int64_t E = geo_.E, V = geo_.V;
        float* hin = f(MT_HIN, (size_t) E);
        float* emb = f(MT_EMB, (size_t) E);
        float* mh = f(MT_MH, (size_t) E);
        float* lg = f(MT_LOG, (size_t) V);
        dev::d2d(hin, pend, (size_t) E * 4);
        std::vector<float> lh((size_t) V);
        int32_t tok = anchor;
        for (int kd = 0; kd < depth; ++kd) {
            embed(&tok, 1, emb);
            std::vector<Row> rows(1, r);
            rows[0].pos = row.pos - 1 + kd;
            rows[0].off = 0;
            rows[0].n = 1;
            mtp_block(emb, hin, rows, 1, mh);
            ops::matmul(w_->head, mh, lg, 1);
            dev::d2h(lh.data(), lg, (size_t) V * 4);
            int best = 0;
            for (int i = 1; i < V; ++i)
                if (lh[(size_t) i] > lh[(size_t) best]) best = i;
            double z = 0;
            for (int i = 0; i < V; ++i) z += std::exp((double) lh[(size_t) i] - (double) lh[(size_t) best]);
            tokens.push_back(best);
            if (q) q->push_back((float) (1.0 / z));
            if (logits) logits->insert(logits->end(), lh.begin(), lh.end());
            dev::d2d(hin, mh, (size_t) E * 4);
            tok = best;
        }
        return {};
    } catch (const std::exception& e) {
        return sm::Status::fail(std::string("nemochonk draft: ") + e.what());
    }
}

// ------------------------------------------------------------------------------------------- the registry
sm::ModelSpec describe_config(const sm::ModelConfig& cfg) { return describe(cfg); }
std::unique_ptr<sm::Model> make_model(const sm::ModelConfig& cfg) { return std::make_unique<NcModel>(cfg); }

}  // namespace nemochonk::model
