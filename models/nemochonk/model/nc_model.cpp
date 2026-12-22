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
#include "nemochonk/model/nc_split.hpp"
#include "nemochonk/moe/moe.hpp"
#include "nemochonk/moe/moe_cpu_lane.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <set>
#include <thread>
#include <atomic>
#include <mutex>
#include <exception>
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
        int expert_li = -1;                       // the residency's layer (N1.3), -1 = the experts on the card
        // the pair split (nc_split.hpp): the projections' rows over this stage's card and its P2P partner; set,
        // the Mats above keep the full shapes and no rows (w null)
        std::unique_ptr<NcSplit> sp_in, sp_o, sp_up, sp_down;
        ops::Mat eh;                              // MTP
        const float *enorm = nullptr, *hnorm = nullptr, *shn = nullptr;
    };
    std::vector<Blk> blk;
    int mtp_blk = -1;
    ops::Mat head;
    // the head's vocab rows split over the stages' cards (a layer split: each card reads a quarter of the 0.86 GB
    // a token instead of the last card all of it); empty: the head on head_dev alone
    struct HeadPart {
        int dev = 0;
        int64_t row0 = 0;
        ops::Mat m;
        dev::Buf h, lg;   // the broadcast h tile and the part's logits tile (kHeadTile rows)
        dev::Buf back[16];   // on the calling stage's card (index): the part's logits tile back
        void* ev = nullptr;  // on dev: the part's tile is back
    };
    void* head_ev[16] = {};  // on each calling card: its h tile is ready
    std::vector<HeadPart> head_parts;
    const float *head_read = nullptr, *out_norm = nullptr;
    const uint8_t* emb = nullptr;
    uint32_t emb_type = 0;
    size_t emb_row = 0;
    std::deque<std::vector<float>> host;   // the decoded small tensors (host copies; moe reads two of them)
    std::deque<dev::Buf> bufs;             // the backend's copies
};

struct NcModel::MoeJob {
    std::vector<int32_t> ids;
    std::vector<float> latent, slots;
    std::thread lane;
    std::exception_ptr err;
    bool any_lane = false;
    const uint8_t* const* stream_tab = nullptr;   // the read's streamed tables (up | down) on the card, else null
    bool on_card = false;   // a decode step over a fully resident layer: the picks never leave the card
};

// A prompt read's non-resident experts streamed to the layer's card instead of the CPU lane (QFN's prefill
// schedule: engines/qfn/src/prefill/prefill.cpp's routed-expert upload through a pinned ring on a copy stream,
// the layer split's path there - its CPU share is a one-card option).  Per card: two stage buffers in turn (a
// layer's experts may still be reading one while the next layer fills the other), their pointer tables, the copy
// stream and a pinned ring.
struct NcStreamStage {
    dev::Buf stage[2], tab[2];
    int turn = 0;
    void* stream = nullptr;
    void* pin = nullptr;
    size_t pin_bytes = 0;
    ~NcStreamStage() {
        dev::stream_free(stream);
        dev::free_pinned(pin);
    }
};

namespace {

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
namespace {
std::atomic<int>& live_models() {
    static std::atomic<int> n{0};
    return n;
}
}  // namespace

NcModel::NcModel(sm::ModelConfig cfg, NcOptions opt, const NcPlacement* placement)
    : cfg_(std::move(cfg)), opt_(opt), stream_w_(opt.res.stream_per_card) {
    ++live_models();
    if (placement) {
        place_ = *placement;
        have_place_ = true;
    }
}
NcModel::~NcModel() {   // the ops' scratch, the MoE arenas and the pair split's staging, with the last model
    if (--live_models() > 0) return;
    for (const auto& st : stages_) {
        dev::OnDevice on(st.dev);
        ops::scratch_release();
    }
    NcSplit::release();
    ops::release_scratch();
}

float* NcModel::f(int slot, size_t n) { return static_cast<float*>(raw(slot, n * sizeof(float))); }
// The planned carve (nc_scratch.hpp): a slot past its plan is a shape the bind did not plan - refused by name,
// never grown on the step's path.
void* NcModel::raw(int slot, size_t bytes) {
    StageRt& st = stages_[(size_t) cur_];
    if (bytes > st.plan.cap[(size_t) slot])
        throw std::runtime_error("nemochonk: scratch slot " + std::to_string(slot) + " asks " + std::to_string(bytes) +
                                 " B, the plan holds " + std::to_string(st.plan.cap[(size_t) slot]) +
                                 " (a shape past max_chunk / max_rows x max_width / max_context)");
    return st.base + st.plan.off[(size_t) slot];
}

void NcModel::to_stage(int s) {
    cur_ = s;
    dev::set_device(stages_[(size_t) s].dev);
}

void NcModel::stage_scratch(const sm::ScratchView* sv) {
    for (StageRt& st : stages_) {
        st.base = st.own.as<char>();
        if (sv && sv->ptr && sv->bytes >= st.plan.total && (!dev::on_device() || sv->dev == st.dev))
            st.base = static_cast<char*>(sv->ptr);
    }
}

std::vector<uint64_t> NcModel::stage_weight_bytes() const {
    std::vector<uint64_t> v;
    for (const StageRt& st : stages_) v.push_back(st.weights);
    return v;
}

size_t NcModel::handoff_bytes() const {
    size_t n = 0;
    for (const auto& h : handoffs_) n += h ? h->moved() : 0;
    return n;
}

sm::spec::ModelDrafter* NcModel::drafter() { return mtp_on_ ? drafter_.get() : nullptr; }

size_t NcModel::weight_device_bytes() const {
    if (!w_ || !dev::on_device()) return 0;
    size_t n = 0;
    for (const StageRt& st : stages_) n += st.weights;
    return n;
}

sm::Status NcModel::bind(const BindInput& in) {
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
        costs_ = price(*loaded_, mtp_loaded_.get());
        costs_.head_split = head_split_on(costs_.head_type);
        costs_.pair_split = pair_split_on();
        costs_.ep = ep_on();
        if (!have_place_) {
            // exec's plan when the runtime handed one (its cards in stage order, the cut priced by bytes), else
            // the config's device set as describe() placed it (place_config: one card for one device)
            std::string why;
            if (in.exec && !in.exec->stages.empty()) {
                ex::TopologyFacts topo;
                for (const ex::StagePlan& st : in.exec->stages)
                    for (int d : st.devs) topo.devices.push_back(ex::DeviceFact{d, "", 0, -1, 0, 0});
                why = place(costs_, *in.exec, topo, NcPlaceOpts{}, &place_);
            } else {
                why = place_config(cfg_, costs_, g, &place_, serving_balance(cfg_, g));
            }
            if (!why.empty()) return sm::Status::fail("nemochonk bind: " + why);
        }
        if (place_.n_trunk != g.n_trunk() || place_.stages.empty() || place_.stages.back().b1 != g.n_trunk())
            return sm::Status::fail("nemochonk bind: the placement does not cover the pack's " +
                                    std::to_string(g.n_trunk()) + " trunk blocks");
        if (dev::on_device())
            for (const NcStage& st : place_.stages)
                if (st.dev < 0 || st.dev >= dev::device_count())
                    return sm::Status::fail("nemochonk bind: the placement names card " + std::to_string(st.dev) + " of " +
                                            std::to_string(dev::device_count()));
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
        part_devs_ = part_devices(layout_, place_);
        stages_.clear();
        stages_.resize(place_.stages.size());
        handoffs_.clear();
        const int64_t ctx = opt_.max_context > 0 ? opt_.max_context : cfg_.max_context > 0 ? cfg_.max_context : g.context;
        for (size_t si = 0; si < place_.stages.size(); ++si) {
            StageRt& rt = stages_[si];
            const NcStage& ps = place_.stages[si];
            rt.dev = ps.dev;
            const ScratchShape sh = stage_shape(g, ps.b0, ps.b1, si + 1 == place_.stages.size(),
                                                std::max(opt_.max_chunk, opt_.max_rows * opt_.max_width), opt_.max_rows,
                                                ctx, opt_.score_budget);
            rt.plan = plan_scratch(g, sh);
            dev::OnDevice on(rt.dev);
            rt.own = dev::Buf(rt.plan.total);
            rt.base = rt.own.as<char>();
            if (si + 1 < place_.stages.size())
                handoffs_.push_back(std::make_unique<NcHandoff>(ps.handoff, ps.dev, place_.stages[si + 1].dev));
        }
        int up_stage = (int) place_.stages.size() - 1;   // the stage the uploads below are counted to

        w_ = std::make_unique<Weights>();
        Weights& W = *w_;
        const maya::GgufFile& file = *loaded_->file;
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
            if (dev::on_device()) stages_[(size_t) up_stage].weights += W.bufs.back().size();
            return W.bufs.back().as<const float>();
        };
        auto vec = [&](const std::string& n) -> const float* {
            hostvec(n);
            return put(W.host.back());
        };
        auto mm_shape = [&](int st, const ops::Mat& m, bool out = true) {
            ops::KernelScratchShape& k = stages_[(size_t) st].ks;
            k.mm_in = std::max(k.mm_in, m.in);
            if (out) k.mm_out = std::max(k.mm_out, m.out);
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
            if (dev::on_device()) stages_[(size_t) up_stage].weights += W.bufs.back().size();
            m.w = W.bufs.back().get();
            mm_shape(up_stage, m, n != "output.weight");   // (the whole head: no strided staging)
            return m;
        };

        // rows [r0, r1) of a matrix onto the current card
        auto mat_rows = [&](const std::string& n, int64_t r0, int64_t r1, int stage) -> ops::Mat {
            const maya::TensorInfo& t = info(n);
            ops::Mat m;
            m.type = t.type;
            m.in = (int64_t) t.shape.at(0);
            m.out = r1 - r0;
            const size_t rb = moe::row_bytes(t.type, (size_t) m.in);
            W.bufs.push_back(dev::upload(static_cast<const uint8_t*>(file.tensor_data(t)) + (size_t) r0 * rb,
                                         rb * (size_t) m.out));
            stages_[(size_t) stage].weights += W.bufs.back().size();
            m.w = W.bufs.back().get();
            mm_shape(stage, m);
            return m;
        };
        // the pair partner of a stage: the other card of its P2P pair when that card is a stage too
        auto far_stage = [&](int si) -> int { return pair_split_on() ? pair_partner(place_, si) : -1; };
        const size_t split_T = (size_t) std::max(opt_.max_chunk, opt_.max_rows * opt_.max_width);
        // a group of weights over one input split by rows between the stage's card and its partner
        auto split = [&](const std::vector<std::string>& names, int stage, int fs) -> std::unique_ptr<NcSplit> {
            std::vector<ops::Mat> own, far_rows;
            int64_t in = 0;
            for (const std::string& n : names)   // the grouped GEMV's type (others: the stage's card alone)
                if (info(n).type != moe::kTypeQ8_0) return nullptr;
            for (const std::string& n : names) {
                const maya::TensorInfo& t = info(n);
                in = (int64_t) t.shape.at(0);
                const int64_t out = numel(t) / in, cut = out / 2;
                own.push_back(mat_rows(n, 0, cut, stage));
                dev::OnDevice onf(place_.stages[(size_t) fs].dev);
                far_rows.push_back(mat_rows(n, cut, out, fs));
            }
            auto sp = std::make_unique<NcSplit>();
            sp->init(place_.stages[(size_t) stage].dev, place_.stages[(size_t) fs].dev, std::move(own), std::move(far_rows),
                     in, (int64_t) split_T);
            return sp;
        };
        auto shape_only = [&](const std::string& n) -> ops::Mat {
            const maya::TensorInfo& t = info(n);
            ops::Mat m;
            m.type = t.type;
            m.in = (int64_t) t.shape.at(0);
            m.out = numel(t) / m.in;
            return m;
        };
        if (dev::on_device())
            for (size_t a = 0; a < place_.stages.size(); a += 2)
                if (far_stage((int) a) >= 0) {
                    dev::peer_access(place_.stages[a].dev, place_.stages[a + 1].dev);
                    dev::peer_access(place_.stages[a + 1].dev, place_.stages[a].dev);
                }

        {
            const maya::TensorInfo& e = info("token_embd.weight");
            W.emb = tdata("token_embd.weight");
            W.emb_type = e.type;
            W.emb_row = moe::row_bytes(e.type, (size_t) geo_.E);
            if (!moe::type_supported(e.type) && e.type != moe::kTypeF16)
                throw std::runtime_error("token_embd.weight: no decode for its ggml type");
        }
        {
            dev::OnDevice on(place_.head_dev());
            const maya::TensorInfo& ht = info("output.weight");
            const int64_t hin = (int64_t) ht.shape.at(0), hout = numel(ht) / hin;
            const int ns = (int) stages_.size();
            if (ns > 1 && head_split_on(ht.type)) {
                const size_t rb = moe::row_bytes(ht.type, (size_t) hin);
                for (int si = 0; si < ns; ++si) {
                    Weights::HeadPart hp;
                    hp.dev = stages_[(size_t) si].dev;
                    hp.row0 = hout * si / ns;
                    const int64_t r1 = hout * (si + 1) / ns;
                    dev::OnDevice ond(hp.dev);
                    hp.m.type = ht.type;
                    hp.m.in = hin;
                    hp.m.out = r1 - hp.row0;
                    W.bufs.push_back(dev::upload(static_cast<const uint8_t*>(file.tensor_data(ht)) + (size_t) hp.row0 * rb,
                                                 rb * (size_t) hp.m.out));
                    hp.m.w = W.bufs.back().get();
                    hp.h = dev::Buf((size_t) kHeadTile * (size_t) hin * 4);
                    hp.lg = dev::Buf((size_t) kHeadTile * (size_t) hp.m.out * 4);
                    stages_[(size_t) si].weights += W.bufs.back().size() + hp.h.size() + hp.lg.size();
                    W.head_parts.push_back(std::move(hp));
                }
                // the parts' logits tiles back on the head's caller (the last stage, the drafter's too), reserved
                // now as describe() books them (head_tiles)
                const int hd = place_.head_dev();
                for (Weights::HeadPart& hp : W.head_parts)
                    if (hp.dev != hd && hd >= 0 && hd < 16) {
                        dev::OnDevice onh(hd);
                        hp.back[hd] = dev::Buf((size_t) kHeadTile * (size_t) hp.m.out * 4);
                        stages_.back().weights += hp.back[hd].size();
                    }
                W.head.type = ht.type;
                W.head.in = hin;
                W.head.out = hout;
            } else {
                W.head = mat("output.weight");
            }
            W.head_read = vec("hc_head_read.weight");
            W.out_norm = vec("output_norm.weight");
        }
        for (size_t si = 0; si < stages_.size(); ++si) {   // the embedding's stream write, on every stage's card
            dev::OnDevice on(stages_[si].dev);
            up_stage = (int) si;
            stages_[si].zero_mix = put(W.host.emplace_back((size_t) (geo_.S * geo_.S), 0.0f));   // kept: the CPU build borrows
            stages_[si].ones = put(W.host.emplace_back((size_t) geo_.S, 1.0f));
        }

        const size_t max_T = (size_t) std::max(opt_.max_chunk, opt_.max_rows * opt_.max_width);
        int n_gdp = 0, n_attn = 0;
        W.blk.resize(g.blocks.size());
        experts_.reset(opt_.residency ? new NcExperts() : nullptr);
        for (const loader::Block& b : g.blocks) {
            Weights::Blk& B = W.blk[(size_t) b.index];
            const std::string p = "blk." + std::to_string(b.index) + ".";
            up_stage = place_.stage_of_block(b.index);
            dev::OnDevice on_blk(place_.dev_of_block(b.index));
            B.index = b.index;
            B.mixer = b.mixer;
            {
                ops::KernelScratchShape& ks = stages_[(size_t) up_stage].ks;
                if (b.mixer == 'g' && opt_.gdp_chunk) {
                    ks.gdp_rh = std::max<int64_t>(ks.gdp_rh, geo_.gs.h);
                    ks.gdp_tier = opt_.gdp_tier >= 0 ? opt_.gdp_tier : (int) k::gdp_chunk_path();
                }
                if (b.mixer == 'd')
                    ks.mqa_heads = geo_.nh, ks.mqa_dim = geo_.hd, ks.mqa_topk = geo_.topk;
            }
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
            const int fs = b.mtp ? -1 : far_stage(up_stage);
            // a weight split between the pair (sp set: the Mat keeps the shape, no rows) or whole on the stage's card
            auto mat_or = [&](const std::string& n, bool sp) { return sp ? shape_only(n) : mat(n); };
            if (fs >= 0) {
                if (b.mixer == 'g')
                    B.sp_in = split({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "ssm_beta.weight",
                                     p + "ssm_alpha.weight", p + "attn_gate.weight"},
                                    up_stage, fs);
                else
                    B.sp_in = split({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight",
                                     p + "indexer.attn_k.weight", p + "indexer.proj.weight"},
                                    up_stage, fs);
                B.sp_o = split({p + "attn_output.weight"}, up_stage, fs);
            }
            const bool si = B.sp_in != nullptr;
            B.q = mat_or(p + "attn_q.weight", si);
            B.kk = mat_or(p + "attn_k.weight", si);
            B.v = mat_or(p + "attn_v.weight", si);
            B.o = mat_or(p + "attn_output.weight", B.sp_o != nullptr);
            if (b.mixer == 'g') {
                B.gate = mat_or(p + "attn_gate.weight", si);
                B.alpha = mat_or(p + "ssm_alpha.weight", si);
                B.beta = mat_or(p + "ssm_beta.weight", si);
                B.conv_w = vec(p + "ssm_conv1d.weight");
                B.ssm_a = vec(p + "ssm_a.weight");
                B.dt_bias = vec(p + "ssm_dt.bias");
                B.ssm_norm = vec(p + "ssm_norm.weight");
            } else {
                B.iq = mat(p + "indexer.attn_q_b.weight");
                B.ik = mat_or(p + "indexer.attn_k.weight", si);
                B.iw = mat_or(p + "indexer.proj.weight", si);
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
                if (fs >= 0) {
                    B.sp_up = split({p + "ffn_up.weight"}, up_stage, fs);
                    B.sp_down = split({p + "ffn_down.weight"}, up_stage, fs);
                }
                B.up = mat_or(p + "ffn_up.weight", B.sp_up != nullptr);
                B.down = mat_or(p + "ffn_down.weight", B.sp_down != nullptr);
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
            // the MTP block keeps its experts on its card; experts the card has no rows for (the f32 fixture's
            // F32 experts on a card build) run on the lane from the RAM tier
            const bool card_ok = ops::moe_experts_on_card_ok(Lm.t_up, Lm.t_down);
            const bool res = (opt_.residency && !b.mtp) || !card_ok;
            if (res && !experts_) experts_ = std::make_unique<NcExperts>();
            B.moe = ops::moe_make(Lm, max_T, !res);
            {
                ops::KernelScratchShape mk;
                mk.moe_in = std::max<int64_t>(geo_.E, (int64_t) mp.latent);
                mk.moe_items = (int64_t) max_T * (int64_t) mp.top_k * (int64_t) mp.ffn;
                stages_[(size_t) up_stage].ks.merge(mk);
                const int fsm = far_stage(up_stage);   // EP: the partner computes picks of this layer too
                if (fsm >= 0) stages_[(size_t) fsm].ks.merge(mk);
            }
            stages_[(size_t) up_stage].weights += ops::moe_device_bytes(*B.moe);
            if (res) {
                const maya::TensorInfo& tu = info(p + "ffn_up_exps.weight");
                const maya::TensorInfo& td = info(p + "ffn_down_exps.weight");
                NcExperts::Layer el;
                el.block = b.index;
                el.dev = place_.dev_of_block(b.index);
                el.t_up = Lm.t_up;
                el.t_down = Lm.t_down;
                el.n = mp.experts;
                el.up_e = moe::row_bytes(Lm.t_up, mp.latent) * mp.ffn;
                el.down_e = moe::row_bytes(Lm.t_down, mp.ffn) * mp.latent;
                el.off_up = file.data_start() + tu.offset;
                el.off_down = file.data_start() + td.offset;
                el.map_up = Lm.up;
                el.map_down = Lm.down;
                el.cache = card_ok;
                {
                    const int fsm = ep_on() ? pair_partner(place_, up_stage) : -1;
                    if (fsm >= 0) el.far_dev = place_.stages[(size_t) fsm].dev;
                }
                B.expert_li = experts_->add_layer(el);
            }
        }
        if (n_gdp != layout_.n_gdp || n_attn + (mtp_on_ ? 1 : 0) != layout_.n_attn)
            return sm::Status::fail("nemochonk: the block walk and the state layout disagree");
        if (experts_) {
            experts_->build(opt_.res, cfg_.pack);
            for (size_t si = 0; si < stages_.size(); ++si) stages_[si].weights += experts_->vram_bytes(stages_[si].dev);
            // EP's work buffers for every pair EP was planned on (on or not after build: a take_back may turn it on),
            // reserved now as describe() books them (stage_ep_bytes)
            for (const Weights::Blk& B : w_->blk)
                if (B.moe && B.expert_li >= 0 && experts_->layer(B.expert_li).ep_dev >= 0) {
                    const NcExperts::Layer& el = experts_->layer(B.expert_li);
                    dev::OnDevice on(el.dev);
                    ops::moe_ep_reserve(*B.moe, el.dev, el.ep_dev);
                }
        }
        // the int8 MQA's workspace, reserved now on every card holding an attention block (nc_place.hpp
        // stage_buffers books it): a first long read allocates nothing past the plan
        for (size_t si = 0; si < stages_.size(); ++si) {
            bool attn = false;
            for (const loader::Block& b : g.blocks) attn |= b.mixer != 'g' && place_.stage_of_block(b.index) == (int) si;
            if (!attn) continue;
            dev::OnDevice on(stages_[si].dev);
            ops::mqa_reserve(geo_.nh, geo_.hd, geo_.topk, opt_.mqa_splits, max_T);
        }
        if (mtp_on_) drafter_ = std::make_unique<NcDrafter>(*this);
        for (size_t si = 0; si < stages_.size(); ++si) {   // the kernels' scratch, fixed from here on
            StageRt& st = stages_[si];
            st.ks.rows = (int64_t) max_T;
            st.kscratch = ops::nc_kernel_scratch_bytes(st.dev, st.ks);
        }
        reserve_kernel_scratch();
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
    sm::Status st = bind_view(layout_, sv.kv, r.v, &part_devs_);
    if (!st.ok) return st;
    Meta& m = *r.v.meta;
    const StateLayout& L = layout_;
    const size_t slot = L.gdp_slot_bytes(), ge = (size_t) L.gdp_elems * 4, ce = (size_t) L.conv_elems * 4;
    if (sv.pos < 0) return sm::Status::fail("nemochonk: a negative position");
    if (sv.pos == 0) {
        for (size_t i = 0; i < r.v.gdp.size(); ++i) {
            GdpSlot& g = r.v.gdp[i];
            dev::OnDevice on(place_.dev_of_block(L.gdp_blocks[i]));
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
        for (size_t i = 0; i < r.v.gdp.size(); ++i) {
            GdpSlot& g = r.v.gdp[i];
            dev::OnDevice on(place_.dev_of_block(L.gdp_blocks[i]));
            const char* w = reinterpret_cast<const char*>(g.win) + (size_t) j * slot;
            dev::d2d(g.state, w, ge);
            dev::d2d(g.conv, w + ge, ce);
        }
        if (L.mtp) {
            const int64_t E = L.h_dim;
            dev::OnDevice on(place_.head_dev());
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
    if (perm) {   // row-major -> position-major: one strided copy a row (N1.2's fusion; was R x w copies)
        float* p = f(S_PIN, (size_t) T * E);
        for (int ri = 0; ri < R; ++ri)
            dev::copy2d(p + (size_t) ri * E, (size_t) R * E * 4, cur + (size_t) ri * w * E, (size_t) E * 4,
                        (size_t) E * 4, (size_t) w);
        in = p;
    }
    float* qkv = f(G_QKV, (size_t) T * C);
    float* mix = f(G_MIX, (size_t) T * C);
    float* beta = f(G_BETA, (size_t) T * r * h);
    float* alpha = f(G_ALPHA, (size_t) T * h);
    float* gate = f(G_GATE, (size_t) T * hv);
    {   // the six projections of `in` in one grouped matmul, q / k / v straight into the conv's qkv rows
        if (B.sp_in) {
            float* const ys[6] = {qkv, qkv + hd, qkv + hd + rhd, beta, alpha, gate};
            const int64_t ld[6] = {C, C, C, 0, 0, 0};
            B.sp_in->run(in, ys, ld, T);
        } else {
            const ops::MatOut outs[6] = {{&B.q, qkv, C},     {&B.kk, qkv + hd, C}, {&B.v, qkv + hd + rhd, C},
                                         {&B.beta, beta, 0}, {&B.alpha, alpha, 0}, {&B.gate, gate, 0}};
            ops::matmul_multi(outs, 6, in, T);
        }
    }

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
    if (R == 1 && !window && w > 1 && opt_.seq_conv) {
        // a read's conv in one launch (N1.2's fusion; the step kernel's per-channel op order, bit for bit):
        // [the conv history | the chunk's qkv rows], every output from its K taps, the last K - 1 rows the new history
        float* seq = f(G_SEQ, (size_t) (w + K - 1) * C);
        dev::d2d(seq, bconv, ce * 4);
        dev::d2d(seq + ce, qkv, (size_t) w * C * 4);
        ops::gdp_conv_seq(seq, B.conv_w, mix, w, C, K);
        dev::d2d(bconv, seq + (size_t) w * C, ce * 4);
    } else {
        for (int j = 0; j < w; ++j) {
            k::gdp_conv_step(bconv, qkv + (size_t) j * R * C, B.conv_w, mix + (size_t) j * R * C, R, C, K, nullptr);
            if (window)
                for (int ri = 0; ri < R; ++ri)
                    dev::d2d(rows[(size_t) ri].v.gdp[(size_t) gi].win + (size_t) (j + 1) * slot + ge, bconv + ri * ce,
                             ce * 4);
        }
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
    float* gg = f(G_GG, (size_t) T * h);
    k::gdp_beta_gate(beta, (int64_t) T * r * h, nullptr);
    k::gdp_decay_prep(gg, alpha, B.dt_bias, B.ssm_a, T, h, geo_.decay_lo, geo_.decay_floor, nullptr);

    float* o = f(G_O, (size_t) T * hv);
    const bool chunk_shape = d == k::kGdpChunkD && v == k::kGdpChunkV && r == k::kGdpChunkR;
    // the chunked scan when it runs; it declines (shape, tier, no workspace) without writing o or the state
    const bool chunked = !window && R == 1 && T > 1 && opt_.gdp_chunk && chunk_shape &&
                         k::gdp_chunk_prefill(bstate, q, kk, vv, gg, beta, o, s, 1, T,
                                              opt_.gdp_tier >= 0 ? (k::GdpChunkTier) opt_.gdp_tier
                                                                 : k::gdp_chunk_path(),
                                              nullptr);
    if (!chunked) {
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
    float* normed = f(G_NORMED, (size_t) T * hv);
    k::gdp_silu_inplace(gate, (int64_t) T * hv, nullptr);
    k::gdp_out_norm(o, gate, B.ssm_norm, normed, T, s, geo_.eps, nullptr);
    auto o_proj = [&](float* dst) {
        if (B.sp_o) {
            float* const ys[1] = {dst};
            const int64_t ld[1] = {0};
            B.sp_o->run(normed, ys, ld, T);
        } else {
            ops::matmul(B.o, normed, dst, T);
        }
    };
    if (!perm) {
        o_proj(y);
        return;
    }
    float* po = f(S_POUT, (size_t) T * E);
    o_proj(po);
    for (int ri = 0; ri < R; ++ri)
        dev::copy2d(y + (size_t) ri * w * E, (size_t) E * 4, po + (size_t) ri * E, (size_t) R * E * 4, (size_t) E * 4,
                    (size_t) w);
}

// --------------------------------------------------------------------------------------------- the DSA layer
// rows[i] covers tokens [off, off + n) of cur at store cells [pos, pos + n) of attention slot a.
void NcModel::attn_layer(int blk, int a, const float* cur, float* y, const std::vector<Row>& rows, int T,
                         bool mtp_cells) {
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
    {
        if (B.sp_in) {
            float* const ys[5] = {q, kk, vv, ik0, iw};
            const int64_t ld[5] = {0, 0, 0, 0, 0};
            B.sp_in->run(cur, ys, ld, T);
        } else {
            const ops::MatOut outs[5] = {{&B.q, q, 0}, {&B.kk, kk, 0}, {&B.v, vv, 0}, {&B.ik, ik0, 0}, {&B.iw, iw, 0}};
            ops::matmul_multi(outs, 5, cur, T);
        }
    }
    ops::layer_norm_rows(ik0, B.kn_w, B.kn_b, ik, T, idim, geo_.dsa_eps);
    ops::layer_norm_rows(cur, B.qn_w, B.qn_b, xq, T, E, geo_.dsa_eps);
    ops::matmul(B.iq, xq, iq, T);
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
        char* kvb = static_cast<char*>(st.kv);   // under the host tier: position st.split's row
        if (n0 < st.split)
            throw std::runtime_error("nemochonk: a write at position " + std::to_string(n0) +
                                     " is in the host tier (split " + std::to_string(st.split) + ")");
        if (L.f32_kv) {
            dev::d2d(static_cast<float*>(st.kv) + (size_t) n0 * hd, kk + (size_t) off * hd, (size_t) n * hd * 4);
            dev::d2d(static_cast<float*>(st.kv_v) + (size_t) n0 * hd, vv + (size_t) off * hd, (size_t) n * hd * 4);
        } else {
            const size_t w0 = (size_t) (n0 - st.split);
            ops::kv_store(reinterpret_cast<std::int8_t*>(kvb + w0 * kv_row), (long long) kv_row,
                          reinterpret_cast<float*>(kvb + w0 * kv_row + 2 * (size_t) hd),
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
            if (tap_ && rows.size() == 1 && n0 == 0 && t0 == 0 && tt == n)
                tap_((mtp_cells ? "mtp.indexer_score-" : "indexer_score-") + std::to_string(blk), score, (size_t) tt * nc);
        }
        if (tap_ && rows.size() == 1 && n0 == 0) {   // the picks as floats (the goldens' indexer_top_k seam)
            std::vector<int> ph((size_t) n * topk);
            dev::d2h(ph.data(), picks + (size_t) off * topk, ph.size() * sizeof(int));
            std::vector<float> pf(ph.begin(), ph.end());
            dev::Buf b(pf.size() * 4);
            dev::h2d(b.get(), pf.data(), pf.size() * 4);
            tap_((mtp_cells ? "mtp.indexer_top_k-" : "indexer_top_k-") + std::to_string(blk), b.as<float>(), pf.size());
        }
        if (L.f32_kv)
            ops::attn_f32(q + (size_t) off * nh * hd, static_cast<const float*>(st.kv),
                          static_cast<const float*>(st.kv_v), picks + (size_t) off * topk, n, nh, hd, topk,
                          o + (size_t) off * nh * hd);
        else if (st.split == 0)
            ops::mqa_i8(q + (size_t) off * nh * hd, reinterpret_cast<const std::int8_t*>(kvb), (long long) kv_row,
                        reinterpret_cast<const float*>(kvb + 2 * (size_t) hd), (long long) (kv_row / 4),
                        picks + (size_t) off * topk, n0, n, mc, opt_.mqa_splits, o + (size_t) off * nh * hd);
        else
            host_tier_attn(st, q + (size_t) off * nh * hd, picks + (size_t) off * topk, n0, n, mc,
                           o + (size_t) off * nh * hd);
    }
    if (B.sp_o) {
        float* const ys[1] = {y};
        const int64_t ld[1] = {0};
        B.sp_o->run(o, ys, ld, T);
    } else {
        ops::matmul(B.o, o, y, T);
    }
}

// N1.4: the picks' rows of a tiered kv part gathered into one compact buffer a tile of tokens - the host tier's
// rows staged from host memory, the VRAM window's gathered on the card - the picks renumbered into it, and the
// same attention over it: the same rows in the same pick order, so the same bits as the all-VRAM part.
void NcModel::host_tier_attn(const AttnSlot& st, const float* q, const int* picks, int n0, int n, const mqa::Config& mc,
                             float* o) {
    const size_t kv_row = layout_.kv_row();
    const int topk = mc.topk, hd = geo_.hd, nh = geo_.nh;
    const int ht = (int) (stages_[(size_t) cur_].plan.cap[A_HMAP] / (sizeof(int) * (size_t) topk));
    char* rows = static_cast<char*>(raw(A_HROWS, (size_t) ht * topk * kv_row));
    int* map_d = static_cast<int*>(raw(A_HMAP, (size_t) ht * topk * sizeof(int)));
    int* pairs_d = static_cast<int*>(raw(A_HSTAGE, (size_t) ht * topk * 2 * sizeof(int)));
    std::vector<int>& pk = ht_picks_;
    std::vector<int>& map = ht_map_;
    std::vector<int>& pairs = ht_pairs_;
    std::vector<char>& stage = ht_stage_;
    const char* host = static_cast<const char*>(st.kv_host);
    for (int t0 = 0; t0 < n; t0 += ht) {
        const int tt = std::min(ht, n - t0);
        pk.resize((size_t) tt * topk);
        dev::d2h(pk.data(), picks + (size_t) t0 * topk, pk.size() * sizeof(int));
        map.assign((size_t) tt * topk, 0);
        pairs.clear();
        stage.resize((size_t) tt * topk * kv_row);
        bool any_host = false;
        for (int t = 0; t < tt; ++t) {
            const int np = std::min(n0 + t0 + t + 1, topk);
            for (int i = 0; i < np; ++i) {
                const int j = t * topk + i, p = pk[(size_t) j];
                map[(size_t) j] = j;
                if (p < st.split) {
                    std::memcpy(stage.data() + (size_t) j * kv_row, host + (size_t) p * kv_row, kv_row);
                    any_host = true;
                } else {
                    pairs.push_back(j);
                    pairs.push_back((int) (p - st.split));
                }
            }
        }
        if (any_host) dev::h2d(rows, stage.data(), stage.size());
        if (!pairs.empty()) {
            dev::h2d(pairs_d, pairs.data(), pairs.size() * sizeof(int));
            ops::gather_rows(rows, st.kv, kv_row, pairs_d, (int) (pairs.size() / 2));
        }
        dev::h2d(map_d, map.data(), map.size() * sizeof(int));
        ops::mqa_i8(q + (size_t) t0 * nh * hd, reinterpret_cast<const std::int8_t*>(rows), (long long) kv_row,
                    reinterpret_cast<const float*>(rows + 2 * (size_t) hd), (long long) (kv_row / 4), map_d, n0 + t0,
                    tt, mc, opt_.mqa_splits, o + (size_t) t0 * nh * hd);
    }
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
    if (B.expert_li >= 0) {   // the lane's experts (the card has no rows for the type)
        MoeJob job;
        moe_start(B.index, routed, M, job);
        moe_finish(B.index, cur2, M, mo, job);
    } else {
        ops::moe_run(*B.moe, cur2, routed, (size_t) M, mo);
    }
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
        if (mtp_logits) {   // tiles of the planned logits rows (a 262K-wide row is 1 MB)
            const int lt = (int) stages_[(size_t) cur_].plan.cap[MT_LOG] / (int) (geo_.V * 4);
            float* lg = f(MT_LOG, (size_t) lt * geo_.V);
            for (int i0 = 0; i0 < M; i0 += lt) {
                const int n = std::min(lt, M - i0);
                head_mm(mh + (size_t) i0 * E, lg, n);
                dev::d2h(mtp_logits + (size_t) i0 * geo_.V, lg, (size_t) n * geo_.V * 4);
            }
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
// ---- N1.3: one MoE block's split run under the residency.  moe_start (before the mixer: the router reads the
// shortcut, which the block computes first): the front, then the lane - the picks the card's cache does not
// hold, from the RAM tier or the file tier - on a thread beside the mixer.  moe_finish: the lane joined, its
// slots in, the card's experts from the tables, the back.  The slot order and the sums are moe_run's.

namespace {
bool lane_rows(uint32_t t) { return t == moe::kTypeMXFP4 || moe::act_q8_K(t); }

// a read this wide streams its non-resident experts to the card (invented threshold: QFN streams every routed
// expert on a layer split; a decode step's few picks stay on the lane)
constexpr int kStreamMinRows = 64;
constexpr int kPinSlots = kStreamPinSlots;   // the pinned ring's experts (two halves of 4: one filling while one copies)

NcStreamStage& stream_stage(int dev) {
    static std::mutex mu;
    static std::unique_ptr<NcStreamStage> st[16];
    std::lock_guard<std::mutex> g(mu);
    if (dev < 0 || dev >= 16) throw std::runtime_error("nemochonk: card index past the stream stages");
    if (!st[dev]) st[dev] = std::make_unique<NcStreamStage>();
    return *st[dev];
}

// the lane's worker threads: half the host's (the other half is the mixer's and the rest of the box's)
int lane_threads() {
    static const int n = std::max(1, (int) std::thread::hardware_concurrency() / 2);
    return n;
}

// one pick on the lane: the up with its relu^2 clamp, the down into the slot (moe_cpu_lane's rows - bit for bit
// the core's - for its types, the core's own rows for Q8_0)
void lane_pick(const moe::Layer& L, const uint8_t* up, const uint8_t* dn, const float* x, float* slot) {
    const size_t lat = L.p.latent, fexp = L.p.ffn;
    if (!lane_rows(L.t_up) || !lane_rows(L.t_down)) {
        std::vector<float> a(fexp);
        moe::expert_up(L.t_up, up, lat, fexp, x, a.data(), L.p.clamp);
        moe::expert_down(L.t_down, dn, fexp, lat, a.data(), slot);
        return;
    }
    std::vector<int8_t> ac(std::max(lat, fexp));
    std::vector<float> ad(std::max(moe::act_blocks(L.t_up, lat), moe::act_blocks(L.t_down, fexp)) + 1), a(fexp);
    const int8_t* ap[1] = {ac.data()};
    const float* dp[1] = {ad.data()};
    moe::act_quant(L.t_up, x, lat, ac.data(), ad.data());
    float* yp[1] = {a.data()};
    moe::lane::up(L.t_up, up, lat, fexp, ap, dp, 1, yp, L.p.clamp, 0, (int) fexp);
    moe::act_quant(L.t_down, a.data(), fexp, ac.data(), ad.data());
    float* sp[1] = {slot};
    moe::lane::down(L.t_down, dn, fexp, lat, ap, dp, 1, sp, 0, (int) lat);
}
}  // namespace

void NcModel::moe_start(int blk, const float* sh, int T, MoeJob& j) {
    const Weights::Blk& B = w_->blk[(size_t) blk];
    const moe::Layer& L = ops::moe_layer(*B.moe);
    const size_t k = L.p.top_k, lat = L.p.latent;
    j.stream_tab = nullptr;
    j.on_card = false;
    // QFN's step: routing on the card, no host round trip, when every expert of the layer is in VRAM (any T)
    if (dev::on_device() && ops::moe_routes_on_card() && !tap_ && experts_->layer(B.expert_li).cache &&
        experts_->layer_resident(B.expert_li)) {
        ops::moe_front(*B.moe, sh, (size_t) T, nullptr, nullptr);
        j.on_card = true;
        j.any_lane = false;
        return;
    }
    j.ids.resize((size_t) T * k);
    j.latent.resize((size_t) T * lat);
    j.slots.assign((size_t) T * k * lat, 0.0f);
    ops::moe_front(*B.moe, sh, (size_t) T, j.ids.data(), j.latent.data());
    if (tap_) {   // the picks as floats (the goldens' ffn_moe_topk seam)
        std::vector<float> pf(j.ids.begin(), j.ids.end());
        dev::Buf b(pf.size() * 4);
        dev::h2d(b.get(), pf.data(), pf.size() * 4);
        tap_((B.mtp ? "mtp.ffn_moe_topk-" : "ffn_moe_topk-") + std::to_string(blk), b.as<float>(), pf.size());
    }
    const int li = B.expert_li;
    experts_->note_use(li, j.ids.data(), j.ids.size());
    j.any_lane = false;
    for (int32_t e : j.ids) j.any_lane |= !experts_->in_vram(li, e);
    if (!j.any_lane) return;
    if (T >= kStreamMinRows && dev::on_device() && experts_->layer(li).cache && stream_in(li, T, j)) return;
    auto work = [this, li, &L, &j, k, lat, T] {
        try {
            // the lane's picks grouped by expert: each expert's rows read once, its picks up to kMaxN a call, the
            // experts spread over worker threads (every pick writes its own slot - the same numbers as one by one)
            std::vector<std::vector<int>> by_e(L.p.experts);
            std::vector<int> order;
            for (size_t i = 0; i < (size_t) T * k; ++i) {
                const int e = j.ids[i];
                if (experts_->in_vram(li, e)) continue;
                if (by_e[(size_t) e].empty()) order.push_back(e);
                by_e[(size_t) e].push_back((int) i);
            }
            std::atomic<size_t> next{0};
            std::mutex emu;
            std::exception_ptr werr;
            const bool rows = lane_rows(L.t_up) && lane_rows(L.t_down);
            const size_t fexp = L.p.ffn;
            auto worker = [&] {
                try {
                    std::vector<uint8_t> stage;
                    const size_t nb = std::max(moe::act_blocks(L.t_up, lat), moe::act_blocks(L.t_down, fexp)) + 1;
                    std::vector<int8_t> ac((size_t) moe::lane::kMaxN * std::max(lat, fexp));
                    std::vector<float> ad((size_t) moe::lane::kMaxN * nb), a((size_t) moe::lane::kMaxN * fexp);
                    for (size_t oi; (oi = next.fetch_add(1)) < order.size();) {
                        const int e = order[oi];
                        const uint8_t *up = nullptr, *dn = nullptr;
                        experts_->host_rows(li, e, stage, &up, &dn);
                        const std::vector<int>& its = by_e[(size_t) e];
                        if (!rows) {
                            for (int i : its)
                                lane_pick(L, up, dn, j.latent.data() + (i / k) * lat, j.slots.data() + (size_t) i * lat);
                            continue;
                        }
                        for (size_t g0 = 0; g0 < its.size(); g0 += moe::lane::kMaxN) {
                            const int nt = (int) std::min<size_t>(moe::lane::kMaxN, its.size() - g0);
                            const int8_t* ap[moe::lane::kMaxN];
                            const float* dp[moe::lane::kMaxN];
                            float* yp[moe::lane::kMaxN];
                            for (int q = 0; q < nt; ++q) {
                                const int i = its[g0 + (size_t) q];
                                int8_t* c = ac.data() + (size_t) q * std::max(lat, fexp);
                                float* d = ad.data() + (size_t) q * nb;
                                moe::act_quant(L.t_up, j.latent.data() + (size_t) (i / k) * lat, lat, c, d);
                                ap[q] = c, dp[q] = d, yp[q] = a.data() + (size_t) q * fexp;
                            }
                            moe::lane::up(L.t_up, up, lat, fexp, ap, dp, nt, yp, L.p.clamp, 0, (int) fexp);
                            for (int q = 0; q < nt; ++q) {
                                moe::act_quant(L.t_down, yp[q], fexp, const_cast<int8_t*>(ap[q]),
                                               const_cast<float*>(dp[q]));
                                yp[q] = j.slots.data() + (size_t) its[g0 + (size_t) q] * lat;
                            }
                            moe::lane::down(L.t_down, dn, fexp, lat, ap, dp, nt, yp, 0, (int) lat);
                        }
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> g(emu);
                    if (!werr) werr = std::current_exception();
                }
            };
            const int nw = (int) std::min<size_t>(order.size(), (size_t) lane_threads());
            std::vector<std::thread> pool;
            for (int w = 1; w < nw; ++w) pool.emplace_back(worker);
            worker();
            for (auto& t : pool) t.join();
            if (werr) std::rethrow_exception(werr);
        } catch (...) {
            j.err = std::current_exception();
        }
    };
    if (opt_.overlap) j.lane = std::thread(work);
    else work();
}

bool NcModel::stream_in(int li, int T, MoeJob& j) {
    const NcExperts::Layer& EL = experts_->layer(li);
    std::vector<int> order;
    {
        std::vector<char> seen(EL.n, 0);
        for (int32_t e : j.ids)
            if (!experts_->in_vram(li, e) && !seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                order.push_back(e);
            }
    }
    const int64_t cap = stream_cap(EL.dev);
    if (cap >= 0 && (int64_t) order.size() > cap) return false;   // (the booked stage; past it the CPU lane)
    const size_t ee = EL.up_e + EL.down_e;
    NcStreamStage& ss = stream_stage(EL.dev);
    const int b = ss.turn;
    try {   // the buffers on the layer's card, grown here (a refused allocation keeps the CPU lane)
        dev::OnDevice on(EL.dev);
        if (!ss.stream) ss.stream = dev::stream_new();
        if (ss.stage[b].size() < order.size() * ee) ss.stage[b] = dev::Buf(order.size() * ee);
        if (ss.tab[b].size() < 2 * EL.n * sizeof(void*)) ss.tab[b] = dev::Buf(2 * EL.n * sizeof(void*));
        if (ss.pin_bytes < kPinSlots * ee) {
            dev::free_pinned(ss.pin);
            ss.pin = nullptr;
            ss.pin_bytes = 0;
            ss.pin = dev::host_pinned(kPinSlots * ee);
            ss.pin_bytes = kPinSlots * ee;
        }
    } catch (const std::exception&) {
        return false;
    }
    ss.turn ^= 1;
    j.any_lane = false;   // every pick on the card
    uint8_t* stage = ss.stage[b].as<uint8_t>();
    uint8_t* tabd = ss.tab[b].as<uint8_t>();
    j.stream_tab = reinterpret_cast<const uint8_t* const*>(tabd);
    (void) T;
    // the copies on a thread beside the mixer: host bytes -> the pinned ring (half by half) -> the stage
    std::exception_ptr* err = &j.err;
    j.lane = std::thread([this, li, &EL, &ss, order = std::move(order), stage, tabd, ee, err] {
        try {
            dev::OnDevice on(EL.dev);
            std::vector<const uint8_t*> tab = experts_->host_tab(li);
            std::vector<uint8_t> fstage;
            uint8_t* pin = static_cast<uint8_t*>(ss.pin);
            const int half = kPinSlots / 2;
            for (size_t q0 = 0, h = 0; q0 < order.size(); q0 += (size_t) half, h ^= 1) {
                if (q0 >= 2 * (size_t) half) dev::stream_sync(ss.stream);   // this half's last copies landed
                const size_t nq = std::min<size_t>((size_t) half, order.size() - q0);
                for (size_t q = 0; q < nq; ++q) {
                    const int e = order[q0 + q];
                    const uint8_t *up = nullptr, *dn = nullptr;
                    experts_->host_rows(li, e, fstage, &up, &dn);
                    uint8_t* slot = pin + (h * (size_t) half + q) * ee;
                    std::memcpy(slot, up, EL.up_e);
                    std::memcpy(slot + EL.up_e, dn, EL.down_e);
                    uint8_t* dst = stage + (q0 + q) * ee;
                    dev::h2d_async(dst, slot, ee, ss.stream);
                    tab[(size_t) e] = dst;
                    tab[EL.n + (size_t) e] = dst + EL.up_e;
                }
            }
            dev::stream_sync(ss.stream);
            dev::h2d(tabd, tab.data(), tab.size() * sizeof(void*));
        } catch (...) {
            *err = std::current_exception();   // moe_finish rethrows
        }
    });
    return true;
}

void NcModel::moe_finish(int blk, const float* fin, int T, float* y, MoeJob& j) {
    const Weights::Blk& B = w_->blk[(size_t) blk];
    if (j.lane.joinable()) j.lane.join();
    if (j.err) std::rethrow_exception(j.err);
    const int li = B.expert_li;
    auto experts = [&] {
        if (experts_->ep(li))
            ops::moe_experts_ep(*B.moe, (size_t) T, experts_->up_tab(li), experts_->down_tab(li),
                                experts_->layer(li).dev, experts_->layer(li).far_dev, experts_->far_up_tab(li),
                                experts_->far_down_tab(li), experts_->far_up_on_owner(li));
        else
            ops::moe_experts(*B.moe, (size_t) T, experts_->up_tab(li), experts_->down_tab(li));
    };
    if (j.on_card) {
        experts();
        ops::moe_back(*B.moe, fin, (size_t) T, y);
        return;
    }
    if (j.stream_tab) {   // a streamed read: every pick on the card through the read's tables
        const size_t n = experts_->layer(B.expert_li).n;
        ops::moe_experts(*B.moe, (size_t) T, j.stream_tab, j.stream_tab + n);
        ops::moe_back(*B.moe, fin, (size_t) T, y);
        return;
    }
    if (j.any_lane) ops::moe_put_slots(*B.moe, (size_t) T, j.slots.data());
    if (experts_->layer(B.expert_li).cache)   // a lane-only layer (no card rows for its type) has none here
        experts();
    ops::moe_back(*B.moe, fin, (size_t) T, y);
}

namespace {
std::atomic<uint64_t> g_kscratch_gen{0};
thread_local uint64_t t_kscratch_gen = ~0ull;   // the bind this thread last reserved for
}  // namespace

void NcModel::reserve_kernel_scratch() {
    if (!dev::on_device()) return;
    if (!kscratch_gen_) kscratch_gen_ = ++g_kscratch_gen;
    if (t_kscratch_gen == kscratch_gen_) return;
    for (const StageRt& st : stages_)
        if (!ops::kernel_scratch_reserve(st.dev, st.ks))
            throw std::runtime_error("nemochonk: the kernels' scratch (" + std::to_string(st.kscratch >> 20) +
                                     " MiB) does not fit on card " + std::to_string(st.dev));
    t_kscratch_gen = kscratch_gen_;
}

void NcModel::pass(std::vector<Row>& rows, const int32_t* tokens, int T, bool window, float*, bool,
                   float* mtp_logits) {
    reserve_kernel_scratch();
    const int64_t E = geo_.E, S = geo_.S;
    const double eps = geo_.eps;
    const Weights& W = *w_;
    to_stage(0);
    float* x0 = f(S_EMB, (size_t) T * E);
    float* streams = f(S_STREAMS, (size_t) T * S * E);
    float* mid = f(S_MID, (size_t) T * S * E);
    embed(tokens, T, x0);
    dev::zero(mid, (size_t) T * S * E * 4);
    k::hc_write(mid, stages_[0].zero_mix, stages_[0].ones, x0, streams, T, S, E, nullptr);   // the embedding on every stream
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
        const int sb = place_.stage_of_block(B.index);
        if (sb != cur_) {   // the stage hand-off: the three streams to the next card (nc_comm.hpp, exec's link)
            if (sb != cur_ + 1) throw std::runtime_error("nemochonk: the placement's stages are not in block order");
            const float* src = streams;
            to_stage(sb);
            float* dst = f(S_STREAMS, (size_t) T * S * E);
            handoffs_[(size_t) cur_ - 1]->move(dst, src, (size_t) T * S * E * 4);
            streams = dst;
            mid = f(S_MID, (size_t) T * S * E);
            cur = f(S_CUR, (size_t) T * E);
            sh = f(S_SHORT, (size_t) T * E);
            fin = f(S_FIN, (size_t) T * E);
            y = f(S_Y, (size_t) T * E);
        }
        k::hc_read_norm(streams, B.attn_read, B.attn_norm, cur, T, S, E, eps, k::MmAct::None, nullptr);
        if (B.ffn == 'm')
            k::hc_read_norm(streams, B.moe_read, B.pre_exp_norm, sh, T, S, E, eps, k::MmAct::None, nullptr);
        if (tap_) tap_("pre_attn_norm-" + std::to_string(B.index), cur, (size_t) T * E);
        MoeJob job;
        if (B.expert_li >= 0) moe_start(B.index, sh, T, job);
        struct Join {   // a throw in the mixer still joins the lane
            MoeJob& j;
            ~Join() {
                if (j.lane.joinable()) j.lane.join();
            }
        } join{job};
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
        if (B.expert_li >= 0) {
            moe_finish(B.index, fin, T, y, job);
        } else if (B.ffn == 'm') {
            ops::moe_run(*B.moe, fin, sh, (size_t) T, y);
        } else {
            float* up = f(S_UP, (size_t) T * B.up.out);
            const int64_t ld0[1] = {0};
            if (B.sp_up) {
                float* const ys[1] = {up};
                B.sp_up->run(fin, ys, ld0, T);
            } else {
                ops::matmul(B.up, fin, up, T);
            }
            k::ffn_relu2_clamp(up, (size_t) T * B.up.out, 16.0f, nullptr);
            if (B.sp_down) {
                float* const ys[1] = {y};
                B.sp_down->run(up, ys, ld0, T);
            } else {
                ops::matmul(B.down, up, y, T);
            }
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

bool NcModel::pair_split_on() {
    const char* e = std::getenv("NEMOCHONK_PAIR_SPLIT");
    return dev::on_device() && !(e && e[0] == '0');
}

bool NcModel::ep_on() {
    const char* e = std::getenv("NEMOCHONK_EP");
    return pair_split_on() && !(e && e[0] == '0');
}

bool NcModel::head_split_on(uint32_t head_type) {
    return dev::on_device() && ops::mat_supported(head_type) && !std::getenv("NEMOCHONK_HEAD_ONE");
}

// the head over n rows of h (on the current stage's card) into lg (any card or the host): the split parts each
// take h's tile over the link and write their vocab columns of lg
void NcModel::head_mm(const float* h, float* lg, int n) {
    Weights& W = *w_;
    if (W.head_parts.empty()) {
        ops::matmul(W.head, h, lg, n);
        return;
    }
    const int64_t E = geo_.E, V = geo_.V;
    const int sd = stages_[(size_t) cur_].dev;
    if (sd < 0 || sd >= 16) throw std::runtime_error("nemochonk: head card past 16");
    // event-ordered over the cards' null streams (no host wait): each part reads the h tile over P2P / the
    // driver's bounce, computes its vocab rows, sends them back; the calling card scatters them into lg
    if (!W.head_ev[sd]) W.head_ev[sd] = dev::event_new(sd);
    for (Weights::HeadPart& p : W.head_parts) {
        if (p.dev != sd && !p.ev) p.ev = dev::event_new(p.dev);
        if (p.dev != sd && !p.back[sd].get()) {
            dev::OnDevice on(sd);
            p.back[sd] = dev::Buf((size_t) kHeadTile * (size_t) p.m.out * 4);
        }
    }
    for (int i0 = 0; i0 < n; i0 += kHeadTile) {
        const int nn = std::min(kHeadTile, n - i0);
        const float* src = h + (size_t) i0 * E;
        dev::event_record(W.head_ev[sd]);
        for (Weights::HeadPart& p : W.head_parts) {
            if (p.dev == sd) continue;
            dev::OnDevice on(p.dev);
            dev::stream_wait_event(W.head_ev[sd]);
            dev::peer_async(p.h.get(), p.dev, src, sd, (size_t) nn * E * 4);
            ops::matmul(p.m, p.h.as<const float>(), p.lg.as<float>(), nn);
            dev::peer_async(p.back[sd].get(), sd, p.lg.get(), p.dev, (size_t) nn * p.m.out * 4);
            dev::event_record(p.ev);
        }
        for (Weights::HeadPart& p : W.head_parts) {
            if (p.dev != sd) continue;
            ops::matmul(p.m, src, p.lg.as<float>(), nn);
            const ops::ScatterSeg sg{lg + (size_t) i0 * V + p.row0, V, p.m.out};
            ops::scatter_segs(p.lg.as<const float>(), &sg, 1, nn);
        }
        for (Weights::HeadPart& p : W.head_parts) {
            if (p.dev == sd) continue;
            dev::stream_wait_event(p.ev);
            const ops::ScatterSeg sg{lg + (size_t) i0 * V + p.row0, V, p.m.out};
            ops::scatter_segs(p.back[sd].as<const float>(), &sg, 1, nn);
        }
    }
}

void NcModel::head_into(const float* h, float* out, int n) {
    if (n <= 0) return;
    const int od = dev::ptr_device(out), sd = stages_[(size_t) cur_].dev;
    if (od < 0 || od == sd) {   // (the split head's parts scatter on this card: a window elsewhere goes the copy way)
        head_mm(h, out, n);
        if (od < 0 && dev::on_device()) dev::sync();   // a host window (tests, the run tool): the rows are read next
        return;
    }
    // the window is on another card (a layer split ends on the last stage's): the head on this card would write
    // through a pointer it cannot reach - the illegal access the 4-card read hit
    const int64_t V = geo_.V;
    const int lt = (int) (stages_[(size_t) cur_].plan.cap[S_LOG] / (size_t) (V * 4));
    if (lt < 1) throw std::runtime_error("nemochonk: the last stage has no logits rows planned");
    float* lg = f(S_LOG, (size_t) lt * V);
    for (int i0 = 0; i0 < n; i0 += lt) {
        const int nn = std::min(lt, n - i0);
        head_mm(h + (size_t) i0 * geo_.E, lg, nn);
        dev::d2d_peer(out + (size_t) i0 * V, od, lg, sd, (size_t) nn * V * 4);
    }
}

// ----------------------------------------------------------------------------------------------- the calls
sm::Status NcModel::prefill(const sm::SeqView& row, std::span<const int32_t> chunk, sm::ReadCtx& ctx) {
    if (!bound_) return sm::Status::fail("nemochonk: prefill before bind");
    if (chunk.empty()) return {};
    try {
        stage_scratch(&ctx.scratch);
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
                head_into(f(S_H, 0) + (size_t) (n - 1) * geo_.E, const_cast<float*>(ctx.logits->rows), 1);
        }
        return {};
    } catch (const std::exception& e) {
        return sm::Status::fail(std::string("nemochonk prefill: ") + e.what());
    }
}

sm::Status NcModel::prefill_logits(const sm::SeqView& row, std::span<const int32_t> chunk,
                                   std::vector<float>& logits, std::vector<float>* mtp_logits,
                                   const std::vector<int64_t>* keep) {
    if (!bound_) return sm::Status::fail("nemochonk: prefill before bind");
    logits.clear();
    if (mtp_logits) mtp_logits->clear();
    try {
        stage_scratch(nullptr);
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
            const int lt = (int) stages_[(size_t) cur_].plan.cap[S_LOG] / (int) (V * 4);
            float* lg = f(S_LOG, (size_t) lt * V);
            const float* h = f(S_H, 0);
            if (!keep) {
                const size_t at = logits.size();
                logits.resize(at + (size_t) n * V);
                for (int i0 = 0; i0 < n; i0 += lt) {   // tiles of the planned logits rows
                    const int nn = std::min(lt, n - i0);
                    head_mm(h + (size_t) i0 * geo_.E, lg, nn);
                    dev::d2h(logits.data() + at + (size_t) i0 * V, lg, (size_t) nn * V * 4);
                }
            } else {   // the kept rows of this pass: runs of consecutive positions, tiled like the full dump
                const int64_t p0 = sv.pos;
                auto it = std::lower_bound(keep->begin(), keep->end(), p0);
                while (it != keep->end() && *it < p0 + n) {
                    const int i0 = (int) (*it - p0);
                    int nn = 1;
                    while (nn < lt && it + nn != keep->end() && *(it + nn) == *it + nn && i0 + nn < n) ++nn;
                    const size_t at = logits.size();
                    logits.resize(at + (size_t) nn * V);
                    head_mm(h + (size_t) i0 * geo_.E, lg, nn);
                    dev::d2h(logits.data() + at, lg, (size_t) nn * V * 4);
                    it += nn;
                }
            }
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
        stage_scratch(&step.scratch);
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
            head_into(h, const_cast<float*>(lw.rows), T);
        } else {
            for (int r = 0; r < R; ++r) head_into(h + (size_t) r * w * geo_.E, const_cast<float*>(lw.cell_at(r, 0)), w);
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
        stage_scratch(nullptr);
        to_stage((int) stages_.size() - 1);
        Row r;
        sm::Status st = bind_view(layout_, row.kv, r.v, &part_devs_);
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
            head_mm(mh, lg, 1);
            int best = 0;
            if (q || logits || !dev::on_device()) {
                dev::d2h(lh.data(), lg, (size_t) V * 4);
                for (int i = 1; i < V; ++i)
                    if (lh[(size_t) i] > lh[(size_t) best]) best = i;
            } else {   // the pick on the card: 4 bytes back, not the 1 MB row
                if (!argmax_d_.get()) argmax_d_ = dev::Buf(256);   // on the drafter's card (the last stage's)
                ops::argmax_rows(lg, V, 1, argmax_d_.as<int32_t>());
                int32_t b = 0;
                dev::d2h(&b, argmax_d_.get(), 4);
                best = b;
            }
            tokens.push_back(best);
            if (q) {   // the draft's probability only when asked (262K exps on the host: ~2.6 ms a token)
                double z = 0;
                for (int i = 0; i < V; ++i) z += std::exp((double) lh[(size_t) i] - (double) lh[(size_t) best]);
                q->push_back((float) (1.0 / z));
            }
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
// The host's sized expert cache (ModelConfig::cache_slots, one entry per cfg.devices entry; -1 every slot): a
// card short of its experts turns the residency on with that card's slots, the read's streamed experts capped at
// the stage the placement booked (nc_place.hpp kStreamCap).
NcOptions options_of(const sm::ModelConfig& cfg) {
    NcOptions o;
    bool partial = false;
    for (size_t i = 0; i < cfg.cache_slots.size() && i < cfg.devices.size(); ++i)
        if (cfg.cache_slots[i] >= 0) {
            partial = true;
            // (the pool's last chunk holds only the cap's slots: any count)
            o.res.vram_per_card.emplace_back(cfg.devices[i], cfg.cache_slots[i]);
        }
    if (partial) {
        o.residency = true;
        o.res.stream_cap = kStreamCap;
        for (size_t i = 0; i < cfg.stream_width.size() && i < cfg.devices.size(); ++i)
            if (cfg.stream_width[i] >= 0) o.res.stream_per_card.emplace_back(cfg.devices[i], cfg.stream_width[i]);
    }
    return o;
}

std::vector<uint64_t> serving_balance(const sm::ModelConfig& cfg, const loader::Geometry& g) {
    if (cfg.devices.size() <= 1) return {};
    const int64_t ctx = cfg.max_context > 0 ? cfg.max_context : g.context;
    return state_balance(g, ctx, std::max(1, cfg.parallel), 32768, 1 + 3);   // (32768: host_main's kAutoWindow; 3: kMaxDraftDepth)
}

std::unique_ptr<sm::Model> make_model(const sm::ModelConfig& cfg) {
    return std::make_unique<NcModel>(cfg, options_of(cfg));
}

void NcModel::quiet() {
    if (experts_) experts_->refill();   // the residency's quiet point: the hottest misses into the coldest slots
}

// book as used: the expert cache gives way to a conversation's growth (whole 32-slot chunks, coldest first:
// NcExperts::give_vram, the rank-7 give-way QFN's planner orders after the RAM tier) and takes the room back at a
// quiet point (take_vram, then refill() fills the regrown slots hottest first)
// (in the plan's units: a slot as describe() booked it, its bytes + its share of a chunk's rounding - nc_spec.hpp's
// cache_slot_bytes - so the host's budget moves by what it booked for the slots)
// The stream stage the host sized to the card's shortfall widens with it (the most misses one layer can have, at
// most kStreamCap): a give-way that leaves the card shorter than its stage gives the widening too, and returns
// the rest (the stage itself grows in stream_in, on the next read that streams that many).
int64_t NcModel::stream_cap(int dev) const {
    for (const auto& [d, w] : stream_w_)
        if (d == dev) return w;
    return opt_.res.stream_cap;
}

uint64_t NcModel::give_way(int dev, uint64_t bytes) {
    const size_t sb = experts_ ? experts_->slot_bytes(dev) : 0;
    if (!sb) return 0;
    const uint64_t booked = sb + (2ull << 20) / kExpertChunk;
    std::pair<int, int64_t>* sw = nullptr;
    for (auto& x : stream_w_)
        if (x.first == dev) sw = &x;
    const int64_t short_now = experts_->cacheable(dev) - experts_->live_slots(dev);
    // (one more chunk short widens the stage by up to its slots; two turns of a slot per width, their rounding)
    const int64_t w_next = sw ? std::min<int64_t>(kStreamCap, std::max<int64_t>(sw->second, short_now + kExpertChunk)) : 0;
    const uint64_t widen = sw && w_next > sw->second ? (uint64_t) (w_next - sw->second) * 2 * sb + 2 * (2ull << 20) : 0;
    const size_t got = experts_->give_vram(dev, (size_t) ((bytes + widen + booked - 1) / booked * sb));
    const uint64_t gave = got / sb * booked;
    if (!sw || !got) return gave;
    const int64_t w = std::min<int64_t>(kStreamCap, std::max<int64_t>(sw->second, experts_->cacheable(dev) -
                                                                                     experts_->live_slots(dev)));
    const uint64_t used = (uint64_t) (w - sw->second) * 2 * sb;
    sw->second = w;
    return gave > used ? gave - used : 0;
}

// the given chunks back (take_vram; quiet()'s refill fills them, a bounded number a call), and the stage narrows
// again to what the card is still short (its buffers released, regrown on the next read that streams)
uint64_t NcModel::take_back(int dev, uint64_t bytes) {
    const size_t sb = experts_ ? experts_->slot_bytes(dev) : 0;
    if (!sb) return 0;
    const uint64_t booked = sb + (2ull << 20) / kExpertChunk;
    std::pair<int, int64_t>* sw = nullptr;
    int64_t base = -1;
    for (auto& x : stream_w_)
        if (x.first == dev) sw = &x;
    for (const auto& x : opt_.res.stream_per_card)
        if (x.first == dev) base = x.second;
    const uint64_t widened = sw && sw->second > base ? (uint64_t) (sw->second - base) * 2 * sb : 0;
    const size_t got = experts_->take_vram(dev, (size_t) ((bytes + widened) / booked * sb));
    uint64_t took = got / sb * booked;
    if (sw && got) {
        const int64_t w = std::min<int64_t>(sw->second, std::max<int64_t>(base, experts_->cacheable(dev) -
                                                                                   experts_->live_slots(dev)));
        if (w < sw->second) {
            const uint64_t freed = (uint64_t) (sw->second - w) * 2 * sb;
            sw->second = w;
            dev::OnDevice on(dev);
            dev::sync();
            NcStreamStage& ss = stream_stage(dev);
            ss.stage[0] = dev::Buf();
            ss.stage[1] = dev::Buf();
            took = took > freed ? took - freed : 0;
        }
    }
    return took;
}

}  // namespace nemochonk::model
