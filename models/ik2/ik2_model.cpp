// models/ik2/ik2_model.cpp - see ik2_model.hpp. A build without the engine (no CUDA or HIP) declares and plans; bind()
// refuses there.
#include "ik2/ik2_model.hpp"

#include "saguaro/mem/host_book.hpp"

#include "ik2_lookup.hpp"
#include "ik2_spark.hpp"

#include <algorithm>

namespace saguaro::model::ik2 {

Ik2Model::Ik2Model(const ModelConfig& cfg) : cfg_(cfg) {
    try {
        if (read_geometry(cfg.pack, geo_, why_)) why_ = layout_of(cfg, geo_, tp_), ctx_ = context_of(cfg, geo_);
    } catch (const std::exception& e) {
        why_ = std::string("reading ") + cfg.pack + ": " + e.what();
    }
    // The drafters (docs/design/IK2-ON-HOST.md unit 2): the host asks them only with --draft above 0 (off by
    // default - off until measured). The prompt lookup's width is the verify window's: kWindowMax - 1 drafts.
    if (cfg.drafter) {
        lookup_ = std::make_unique<LookupDrafter>(::ik2::host::kWindowMax - 1, (size_t) std::max<int64_t>(1, ctx_));
        if (!cfg.mtp_pack.empty()) spark_ = std::make_unique<SparkDrafter>();
    }
}

Status Ik2Model::bind([[maybe_unused]] const BindInput& in) {
    if (!why_.empty()) return Status::fail("ik2: " + why_);
    if (bound_) return {};
#ifdef IK2_MODEL_ENGINE
    ::ik2::host::Config c;
    c.model = cfg_.pack, c.ctx = (int) ctx_, c.chunk = kChunk, c.tp = tp_;
    // The DSpark drafter (ik2_spark.hpp): named by mtp_pack, loaded with the engine (Config::draft). Not on a
    // pair: the engine's --draft is one GPU only ("a drafter's state is one conversation's" - the load's own rule,
    // which it dies on past one GPU), so the family does not name one there and the prompt lookup serves.
    c.draft = tp_ == 1 ? cfg_.mtp_pack : std::string();
    std::string err;
    const ModelSpec s = describe(geo_, cfg_);
    c.keep = (size_t) host_keep(s, 0, ctx_, cfg_.parallel);
    if (!ram_for_experts(cfg_, geo_, s, err)) return Status::fail("ik2: " + err);   // (before the card takes any weights)
    if (tp_ == 1) {
        if (!cfg_.cache_slots.empty() && cfg_.cache_slots[0] >= 0 && s.placement && !s.placement->devices.empty())
            c.cache_gb = (double) cfg_.cache_slots[0] * (double) s.placement->devices[0].cache_slot_bytes / 1073741824.0;
        const uint64_t need = s.placement ? s.placement->expert_ram_bytes : 0;
        c.experts = [this, need, ledger = in.ram ? in.ram->ledger : nullptr](std::vector<::ik2::host::HostLayer>& out, std::string& why) {
            if (cfg_.expert_ram_bytes >= 0 && (uint64_t) cfg_.expert_ram_bytes < need) {   // (nothing here reads the drive)
                why = "the experts past the card need " + std::to_string(need >> 20) + " MiB of RAM, the plan has " +
                      std::to_string(cfg_.expert_ram_bytes >> 20) + " MiB for them";
                return false;
            }
            if (!experts_.open(cfg_.pack, geo_, why, nullptr, ledger)) return false;
            out = experts_.layers();
            return true;
        };
    }
    if (!::ik2::host::load(c, err)) return Status::fail("ik2: " + err);
    bound_ = true;
    return {};
#else
    return Status::fail("ik2: this build has no Inkling 2 kernels (it needs CUDA or HIP; the Metal engine is a later unit)");
#endif
}

Status Ik2Model::run(std::span<const SeqView> rows, std::span<const int32_t> tokens, sample::LogitsWindow* w,
                     const std::atomic<bool>* stop) {
    if (!bound_) return Status::fail("ik2: not bound");
    if (rows.empty() || tokens.empty() || tokens.size() % rows.size()) return Status::fail("ik2: a call without tokens for its rows");
    for (int32_t t : tokens)
        if (t < 0 || t >= geo_.c.n_vocab) return Status::fail("ik2: token " + std::to_string(t) + " is outside the vocabulary");
    if (w && (!w->rows || w->n_rows < (int) rows.size() || (rows.size() > 1 && w->width != 1) || w->vocab != geo_.c.n_vocab))
        return Status::fail("ik2: the logits window does not fit the step");
    const size_t n = tokens.size() / rows.size();
    std::vector<std::vector<::ik2::host::VisitState>> st;
    std::string err;
    for (const SeqView& r : rows) {
        if (r.pos < 0) return Status::fail("ik2: a negative position");
        st.push_back(visit_states(geo_, tp_, ctx_, r.kv, r.pos + (int64_t) n, err));
        if (st.back().empty()) return Status::fail(err);
    }
    Status s;
#ifdef IK2_MODEL_ENGINE
    std::vector<::ik2::host::Row> hr;
    for (size_t r = 0; r < rows.size(); ++r) {
        ::ik2::host::Row h;
        h.st = &st[r], h.tokens = tokens.data() + r * n, h.n = (int) n, h.pos = rows[r].pos, h.conv = rows[r].conv;
        hr.push_back(h);
    }
    const int dev = w && w->where == sample::Where::kDevice ? 0 : -1;
    for (size_t at = 0; at < hr.size(); at += ::ik2::host::kMaxRows) {
        const size_t k = std::min<size_t>(::ik2::host::kMaxRows, hr.size() - at);
        int64_t done = 0;
        if (!::ik2::host::forward({hr.data() + at, k}, w ? const_cast<float*>(w->cell_at((int) at, 0)) : nullptr, dev, stop, done, err))
            return Status::fail("ik2: " + err);
        s.done += done;
        if (done < (int64_t) (k * n)) break;
    }
    s.stopped = s.done < (int64_t) tokens.size();
#else
    (void) stop;
#endif
    return s;
}

Status Ik2Model::prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    if (!ctx.pictures.empty()) return Status::fail("ik2: pictures are not on the host path yet");
    return run({&row, 1}, chunk, ctx.logits, stop_);
}

Status Ik2Model::decode(const Step& step, StepOut& out) {
    if (step.rows.empty() || step.tokens.size() < step.rows.size()) return Status::fail("ik2: a step without a token a row");
    // (no stop flag: the host samples every row of a step that returns ok, so a step is whole or fails)
    if (step.shape.width == 1) return run(step.rows, step.tokens.first(step.rows.size()), &out.logits, nullptr);
    return run_window(step, out);
}

// A decode step of width > 1 (a verify window): see ik2_model.hpp's run_window.
Status Ik2Model::run_window(const Step& step, StepOut& out) {
    if (!bound_) return Status::fail("ik2: not bound");
    const size_t R = step.rows.size();
    const int W = step.shape.width;
    if (W < 2 || W > ::ik2::host::kWindowMax)
        return Status::fail("ik2: a verify window of " + std::to_string(W) + " tokens, the block path takes 2 .. " +
                            std::to_string(::ik2::host::kWindowMax));
    if (step.tokens.size() < R * (size_t) W) return Status::fail("ik2: a step without a token a row");
    for (size_t i = 0; i < R * (size_t) W; ++i) {
        const int32_t t = step.tokens[i];
        if (t < 0 || t >= geo_.c.n_vocab) return Status::fail("ik2: token " + std::to_string(t) + " is outside the vocabulary");
    }
    sample::LogitsWindow* w = &out.logits;
    if (!w->rows || w->n_rows < (int) R || w->width != W || w->vocab != geo_.c.n_vocab)
        return Status::fail("ik2: the logits window does not fit the step");
    // every row's conversation state and its last window's position (the draft_meta part, host memory)
    std::vector<std::vector<::ik2::host::VisitState>> st;
    std::vector<const DraftMeta*> metas;
    std::string err;
    st.reserve(R), metas.reserve(R);
    for (const SeqView& r : step.rows) {
        if (r.pos < 0) return Status::fail("ik2: a negative position");
        if (r.kv.parts.size() < (size_t) kPartsPerMember)
            return Status::fail("ik2: the conversation does not have this layout's state parts");
        const PartView& mp = r.kv.parts[kPartsPerMember - 1];   // member 0's draft_meta (the window is the conversation's)
        if (!mp.host.base || mp.host.bytes < kDraftMetaBytes) return Status::fail("ik2: the conversation has no draft_meta");
        st.push_back(visit_states(geo_, tp_, ctx_, r.kv, r.pos + (int64_t) W, err));
        if (st.back().empty()) return Status::fail(err);
        metas.push_back((const DraftMeta*) mp.host.base);
    }
    std::vector<::ik2::host::Row> hr;
    hr.reserve(R);
    for (size_t r = 0; r < R; ++r) {
        ::ik2::host::Row h;
        h.st = &st[r], h.tokens = step.tokens.data() + r * (size_t) W, h.n = W, h.pos = step.rows[r].pos;
        h.win_base = metas[r]->win_base, h.win_n = metas[r]->win_n, h.conv = step.rows[r].conv;
        hr.push_back(h);
    }
    Status s;
#ifdef IK2_MODEL_ENGINE
    const int dev = w->where == sample::Where::kDevice ? 0 : -1;
    int64_t done = 0;
    if (!::ik2::host::window(hr, const_cast<float*>(w->rows), dev, done, err)) return Status::fail("ik2: " + err);
    s.done = done;
    if (done < (int64_t) (R * (size_t) W)) {
        s.stopped = true;   // (the engine stopped: the rows it did not reach keep their last window)
        // (the rows it did reach are past their window: their draft_meta is written before returning, so a stop
        // ever added there leaves no conversation ahead of its window - today window() is all-or-error)
        const size_t ran = (size_t) (done / W);
        for (size_t r = 0; r < ran; ++r) {
            DraftMeta* m = (DraftMeta*) metas[r];
            m->win_base = step.rows[r].pos;
            m->win_n = W;
        }
        return s;
    }
    // the window this step ran becomes each conversation's last (the next call rolls back inside it)
    for (size_t r = 0; r < R; ++r) {
        DraftMeta* m = (DraftMeta*) metas[r];
        m->win_base = step.rows[r].pos;
        m->win_n = W;
    }
#else
    (void) w;
    (void) s;
    return Status::fail("ik2: this build has no Inkling 2 kernels (it needs CUDA or HIP; the Metal engine is a later unit)");
#endif
    return s;
}

std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<Ik2Model>(cfg); }
void register_ik2() { register_family(kFamily, &describe_config, &make_model); }

spec::ModelDrafter* Ik2Model::drafter() {
#ifdef IK2_MODEL_ENGINE
    // The DSpark head where the engine's load took one (Config::draft named the pack and its fit kept it); the
    // prompt lookup where it did not - the answers are the same either way, the host verifies every token.
    if (spark_ && bound_ && ::ik2::host::has_drafter()) return spark_.get();
#endif
    return lookup_.get();
}

bool ram_for_experts(const ModelConfig& cfg, const Geometry& g, const ModelSpec& s, std::string& err,
                     const std::function<uint64_t()>& available) {
    if (cfg.cache_slots.empty() || cfg.cache_slots[0] < 0 || !s.placement || s.placement->devices.size() != 1) return true;
    if (cfg.cache_slots[0] >= s.placement->devices[0].cache_slots) return true;
    if (cfg.expert_ram_bytes >= 0 && (uint64_t) cfg.expert_ram_bytes < s.placement->expert_ram_bytes) {
        err = "the experts past the card need " + std::to_string(s.placement->expert_ram_bytes >> 20) + " MiB of RAM, the plan has " +
              std::to_string(cfg.expert_ram_bytes >> 20) + " MiB for them";
        return false;
    }
    experts::ExpertLayout x;
    return expert_layout(cfg.pack, g, x, err) && HostExperts::fits(x, err, available);
}

}  // namespace saguaro::model::ik2
