// models/hy4/hy4_family.cpp - see hy4_family.hpp.  Built without the engine (HY4_FAMILY_ENGINE) the family declares and
// plans; bind() refuses.
#include "hy4/hy4_family.hpp"

#include "hy4/hy4_run.hpp"
#include "hy4/hy4_spec.hpp"

#if defined(HY4_FAMILY_ENGINE)
#include "hy4_model.hpp"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace saguaro::model::hy4fam {

struct Hy4Family::Impl {
    ModelConfig cfg;
    Geometry geo;
    bool ok = false;
    std::string err;
    ::hy4::StateShape shape;
    const std::atomic<bool>* stop = nullptr;   // (the host's; unit 2: a read's prefill looks at it between chunks)
#if defined(HY4_FAMILY_ENGINE)
    std::unique_ptr<::hy4::Model> engine;   // (null: not bound)
#endif
};

ModelSpec describe_config(const ModelConfig& cfg) {
    Geometry geo;
    std::string err;
    if (!read_geometry(cfg.pack, geo, err)) {
        std::fprintf(stderr, "hy4: %s\n", err.c_str());
        return empty_spec();
    }
    return describe(geo, cfg);
}

static std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<Hy4Family>(cfg); }

void register_hy4() { register_family(kFamily, &describe_config, &make_model); }

Hy4Family::Hy4Family(const ModelConfig& cfg) : p_(std::make_unique<Impl>()) {
    p_->cfg = cfg;
    p_->ok = read_geometry(cfg.pack, p_->geo, p_->err);
    if (p_->ok) p_->shape = state_shape(p_->geo.pack.g, cfg.max_context);
}

Hy4Family::~Hy4Family() = default;

int Hy4Family::read_chunk() const { return kChunk; }

void Hy4Family::set_stop_flag(const std::atomic<bool>* flag) { p_->stop = flag; }

Status Hy4Family::bind(const BindInput&) {
    Impl& x = *p_;
    if (!x.ok) return Status::fail("hy4: " + x.err);
    const char* on = std::getenv("SAGUARO_HY4_HOST");
    if (!on || std::strcmp(on, "1") != 0)
        return Status::fail("hy4: serving Hy4-Flash from the model host is not measured on a card yet and is off: "
                            "SAGUARO_HY4_HOST=1 turns it on, saguaro-hy4 serves it today");
    if (!x.geo.folder)
        return Status::fail("hy4: " + x.cfg.pack + " is the GGUF: serving needs its packed folder "
                            "(tools/hy4/pack_gguf.py --model <folder>), named with --family hy4");
    if (x.cfg.devices.size() != 1)
        return Status::fail("hy4: one card on this path, " + std::to_string(x.cfg.devices.size()) + " named");
    if (x.cfg.draft > 0) return Status::fail("hy4: no drafter on this path yet (unit 6): --draft 0");
    if (!x.cfg.mmproj.empty()) return Status::fail("hy4: no pictures on this path yet (unit 7): leave --mmproj out");
    if (std::string why; !env_fits(x.geo.pack.g, x.cfg.max_context, x.shape, why)) return Status::fail("hy4: " + why);
#if !defined(HY4_FAMILY_ENGINE)
    return Status::fail("hy4: this build has no GPU engine for Hy4-Flash (a CUDA or HIP build with "
                        "-DSAGUARO_HOST_HY4=ON)");
#else
    ::hy4::Options o;
    o.pack = x.cfg.pack;
    o.gpus = x.cfg.devices;
    const ::hy4::Geo& g = x.geo.pack.g;
    const int64_t ctx = x.cfg.max_context > 0 ? std::min<int64_t>(x.cfg.max_context, g.context) : g.context;
    o.max_ctx = ctx;
    o.ring_slack = kChunk;
    o.prefill_chunk = kChunk;
    o.tp = 0;
    o.kv = 0;
    o.kv_streaming = 0;
    o.kv_spill = 0;
    o.vision = false;
    o.gpu_fetch = "off";
    o.external_state = true;
    o.copies_ram_bytes = std::max<int64_t>(x.cfg.expert_ram_bytes, 0);   // (none asked: none booked, none made)
    // the host's slots as the engine's share of every layer's experts
    const Weights w = weights(x.geo.pack);
    if (!x.cfg.cache_slots.empty() && x.cfg.cache_slots[0] >= 0 && w.slots > 0)
        o.vram_experts = std::min(1.0, (double) x.cfg.cache_slots[0] / (double) w.slots);
    // the engine fills the card's free VRAM: what the conversations will take is kept out of it (each part grows by a
    // new region beside the old one, so half the largest once more)
    double state = 0, largest = 0;
    for (const StatePart& p : state_parts(g, x.shape, x.cfg.devices[0])) {
        if (p.tiers == Tier::host) continue;
        const double b = (double) p.fixed_bytes + (double) p.bytes_per_cell * (double) ctx;
        state += b * std::max(1, x.cfg.parallel);
        largest = std::max(largest, b);
    }
    o.reserve_gb += (state + largest / 2) / 1e9;
    o.reserve_given = true;
    auto e = std::make_unique<::hy4::Model>();
    std::string err;
    if (!e->load(o, err)) return Status::fail("hy4: " + err);
    const ::hy4::StateShape s = e->state_shape();
    if (s.row_b != x.shape.row_b || s.pool_b != x.shape.pool_b || s.ring != x.shape.ring || s.swa != x.shape.swa ||
        s.ix_dim != x.shape.ix_dim || s.kpool != x.shape.kpool)
        return Status::fail("hy4: the engine's rings hold " + std::to_string(s.ring) + " positions, the declared parts " +
                            std::to_string(x.shape.ring));
    x.engine = std::move(e);
    std::fprintf(stderr, "hy4: on the model host (SAGUARO_HY4_HOST=1): one card, chats' memory with the host, %.0f%% of "
                 "the experts asked for on the card, %.2f GB kept for the chats, chunk %d\n", o.vram_experts * 100,
                 (state + largest / 2) / 1e9, kChunk);
    if (dev_logits_on())
        std::fprintf(stderr, "hy4: the logits window stays on the card (SAGUARO_HY4_DEV_LOGITS=1): the picks run there\n");
    if (rows_on())
        std::fprintf(stderr, "hy4: the decode step's rows run in one window over the conversations' memory each "
                             "(SAGUARO_HY4_ROWS=1)\n");
    for (const std::string& l : x.engine->info_lines()) std::fprintf(stderr, "hy4: %s\n", l.c_str());
    return {};
#endif
}

#if defined(HY4_FAMILY_ENGINE)
// The step's / read's logits window: the host's own buffer, host memory or - with SAGUARO_HY4_DEV_LOGITS=1, the
// placement's logits_dev - the head card's (unit 2).  Its rows and width are the call's; the model writes into it.
static Status host_window(const sample::LogitsWindow& w, int rows, int64_t vocab) {
    if (w.where == sample::Where::kUnified)
        return Status::fail("hy4: a unified logits window is not on this path: host memory or the head card's");
    if (w.rows == nullptr || w.n_rows < rows || w.width < 1 || w.vocab != vocab)
        return Status::fail("hy4: the logits window does not hold " + std::to_string(rows) + " rows of " +
                            std::to_string(vocab) + " values");
    return {};
}
#endif

Status Hy4Family::prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
#if defined(HY4_FAMILY_ENGINE)
    if (!p_->engine) return Status::fail("hy4: not bound");
    if (chunk.empty()) return Status::fail("hy4: an empty chunk");
    if (!ctx.pictures.empty()) return Status::fail("hy4: no pictures on this path yet (unit 7)");
    float* out = nullptr;
    bool dev = false;
    if (ctx.logits) {
        const Status s = host_window(*ctx.logits, 1, p_->geo.pack.g.n_vocab);
        if (!s.ok) return s;
        out = const_cast<float*>(ctx.logits->cell_at(0, 0));
        dev = ctx.logits->where == sample::Where::kDevice;
    }
    // (the stop flag between the read's chunks: this call is one chunk, so the flag is looked at before it runs)
    return run_row(*p_->engine, p_->shape, row, chunk, out, dev, p_->stop);
#else
    (void) row, (void) chunk, (void) ctx;
    return Status::fail("hy4: not bound");
#endif
}

Status Hy4Family::decode(const Step& step, StepOut& out) {
#if defined(HY4_FAMILY_ENGINE)
    if (!p_->engine) return Status::fail("hy4: not bound");
    if (step.shape.width != 1) return Status::fail("hy4: no drafts on this path yet (unit 6): one token a row");
    if (step.rows.empty() || step.tokens.size() < step.rows.size()) return Status::fail("hy4: a step without tokens");
    const Status s = host_window(out.logits, (int) step.rows.size(), p_->geo.pack.g.n_vocab);
    if (!s.ok) return s;
    const bool dev = out.logits.where == sample::Where::kDevice;
    float* const lg = const_cast<float*>(out.logits.rows);
    if (rows_on()) {
        // (unit 3: the step's rows in one window over the conversations' memory each - the engine's forward_rows.
        //  One chat alone keeps its full speed: one row is the window the single-conversation path runs, the same
        //  kernels in the same order.)
        return run_rows(*p_->engine, p_->shape, step.rows, step.tokens, lg, dev);
    }
    // (the rows one after the other: the same answers as alone, no gain from the company - SAGUARO_HY4_ROWS=1)
    for (size_t r = 0; r < step.rows.size(); ++r) {
        const Status rs = run_row(*p_->engine, p_->shape, step.rows[r], step.tokens.subspan(r, 1),
                                  lg + r * (size_t) p_->geo.pack.g.n_vocab, dev);
        if (!rs.ok) return rs;
    }
    return {};
#else
    (void) step, (void) out;
    return Status::fail("hy4: not bound");
#endif
}

}  // namespace saguaro::model::hy4fam
