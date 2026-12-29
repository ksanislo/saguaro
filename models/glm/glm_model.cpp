// models/glm/glm_model.cpp - see glm_model.hpp. SAGUARO_GLM_ENGINE: the build has the engine (CUDA / HIP); without it
// the family declares and plans, and bind() refuses.
#include "glm/glm_model.hpp"

#include "glm/glm_pack.hpp"

#if defined(SAGUARO_GLM_ENGINE)
#include "glm/glm_tower.hpp"
#include "saguaro/core/glm_kv_window.hpp"
#include "saguaro/core/glm_model.hpp"
#include "saguaro/platform/env_switch.hpp"
#endif

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <vector>

namespace saguaro::model::glm {

#if !defined(SAGUARO_GLM_ENGINE)

struct GlmModel::Impl {};
GlmModel::GlmModel(const ModelConfig&) {}
GlmModel::~GlmModel() = default;
Status GlmModel::bind(const BindInput&) {
    return Status::fail("glm: this build has no GLM engine (it needs CUDA or HIP); the family only plans here");
}
Status GlmModel::prefill(const SeqView&, std::span<const int32_t>, ReadCtx&) { return Status::fail("glm: not bound"); }
bool GlmModel::reads_beside() const { return false; }
Status GlmModel::read_begin(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    return prefill(row, chunk, ctx);
}
bool GlmModel::read_landed() { return true; }
Status GlmModel::read_finish() { return {}; }
Status GlmModel::decode(const Step&, StepOut&) { return Status::fail("glm: not bound"); }
int GlmModel::lanes() const { return 1; }
Status GlmModel::begin(int, const Step&, StepOut&) { return Status::fail("glm: not bound"); }
bool GlmModel::landed(int) { return true; }
Status GlmModel::finish(int) { return {}; }
Status GlmModel::keep(int, std::span<const int>) { return {}; }
spec::ModelDrafter* GlmModel::drafter() { return nullptr; }
vision::Tower* GlmModel::tower() { return nullptr; }   // (no engine: no pictures - bind() refuses above)
int64_t GlmModel::expert_ram_held() const { return -1; }
uint64_t GlmModel::give_way(int, uint64_t) { return 0; }
uint64_t GlmModel::take_back(int, uint64_t) { return 0; }
int GlmModel::read_chunk() const { return 0; }

#else

namespace {

// One row's regions on every card, as the engine's HostState per part.
Status row_regions(const ModelSpec& spec, const std::vector<Card>& cards, const SeqView& row,
                   std::vector<maya::core::Glm5Model::HostState>& parts) {
    const std::span<const PartView> v = row.kv.parts;
    if (v.size() != spec.state.size())
        return Status::fail("glm: the call carries " + std::to_string(v.size()) + " state parts, the model has " +
                            std::to_string(spec.state.size()));
    parts.clear();
    for (const Card& c : cards) {
        maya::core::Glm5Model::HostState s;
        const PartRegion& f = v[(size_t) c.part_rings].vram;
        s.fixed = f.base;
        s.fixed_bytes = f.bytes;
        if (c.part_kv >= 0) {
            // the kv part is the windowed one (Tier::both): [0, split) in the host's pinned region, [split,
            // split + k.cells) in the card's window; the indexer's pooled keys are VRAM whole (s.cells).  Without a
            // window (split 0) every cell is in the card's region and the two caches hold the same positions, as before.
            // The bounds are window_why's (glm_kv_window.hpp - the one description host_open and the test hold to too).
            const PartView& kv = v[(size_t) c.part_kv];
            const PartRegion &k = kv.vram, &x = v[(size_t) c.part_index].vram;
            maya::core::WindowView w;
            w.vram = k.base;
            w.vram_cells = k.cells;
            w.host = kv.host.base;
            w.host_cells = kv.host.cells;
            w.split = kv.split;
            w.indexer_cells = x.cells;
            w.both = spec.state[(size_t) c.part_kv].tiers == Tier::both;
            if (const std::string why = maya::core::window_why(w, "glm: card " + std::to_string(c.dev) + "'s ");
                !why.empty())
                return Status::fail(why);
            s.lat = k.base;
            s.lat_cells = k.cells;
            if (kv.split > 0) {
                s.lat_host = kv.host.base;
                s.split = kv.split;
                s.host_cells = kv.host.cells;
            }
            s.pool = x.base;
            s.cells = x.cells;
        }
        if (c.part_drafter >= 0) {   // the NextN block's own latent rows, one a position (VRAM whole, like the indexer's)
            const PartRegion& d = v[(size_t) c.part_drafter].vram;
            if (c.part_kv >= 0 && d.cells != s.cells)
                return Status::fail("glm: card " + std::to_string(c.dev) + "'s drafter part holds " +
                                    std::to_string(d.cells) + " positions, its caches " + std::to_string(s.cells));
            s.drafter = d.base;
            s.drafter_bytes = d.bytes;
        }
        parts.push_back(s);
    }
    return {};
}

}  // namespace

// The NextN block's drafts: the engine's host_draft_run over the conversations' window records (docs/design/
// GLM-ON-HOST.md unit 4; as nemochonk's NcDrafter and glimmer's GlimmerDrafter over their heads).  The request's
// anchor is the anchor's POSITION - the record's p0 + keep, the engine's convention - not the token.  The engine's
// window is one width for every row: a row the loop can only draft short of it drafts nothing this step, and the
// step goes width 1 - the greedy path, which ends no answer.  A failure is the host's to carry: the loop decodes
// without drafts ("the drafter refused this step", host_loop.cpp).
class GlmDrafter final : public spec::ModelDrafter {
public:
    GlmDrafter(const ModelSpec& spec, const std::vector<Card>& cards, maya::core::Glm5Model* engine, int drafts)
        : spec_(&spec), cards_(&cards), engine_(engine), drafts_(drafts) {}
    DraftKind kind() const override { return DraftKind::mtp; }
    int max_drafts() const override { return engine_->host_drafts(); }
    Status propose(std::span<const spec::DraftReq> reqs, spec::DraftOut& out) override {
        std::vector<maya::core::Glm5Model::HostDraftReq> rq;
        rq.reserve(reqs.size());
        for (const spec::DraftReq& r : reqs) {
            std::vector<maya::core::Glm5Model::HostState> parts;
            if (Status st = row_regions(*spec_, *cards_, r.row, parts); !st.ok) return st;
            maya::core::Glm5Model::HostDraftReq q;
            q.conv = r.row.conv;
            q.state = parts.back();   // the part holding the NextN block (the last card)
            q.text = r.text;
            q.anchor = r.row.pos;
            q.max_drafts = r.max_drafts >= drafts_ ? r.max_drafts : 0;
            rq.push_back(q);
        }
        maya::core::Glm5Model::HostDraftOut o{out.tokens, out.n, out.stride};
        std::string err;
        if (!engine_->host_draft_run(rq, o, err)) return Status::fail("glm: " + err);
        return {};
    }

private:
    const ModelSpec* spec_;
    const std::vector<Card>* cards_;
    maya::core::Glm5Model* engine_;
    int drafts_;
};

struct GlmModel::Impl {
    ModelConfig cfg;
    Pack pack;
    std::vector<Card> cards;
    ModelSpec spec;
    std::unique_ptr<maya::core::Glm5Model> engine;   // null: not bound
    int drafts = 0;                                  // the drafts a row a step the engine serves (0: off)
    std::unique_ptr<GlmDrafter> drafter;             // ... and its drafter (null with drafts off)
    std::unique_ptr<GlmTower> tower;                 // (unit 6) the picture tower: the external vision-glm
                                                     // program over the config's mmproj (null: text only)

    // The row's regions on every card.
    Status regions(const SeqView& row, std::vector<maya::core::Glm5Model::HostState>& parts) const {
        return row_regions(spec, cards, row, parts);
    }
    Status enter(const SeqView& row) {
        std::vector<maya::core::Glm5Model::HostState> parts;
        if (Status st = regions(row, parts); !st.ok) return st;
        std::string err;
        return engine->host_bind(parts, row.pos, err) ? Status{} : Status::fail(err);
    }
    Status leave(Status st) {
        std::string err;
        const bool ok = engine->host_unbind(st.ok, err);
        return st.ok && !ok ? Status::fail(err) : st;
    }
    // One forward; its last position's logits to `dst` (null: nowhere).
    Status run(const std::vector<int32_t>& tokens, float* dst, sample::Where where) {
        std::vector<float> logits;
        std::string err;
        if (!engine->forward(tokens, logits, err)) return Status::fail("glm: " + err);
        if (dst == nullptr) return {};
        if (where == sample::Where::kDevice) return engine->host_logits(dst, true, err) ? Status{} : Status::fail(err);
        if (logits.size() < (size_t) pack.geometry.vocab) return Status::fail("glm: the step gave no logits");
        std::memcpy(dst, logits.data(), (size_t) pack.geometry.vocab * sizeof(float));
        return {};
    }
    // A chunk through the prompt path; what that path does not take (a few tokens) through the step.
    Status read(const std::vector<int32_t>& tokens, int32_t next) {
        std::string err;
        if (engine->prefill(tokens, err, next)) return {};
        if (!err.empty()) return Status::fail("glm: " + err);
        return run(tokens, nullptr, sample::Where::kHost);
    }
    // (unit 6, glm-pictures-144) the read's pictures as the engine's image rows (glm_pictures.hpp's
    // seat_image_rows): one absolute position a row, the rows contiguous in prompt order - the engine's
    // set_image_rows' contract, read by the prefill View where a token is embedded (glm_prefill.cu:4690).
    // An empty set seats nothing and clears the last prompt's, as the old engine does between requests
    // (generate.cpp:5842); every prefill call seats them anew, so a read's chunks - and another row's
    // reads between them - carry the right picture's rows, whichever way the loop interleaves
    // (mm3_runtime.cpp's seat_images).  A read it refuses (rows not the model's width, or a picture with
    // none) ends that request alone (the host's rule, host_loop.cpp's fail()).
    // The seat ends with the call (SeatEnd): the engine's steps look the rows up by position too, whichever chat is
    // bound, so another chat's token at a picture's position would read the picture.
    struct SeatEnd {
        maya::core::Glm5Model* engine;
        ~SeatEnd() { clear(); }
        void clear() { engine->set_image_rows({}, {}); }
    };
    Status seat_images(std::span<const PictureRows> pics) {
        std::vector<int64_t> pos;
        std::vector<float> rows;
        std::string err;
        if (!seat_image_rows(pics, pack.geometry.n_embd, pos, rows, err)) return Status::fail("glm: " + err);
        engine->set_image_rows(std::move(pos), std::move(rows));
        return {};
    }

    // The row re-bound at a position of its own (unit 7: a read's end - the bound row may be another's by then,
    // so the regions go in as they were, not through the row's view again)
    Status enter_parts(std::vector<maya::core::Glm5Model::HostState>& parts, int64_t pos) {
        std::string err;
        return engine->host_bind(parts, pos, err) ? Status{} : Status::fail(err);
    }

    // A read under way beside the steps (Model::read_begin, unit 7): the prompt path's View keeps the read's layout
    // apart (prefill_begin's background - the decode binds other sequences meanwhile), the run goes on a thread of
    // its own, and read_finish() joins it, lets the row go (host_read_end: the bound row may be another's by then)
    // and takes the chunk's last token through the step when the read owes logits.
    struct Reading {
        std::vector<maya::core::Glm5Model::HostState> parts;
        int64_t pos = 0;
        uint64_t conv = 0;
        int32_t next = -1;
        std::vector<int32_t> tokens;
        float* dst = nullptr;
        sample::Where where = sample::Where::kHost;
        std::thread th;
        std::atomic<bool> done{false};
        bool ok = false;
        std::string err;
    };
    std::unique_ptr<Reading> reading;
    ~Impl() {
        if (reading != nullptr && reading->th.joinable())   // (the loop ends a read before the model goes; a quit
            reading->th.join();                             // still joins it here, before the engine under it)
    }
};

GlmModel::GlmModel(const ModelConfig& cfg) : p_(std::make_unique<Impl>()) { p_->cfg = cfg; }
GlmModel::~GlmModel() = default;

Status GlmModel::bind(const BindInput& in) {
    Impl& m = *p_;
    std::string err;
    if (!read_pack(m.cfg.pack, m.pack, err)) return Status::fail(err);
    if (err = place(m.cfg, m.pack, m.cards); !err.empty()) return Status::fail("glm: " + err);
    if (const std::string no = refused_switch(); !no.empty()) return Status::fail("glm: " + no);
    // (unit 6, glm-pictures-144) the picture tower: the external vision-glm program over the config's mmproj
    // (glm_tower.hpp).  Nothing starts here - the program starts at the first picture (Q9); a file that is
    // not there refuses the load by name (the seat's contract's refusal's shape, qfn_model.cpp:107).
    if (!m.cfg.mmproj.empty()) {
        const VisionTuning t = vision_tuning_of(m.cfg);
        GlmTower::Config c;
        c.exe = m.cfg.vision_exe;
        c.mmproj = m.cfg.mmproj;
        c.model = m.pack.first;   // (the reader's markers come from the text model, vocab-only - the old
                                  // server's "vision" entry's "model", saguaro.py's vision_step)
        c.n_embd = m.pack.geometry.n_embd;
        c.max_tokens = t.max_tokens;
        c.threads = t.threads;
        c.gpu = t.gpu;
        c.no_flash_attn = t.no_flash_attn;
        c.idle_s = t.idle_s;
        try {
            m.tower = std::make_unique<GlmTower>(c);
        } catch (const std::exception& e) {
            return Status::fail(std::string("glm: ") + e.what());
        }
    }
    // the drafts the host asked for (0: off - the NextN block is not loaded, as before)
    m.drafts = draft_width_of(m.cfg, m.pack.geometry);
    if (m.drafts == 0) {
#if defined(_WIN32)
        _putenv_s("SAGUARO_GLM_NO_MTP", "1");
#else
        setenv("SAGUARO_GLM_NO_MTP", "1", 1);   // (the draft block comes with the host's verify windows: m.drafts > 0)
#endif
    } else if (maya::platform::env_switch("SAGUARO_GLM_NO_MTP")) {
        // (the engine would skip the block and every window would refuse - refuse now, at the load, instead)
        return Status::fail("glm: SAGUARO_GLM_NO_MTP is set, but the host asked for the NextN block's drafts");
    }
    const int64_t ctx = context_of(m.pack.geometry, m.cfg.max_context);
    if (ctx % m.pack.geometry.idx_kpool != 0)
        return Status::fail("glm: a context of " + std::to_string(ctx) + " tokens is not a multiple of the indexer's group (" +
                            std::to_string(m.pack.geometry.idx_kpool) + ")");
    std::vector<uint64_t> pool, full;
    std::vector<int> bounds, devs;
    for (size_t i = 0; i < m.cards.size(); ++i) {
        const Card& c = m.cards[i];
        const PoolBytes b = pool_bytes(m.cfg, m.pack.geometry, c, i, in.plan);
        pool.push_back(b.load);
        full.push_back(b.full);
        devs.push_back(c.dev);
        if (i > 0) bounds.push_back(c.l0);
    }
    auto engine = std::make_unique<maya::core::Glm5Model>();
    // the RAM tier the plan granted (SAGUARO_GLM_RAM_GB is in what was asked for), shared out over the cards; no plan: what
    // the machine has free (unknown: host_ram_to_size_from's careful size)
    std::vector<uint64_t> ram;
    const maya::platform::HostRamFigure free_now = maya::platform::host_ram_to_size_from();
    const uint64_t free_ram = free_now.bytes;
    book_prompt_ram(m.pack.geometry, m.cards, free_ram);
    if (m.cfg.expert_ram_bytes >= 0 || free_ram > 0 || std::getenv("SAGUARO_GLM_RAM_GB") != nullptr) {
        share_ram_tier(m.pack, m.cards, m.cfg.expert_ram_bytes >= 0 ? (uint64_t) m.cfg.expert_ram_bytes
                                                                    : ram_tier_bytes(m.pack, m.cards, ctx, free_ram), m.cfg.cache_slots);
        for (const Card& c : m.cards) ram.push_back(c.ram);
    }
    m.spec = describe_placed(m.pack, m.cards, m.drafts);
    if (!free_now.known) m.spec.placement->notes.push_back(kRamUnknownNote);
    engine->host_mode(pool, full, ram, m.cfg.parallel);
    engine->host_drafts(m.drafts);   // (before the load: it sizes the window's records and the working buffers)
    const bool ok = devs.size() == 1 ? engine->load_pack(m.pack.dir, ctx, err, devs[0])
                                     : engine->load_pack_split(m.pack.dir, ctx, bounds, devs, err);
    if (!ok) return Status::fail("glm: " + err);
    // the declaration against the engine's own layout: a difference would write past a region
    const auto parts = engine->host_parts();
    bool same = parts.size() == m.cards.size();
    for (size_t i = 0; same && i < parts.size(); ++i) {
        const Card& c = m.cards[i];
        same = parts[i].dev == c.dev && parts[i].l0 == c.l0 && parts[i].l1 == c.l1 && parts[i].runs == c.dsa &&
               parts[i].fixed_bytes == c.fixed &&
               (c.dsa == 0 || (parts[i].lat_row == kv_row_bytes(m.pack.geometry) &&
                               parts[i].pool_row == pool_row_bytes(m.pack.geometry)));
    }
    if (!same) return Status::fail("glm: the engine's state layout is not the one the family declares");
    m.engine = std::move(engine);
    if (m.drafts > 0) m.drafter = std::make_unique<GlmDrafter>(m.spec, m.cards, m.engine.get(), m.drafts);
    const std::string draft_word =
        m.drafts > 0 ? std::to_string(m.drafts) + " drafts a row" : std::string("drafts off");
    // (unit 6) the one load line names the pictures too (ref/RULES.md: a new buffer says what it booked)
    const std::string vision_word = m.tower
        ? ", pictures: vision-glm over " + m.cfg.mmproj + " (" + std::to_string(m.tower->peak_bytes() >> 20) +
              " MiB loan, " + std::to_string(m.tower->tokens_per_picture()) + " tokens a picture)"
        : std::string("pictures off");
    // (the K/V window, unit 5: the host settled it in the config - the spec's kv part is Tier::both and the Store
    // slides it; 0: every cell in VRAM, the path before the window)
    const std::string window_word =
        m.cfg.kv_window > 0 && m.cfg.kv_window < ctx
            ? ", K/V window " + std::to_string(m.cfg.kv_window) + " (the older positions in the host's RAM)"
            : std::string();
    std::fprintf(stderr, "glm host: %zu card(s), %lld tokens a conversation at most, %s, reads of %d tokens, %d step(s) under way at once%s, %s\n",
                 m.cards.size(), (long long) ctx, draft_word.c_str(), m.engine->prefill_chunk(), m.engine->host_lanes(),
                 window_word.c_str(), vision_word.c_str());
    return {};
}

Status GlmModel::prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    Impl& m = *p_;
    if (m.engine == nullptr) return Status::fail("glm: not bound");
    if (chunk.empty()) return Status::fail("glm: an empty chunk");
    // (unit 6) the read's pictures seated at the prompt's place before anything is embedded (mm3's prefill
    // seats them first too); a read they refuse ends here, before the conversation is bound
    if (Status s = m.seat_images(ctx.pictures); !s.ok) return s;
    const Impl::SeatEnd seat{m.engine.get()};
    float* dst = nullptr;
    if (ctx.logits != nullptr && ctx.logits->rows != nullptr) {
        if (ctx.logits->vocab != m.pack.geometry.vocab || ctx.logits->n_rows < 1)
            return Status::fail("glm: the read's logits window does not hold a row of " +
                                std::to_string(m.pack.geometry.vocab));
        dst = const_cast<float*>(ctx.logits->rows);
    }
    if (Status st = m.enter(row); !st.ok) return st;
    std::vector<int32_t> tokens(chunk.begin(), chunk.end());
    Status st;
    if (dst == nullptr) {
        st = m.read(tokens, -1);
    } else {   // the last token through the step: the prompt path leaves no logits
        const int32_t last = tokens.back();
        tokens.pop_back();
        if (!tokens.empty()) st = m.read(tokens, last);
        if (st.ok) st = m.run({last}, dst, ctx.logits->where);
    }
    st = m.leave(std::move(st));
    // the read ended: a window's record of this conversation is stale (the prompt stands elsewhere now); its next
    // proposal drafts nothing until a window records again
    if (m.drafts > 0) m.engine->host_draft_forget(row.conv);
    return st;
}

// A read under way beside the steps (unit 7): the prompt path's View keeps the read's layout apart (prefill_begin's
// background - the decode binds other sequences meanwhile), so the read runs on a thread of its own while the steps
// go on.  The row's mark is written at the read's end (host_read_end: the bound row may be another's by then), and
// the chunk's last token - whose logits the prompt path leaves - through the step there.
bool GlmModel::reads_beside() const { return p_->engine != nullptr; }

Status GlmModel::read_begin(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    Impl& m = *p_;
    if (m.engine == nullptr) return Status::fail("glm: not bound");
    if (chunk.empty()) return Status::fail("glm: an empty chunk");
    if (m.reading != nullptr) return Status::fail("glm: a read is already under way");
    float* dst = nullptr;
    if (ctx.logits != nullptr && ctx.logits->rows != nullptr) {
        if (ctx.logits->vocab != m.pack.geometry.vocab || ctx.logits->n_rows < 1)
            return Status::fail("glm: the read's logits window does not hold a row of " +
                                std::to_string(m.pack.geometry.vocab));
        dst = const_cast<float*>(ctx.logits->rows);
    }
    // (as prefill() seats them, until the prompt path's View has its copy)
    if (const Status st = m.seat_images(ctx.pictures); !st.ok) return st;
    Impl::SeatEnd seat{m.engine.get()};
    std::vector<int32_t> tokens(chunk.begin(), chunk.end());
    int32_t next = -1;
    if (dst != nullptr) {   // the last token through the step: the prompt path leaves no logits
        next = tokens.back();
        tokens.pop_back();
    }
    if (tokens.empty()) {   // (a one-token chunk whose last is all there is: nothing to read beside - the step takes
        if (Status st = m.enter(row); !st.ok) return st;   // it here and now, as prefill() takes it)
        Status st = m.run({next}, dst, ctx.logits->where);
        return m.leave(std::move(st));
    }
    std::vector<maya::core::Glm5Model::HostState> parts;
    if (Status st = m.regions(row, parts); !st.ok) return st;
    std::string err;
    if (!m.engine->host_bind(parts, row.pos, err)) return Status::fail(err);
    if (!m.engine->prefill_begin((int64_t) tokens.size(), next, true, err)) {
        // the prompt path takes no chunk this short (or none at all here): nothing was computed, the row is let go
        // again (its mark stands where it was), and the token path reads it - as prefill() takes a read with no
        // prompt path for it
        std::string ignored;
        (void) m.engine->host_unbind(true, ignored);
        if (!err.empty()) return Status::fail("glm: " + err);
        if (Status st = m.enter(row); !st.ok) return st;
        Status st = m.read(tokens, next);
        return m.leave(std::move(st));
    }
    auto R = std::make_unique<Impl::Reading>();
    R->parts = std::move(parts);
    R->pos = row.pos;
    R->conv = row.conv;
    R->next = next;
    R->tokens = std::move(tokens);
    R->dst = dst;
    R->where = ctx.logits != nullptr ? ctx.logits->where : sample::Where::kHost;
    Impl::Reading* const r = R.get();
    maya::core::Glm5Model* const eng = m.engine.get();
    m.reading = std::move(R);
    seat.clear();
    r->th = std::thread([eng, r] {
        try {
            r->ok = eng->prefill_run(r->tokens, r->err);
        } catch (const std::exception& e) {   // (a failure in the prompt path is the request's error)
            r->err = e.what();
            r->ok = false;
        } catch (...) {
            r->err = "the read failed";
            r->ok = false;
        }
        r->done.store(true, std::memory_order_release);   // (ok / err stand below it: read_landed's release)
    });
    return {};
}

bool GlmModel::read_landed() {
    Impl& m = *p_;
    return m.reading == nullptr || m.reading->done.load(std::memory_order_acquire);
}

Status GlmModel::read_finish() {
    Impl& m = *p_;
    if (m.reading == nullptr) return {};
    Impl::Reading& R = *m.reading;
    R.th.join();   // (the read's thread joined; ok / err / the record stand below the done mark)
    auto parts = std::move(R.parts);
    const int64_t pos0 = R.pos;
    const uint64_t conv = R.conv;
    const int32_t next = R.next;
    auto tokens = std::move(R.tokens);
    float* const dst = R.dst;
    const sample::Where where = R.where;
    const bool ok = R.ok;
    const std::string err = R.err;
    m.reading.reset();
    // the read ended: a window's record of this conversation is stale, as prefill() ends it
    if (m.drafts > 0) m.engine->host_draft_forget(conv);
    std::string qerr;
    (void) m.engine->host_quiet(qerr);   // (the steps under way done before the read's lent tail goes back)
    std::string fe;
    const bool fok = m.engine->prefill_finish(fe);   // (every part's position the read left; the View clears)
    std::string merr;
    const bool mok = m.engine->host_read_end(parts, ok && fok, merr);
    if (!ok) return Status::fail("glm: " + (err.empty() ? std::string("the read failed") : err));
    if (!fok) return Status::fail("glm: " + fe);
    if (!mok) return Status::fail(merr);
    if (dst == nullptr) return {};
    // the chunk's last token through the step (the prompt path leaves no logits): the row re-bound at the position
    // the read left it at - host_read_end's mark stands there - and let go as ever
    if (Status st = m.enter_parts(parts, pos0 + (int64_t) tokens.size()); !st.ok) return st;
    Status st = m.run({next}, dst, where);
    return m.leave(std::move(st));
}

int GlmModel::lanes() const { return p_->engine ? p_->engine->host_lanes() : 1; }

Status GlmModel::begin(int lane, const Step& step, StepOut& out) {
    Impl& m = *p_;
    if (m.engine == nullptr) return Status::fail("glm: not bound");
    const size_t n = step.rows.size();
    const int W = step.shape.width;
    if (W < 1) return Status::fail("glm: an empty step shape");
    if (n == 0 || step.tokens.size() < n * (size_t) W)
        return Status::fail("glm: a step without a token for each row's cell");
    const size_t V = (size_t) m.pack.geometry.vocab;
    if (out.logits.rows == nullptr || out.logits.vocab != (int) V || out.logits.width != W ||
        out.logits.n_rows < (int) n)
        return Status::fail("glm: the step's logits window does not hold " + std::to_string(n) + " rows of " +
                            std::to_string(V) + " x " + std::to_string(W));
    std::vector<maya::core::Glm5Model::HostRow> rows(n);
    for (size_t i = 0; i < n; ++i) {
        if (Status st = m.regions(step.rows[i], rows[i].parts); !st.ok) return st;
        rows[i].pos = step.rows[i].pos;
        rows[i].token = step.tokens[i * (size_t) W];
        rows[i].conv = step.rows[i].conv;
        rows[i].logits = const_cast<float*>(out.logits.rows) + i * (size_t) W * V;
        if (W > 1) {
            rows[i].width = W;
            rows[i].toks = step.tokens.data() + i * (size_t) W;
        }
    }
    std::string err;
    const bool on_device = out.logits.where == sample::Where::kDevice;
    if (W > 1) {   // the verify window (host_drafts() on): the engine runs exactly its own width
        if (m.drafts == 0)
            return Status::fail("glm: verify windows are not served on the model host (the config asks for no drafts)");
        if (W != 1 + m.drafts)
            return Status::fail("glm: a step " + std::to_string(W) + " tokens wide; the verify window holds " +
                                std::to_string(1 + m.drafts));
        return m.engine->host_window(lane, rows, on_device, err) ? Status{} : Status::fail(err);
    }
    return m.engine->host_begin(lane, rows, on_device, err) ? Status{} : Status::fail(err);
}

bool GlmModel::landed(int lane) { return p_->engine == nullptr || p_->engine->host_landed(lane); }

Status GlmModel::finish(int lane) {
    std::string err;
    return p_->engine == nullptr || p_->engine->host_finish(lane, err) ? Status{} : Status::fail(err);
}

Status GlmModel::keep(int lane, std::span<const int> cells) {
    Impl& m = *p_;
    if (m.engine == nullptr) return {};
    std::string err;
    // a width-1 step has no window under way: host_commit takes it as none (the kept cells are the step's own)
    return m.engine->host_commit(lane, cells, err) ? Status{} : Status::fail(err);
}

spec::ModelDrafter* GlmModel::drafter() { return p_->drafter.get(); }
vision::Tower* GlmModel::tower() { return p_->tower.get(); }   // (unit 6: null when the config names no mmproj)

Status GlmModel::decode(const Step& step, StepOut& out) {
    Status st = begin(0, step, out);
    if (!st.ok) return st;
    // (no picks here: a verify window rolls back to its anchor - the next call re-steps what was accepted; a
    // width-1 step has no window and host_commit takes it as none)
    std::vector<int> kept(step.rows.size(), 1);
    if (Status ks = keep(0, kept); !ks.ok) return ks;
    return finish(0);
}

int64_t GlmModel::expert_ram_held() const {   // (the RAM tier's size, set at the load)
    return p_->engine ? (int64_t) (p_->engine->fast_stats().ram_gb * 1073741824.0) : -1;
}
uint64_t GlmModel::give_way(int dev, uint64_t bytes) { return p_->engine ? p_->engine->host_give(dev, bytes) : 0; }
uint64_t GlmModel::take_back(int dev, uint64_t bytes) { return p_->engine ? p_->engine->host_take(dev, bytes) : 0; }
int GlmModel::read_chunk() const { return p_->engine ? p_->engine->prefill_chunk() : 0; }

#endif

}  // namespace saguaro::model::glm
