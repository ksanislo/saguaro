// models/ik2/ik2_model.cpp - see ik2_model.hpp. A build without the engine (no CUDA or HIP) declares and plans; bind()
// refuses there.
#include "ik2/ik2_model.hpp"

#include "saguaro/mem/host_book.hpp"

#include "ik2_lookup.hpp"
#include "ik2_spark.hpp"
#include "ik2_tower.hpp"

#include <algorithm>
#include <cstdio>

namespace saguaro::model::ik2 {

Ik2Model::Ik2Model(const ModelConfig& cfg) : cfg_(cfg) {
    try {
        if (read_geometry(cfg.pack, geo_, why_)) geo_.set_chunk(auto_chunk(cfg.read_chunk, geo_, cfg)), why_ = layout_of(cfg, geo_, tp_), ctx_ = context_of(cfg, geo_);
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
    drive_ = host_drive();   // (ik2-drive: SAGUARO_IK2_HOST_DRIVE, OFF until measured - read here and by the engine alike)
#ifdef IK2_MODEL_ENGINE
    ::ik2::host::Config c;
    c.model = cfg_.pack, c.ctx = (int) ctx_, c.chunk = geo_.chunk, c.tp = tp_;
    // The DSpark drafter (ik2_spark.hpp): named by mtp_pack, loaded with the engine (Config::draft). Not on a
    // pair: the engine's --draft is one GPU only ("a drafter's state is one conversation's" - the load's own rule,
    // which it dies on past one GPU), so the family does not name one there and the prompt lookup serves.
    c.draft = tp_ == 1 ? cfg_.mtp_pack : std::string();
    std::string err;
    const ModelSpec s = describe(geo_, cfg_);
    // (ik2-kvstream-144: with the K/V window on, kv_global stands on the card at the window's cells - the older ones
    // are in the host tier - so the engine is left that much less to keep free)
    const int64_t window = window_cells(cfg_, ctx_);
    c.kv_window = window;   // (the engine reads the window's rows through its staging pair - ik2_main.cu's stage_visit)
    c.keep = (size_t) host_keep(s, 0, ctx_, cfg_.parallel, window);
    // (ik2-give, unit 3 step 1: the state at the load's cells - what the offload path's cache is sized with when
    // SAGUARO_IK2_HOST_GIVE is on, so a load at the full context starts with as many experts on the card as one
    // at the load's cells; the chats' growth takes the rest back through give_way / take_back)
    c.keep_now = (size_t) host_keep(s, 0, load_cells(ctx_), cfg_.parallel, window);
    if (!ram_for_experts(cfg_, geo_, s, err)) return Status::fail("ik2: " + err);   // (before the card takes any weights)
    // (ik2-pictures-144: the picture reader (ik2_tower.hpp) - nothing starts here (Q9): the tower is built at
    // the bind, a missing file named there, and the program starts at the first encode.  Before the engine's
    // load, as QFN's (qfn_model.cpp:94): the loan is already counted in the plan (ik2_spec.hpp's vision fact).)
    if (!cfg_.mmproj.empty()) {
        Ik2Tower::Config tc;
        tc.exe = cfg_.vision_exe, tc.mmproj = cfg_.mmproj, tc.n_embd = geo_.c.C, tc.loan = kVisionLoan;
        try {
            tower_ = std::make_unique<Ik2Tower>(tc);
        } catch (const std::exception& e) {
            return Status::fail(std::string("ik2: ") + e.what());
        }
    }
    if (tp_ == 1) {
        if (!cfg_.cache_slots.empty() && cfg_.cache_slots[0] >= 0 && s.placement && !s.placement->devices.empty())
            c.cache_gb = (double) cfg_.cache_slots[0] * (double) s.placement->devices[0].cache_slot_bytes / 1073741824.0;
        const uint64_t need = s.placement ? s.placement->expert_ram_bytes : 0;
        if (drive_) {
            // (ik2-drive: the store takes what the RAM and the plan's grant hold and the rest stays on the drive;
            // the engine serves every expert through the host - no page of the store is registered, so none that a
            // give-way may return is ever read by the card)
            c.drive = [this, ledger = in.ram ? in.ram->ledger : nullptr](::ik2::host::DriveSource& ds, std::string& why) {
                return drive_source(ds, why, ledger);
            };
        } else {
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
    }
    if (!::ik2::host::load(c, err)) return Status::fail("ik2: " + err);
    bound_ = true;
    return {};
#else
    return Status::fail("ik2: this build has no Inkling 2 kernels (it needs CUDA or HIP; the Metal engine is a later unit)");
#endif
}

#ifdef IK2_MODEL_ENGINE
// (ik2-drive step 1: the engine's drive source - the store's table (a standing copy's place, null where gone), its
// miss path (NcExperts::put's tier_->acquire, nc_experts.cpp:185-193) and its give (step 2))
bool Ik2Model::drive_source(::ik2::host::DriveSource& ds, std::string& why, mem::Ledger* ledger) {
    const uint64_t budget = cfg_.expert_ram_bytes >= 0 ? (uint64_t) cfg_.expert_ram_bytes : 0;
    if (!experts_.open(cfg_.pack, geo_, why, nullptr, ledger, true, budget)) return false;
    ds.table = experts_.table();
    ds.miss = [this](int l, int e, const uint8_t** out, std::string& err) { return experts_.miss(l, e, out, err); };
    ds.give = [this](uint64_t want, std::vector<const uint8_t*>& table) {
        const uint64_t got = experts_.give_ram(want);
        table = experts_.table();   // (a given expert's place is no longer readable by the card)
        return got;
    };
    return true;
}
#endif

Status Ik2Model::run(std::span<const SeqView> rows, std::span<const int32_t> tokens, sample::LogitsWindow* w,
                     const std::atomic<bool>* stop, std::span<const ::ik2::host::Picture> pics) {
    if (!bound_) return Status::fail("ik2: not bound");
    // (ik2-drive step 2: at the step's quiet point what a give-way took is read in again beside it, as far as the
    // plan's grant allows (RamRefill's thread, as QFN's repin does - qfn_expert_host.cpp:249's quiet))
    if (drive_) {
        const int64_t held = experts_.ram_held();
        const uint64_t grant = cfg_.expert_ram_bytes >= 0 ? (uint64_t) cfg_.expert_ram_bytes : 0;
        const uint64_t h = held > 0 ? (uint64_t) held : 0;
        if (grant > h) experts_.quiet(h, grant - h);
    }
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
    // (ik2-joined: each row's last verify window - a row whose pos falls inside it has its convs rolled back first
    //  (the engine, ik2_host.hpp's Row contract: a width-1 step between two windows must not read the rejected
    //  tail's conv history), and the window is the conversation's no more after the call)
    std::vector<DraftMeta*> metas;
    for (size_t r = 0; r < rows.size(); ++r) {
        ::ik2::host::Row h;
        h.st = &st[r], h.tokens = tokens.data() + r * n, h.n = (int) n, h.pos = rows[r].pos, h.conv = rows[r].conv;
        h.pics = pics;   // (ik2-pictures-144) the read's pictures for this row's call (empty: a text read, a decode)
        DraftMeta* m = window_meta(rows[r]);
        if (m) h.win_base = m->win_base, h.win_n = m->win_n;
        metas.push_back(m);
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
    for (DraftMeta* m : metas) clear_window_meta(m);   // (the call was not the window: it is the conversation's no more)
    s.stopped = s.done < (int64_t) tokens.size();
#else
    (void) stop;
#endif
    return s;
}

// (ik2-pictures-144: the read's pictures' rows at their positions.  The host's picture step encoded the request's
// IMG1 blob with the family's tower and built the rows (host_loop.cpp's pic_build: pos >= 0, n > 0, inside the
// prompt, spans not overlapping); every prefill chunk carries the whole set (host_loop.cpp:1013) and intersects it
// with its positions here (model.hpp:318 - a chunk may hold part of a span; the positions never move).  The rows'
// width is the model's - another width is another model's answer, refused by name - and the prompt's picture
// positions carry the image token, as the GENI path's own matching does (ik2_main.cu's load_pictures: "the prompt
// has more image tokens than its pictures have rows" / "... do not match").  A read without pictures carries none,
// as before this unit.)
Status Ik2Model::prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
    std::vector<::ik2::host::Picture> pics;
    if (!ctx.pictures.empty()) {
        const int64_t at = row.pos, end = row.pos + (int64_t) chunk.size();
        int64_t seated = 0;
        for (const PictureRows& p : ctx.pictures) {
            if (p.n_embd != geo_.c.C)
                return Status::fail("ik2: the pictures' rows are " + std::to_string(p.n_embd) + " wide, the model's " +
                                    std::to_string(geo_.c.C));
            if (!p.rows || p.pos < 0 || p.n <= 0) return Status::fail("ik2: a picture's rows are not placed");
            const int64_t a = std::max(at, p.pos), b = std::min(end, p.pos + p.n);
            if (a >= b) continue;   // (this chunk holds none of the picture's span)
            for (int64_t t = a; t < b; ++t)
                if (chunk[(size_t) (t - at)] != ::ik2::host::kImageToken)
                    return Status::fail("ik2: the prompt's picture at position " + std::to_string(p.pos) +
                                        " does not carry the image token where its rows go: the prompt and its "
                                        "pictures do not match");
            pics.push_back({a, p.rows + (size_t) (a - p.pos), (int) (b - a)});
            seated += b - a;
        }
        int64_t seen = 0;
        for (int32_t t : chunk) seen += t == ::ik2::host::kImageToken;
        if (seen != seated)
            return Status::fail("ik2: the prompt has more image tokens than its pictures have rows");
    }
    return run({&row, 1}, chunk, ctx.logits, stop_, pics);
}

// (ik2-joined) The conversation's last verify window, or null where it does not have the draft_meta part (an older
// layout: no window is read or written - run_window is the strict one, a window step fails by name without it).
DraftMeta* window_meta(const SeqView& r) {
    if (r.kv.parts.size() < (size_t) kPartsPerMember) return nullptr;
    const PartView& mp = r.kv.parts[kPartsPerMember - 1];   // member 0's draft_meta (the window is the conversation's)
    if (!mp.host.base || mp.host.bytes < kDraftMetaBytes) return nullptr;
    return (DraftMeta*) mp.host.base;
}

void clear_window_meta(DraftMeta* m) {
    // (the window is the conversation's no more: NemoChonk clears its window at every begin, nc_model.cpp:1215-1216 -
    //  a step between two windows never rolls back through a stale record)
    if (!m) return;
    m->win_base = -1;
    m->win_n = 0;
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

#ifdef IK2_MODEL_ENGINE
// (ik2-give, unit 3 step 6: the offload tier gives / takes VRAM back through the engine's thread - the host's
// CardBudget asks in whole slots, the engine answers in whole units, and the bytes really moved are the answer)
uint64_t Ik2Model::give_way(int dev, uint64_t bytes) {
    if (!bound_) return 0;
    std::string err;
    const uint64_t got = ::ik2::host::give(dev, bytes, err);
    if (!got && !err.empty())
        std::fprintf(stderr, "ik2: the expert cache gave no VRAM back: %s\n", err.c_str());
    return got;
}
uint64_t Ik2Model::take_back(int dev, uint64_t bytes) {
    if (!bound_) return 0;
    std::string err;
    const uint64_t got = ::ik2::host::take(dev, bytes, err);
    if (!got && !err.empty())
        std::fprintf(stderr, "ik2: the expert cache took no VRAM back: %s\n", err.c_str());
    return got;
}
// (ik2-drive step 2: the give-way table's rank 5 - the experts' RAM store gives `bytes` back at a quiet point (the
// engine's thread, no step under way: ik2::host::give_ram's call), coldest first, never an expert a reader holds
// (the store's fence); what went back is read in again at the steps' quiet points (run()'s experts_.quiet).)
uint64_t Ik2Model::give_ram(uint64_t bytes) {
    if (!bound_ || !drive_) return 0;
    std::string err;
    const uint64_t got = ::ik2::host::give_ram(bytes, err);
    if (!got && !err.empty())
        std::fprintf(stderr, "ik2: the experts' RAM store gave nothing back: %s\n", err.c_str());
    return got;
}
#else
uint64_t Ik2Model::give_way(int, uint64_t) { return 0; }
uint64_t Ik2Model::take_back(int, uint64_t) { return 0; }
uint64_t Ik2Model::give_ram(uint64_t) { return 0; }
#endif

// (ik2-drive step 3: what the store and the staging really hold once bound - the host's ledger books them (Model::
// expert_ram_held / expert_cache_held), -1 / 0 where there is no drive store)
int64_t Ik2Model::expert_ram_held() const { return drive_ && bound_ ? (int64_t) experts_.ram_held() : -1; }
uint64_t Ik2Model::expert_cache_held() const { return drive_ && bound_ ? experts_.cache_held() : 0; }

spec::ModelDrafter* Ik2Model::drafter() {
#ifdef IK2_MODEL_ENGINE
    // The DSpark head where the engine's load took one (Config::draft named the pack and its fit kept it); the
    // prompt lookup where it did not - the answers are the same either way, the host verifies every token.
    if (spark_ && bound_ && ::ik2::host::has_drafter()) return spark_.get();
#endif
    return lookup_.get();
}

// (ik2-pictures-144) the host's picture step asks it between encodes (model.hpp's Model::tower()); null
// without the config's mmproj - the family serves text only, as before this unit.
vision::Tower* Ik2Model::tower() { return tower_.get(); }

bool ram_for_experts(const ModelConfig& cfg, const Geometry& g, const ModelSpec& s, std::string& err,
                     const std::function<uint64_t()>& available) {
    if (cfg.cache_slots.empty() || cfg.cache_slots[0] < 0 || !s.placement || s.placement->devices.size() != 1) return true;
    if (cfg.cache_slots[0] >= s.placement->devices[0].cache_slots) return true;
    // (ik2-drive: with SAGUARO_IK2_HOST_DRIVE on a load whose experts do not fit the RAM starts with the rest from
    // the drive - the store takes what the RAM and the plan's grant hold (HostExperts::open's drive branch), so neither
    // the short grant below nor the fits refusal is one any more)
    if (host_drive()) return true;
    if (cfg.expert_ram_bytes >= 0 && (uint64_t) cfg.expert_ram_bytes < s.placement->expert_ram_bytes) {
        err = "the experts past the card need " + std::to_string(s.placement->expert_ram_bytes >> 20) + " MiB of RAM, the plan has " +
              std::to_string(cfg.expert_ram_bytes >> 20) + " MiB for them";
        return false;
    }
    experts::ExpertLayout x;
    return expert_layout(cfg.pack, g, x, err) && HostExperts::fits(x, err, available);
}

}  // namespace saguaro::model::ik2
