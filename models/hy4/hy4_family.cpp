// models/hy4/hy4_family.cpp - see hy4_family.hpp.  Built without the engine (HY4_FAMILY_ENGINE) the family declares and
// plans; bind() refuses.
#include "hy4/hy4_family.hpp"

#include "hy4/hy4_run.hpp"
#include "hy4/hy4_spec.hpp"
#include "hy4/hy4_tower.hpp"

#if defined(HY4_FAMILY_ENGINE)
#include "hy4_model.hpp"
#endif

#include "hy4/hy4_draft.hpp"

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
    // (unit 6) the drafter's book: the conversation's tokens (the engine's catch-up rows read them where the tail's
    // 8 do not reach) - the mark rides SeqView::mark, which the Store keeps through parks and saves.  The host calls
    // every model method from one thread (reads_beside() is false on this family), so the book needs no lock.  And
    // what decode() ran, for keep() to commit.
    DraftBook book;
    WindowLog last_step;
#if defined(HY4_FAMILY_ENGINE)
    std::unique_ptr<::hy4::Model> engine;   // (null: not bound)
    std::unique_ptr<Hy4Drafter<::hy4::Model>> drafter;   // (unit 6: null where drafting is off)
    std::unique_ptr<Hy4Tower> tower;   // (unit 7: the engine's vision tower behind the seat; null where the pack
                                       //  carries no tower or it did not load - the host serves text only)
#endif
};

ModelSpec describe_config(const ModelConfig& cfg) {
    Geometry geo;
    std::string err;
    if (!read_geometry(cfg.pack, geo, err)) {
        std::fprintf(stderr, "hy4: %s\n", err.c_str());
        // the load's own words as the placement's note, so the host reports the error and not
        // "reports no placement" (card_demand reads the note when no card is named)
        ModelSpec s = empty_spec();
        s.placement = Placement{};
        s.placement->layout = "none";
        s.placement->notes.push_back("hy4: " + err);
        return s;
    }
    return describe(geo, cfg);
}

static std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<Hy4Family>(cfg); }

void register_hy4() { register_family(kFamily, &describe_config, &make_model); }

Hy4Family::Hy4Family(const ModelConfig& cfg) : p_(std::make_unique<Impl>()) {
    p_->cfg = cfg;
    p_->ok = read_geometry(cfg.pack, p_->geo, p_->err);
    // (unit 6) the declared shape carries the drafter's state under the family's one gate (draft_on: asked and the
    // pack's block an indexed layer) - the same gate describe() declares the parts by and bind() loads by
    if (p_->ok) {
        std::string why;
        p_->shape = state_shape(p_->geo.pack.g, cfg.max_context, draft_on(cfg, p_->geo.pack.g, why));
    }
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
    // (unit 6) the drafter's gate - the family's one gate (draft_on), the same describe() declared the parts by:
    // asked (--draft above 0) and the pack carries the MTP block as an indexed layer.  Where it is not, the start
    // serves text only - the placement's note says why, by name - and the engine loads no block.
    std::string mtp_why;
    const bool have_mtp = draft_on(x.cfg, x.geo.pack.g, mtp_why);
    (void) have_mtp;   // (the engine-less build refuses below; the gate is the same one describe() ran)
    // (unit 7) Hy4's vision tower is the pack's own (hy4.txt's vision.* keys and the mmproj file's tensors, packed
    // by tools/hy4/pack_gguf.py); --mmproj names a file beside the pack, which this path does not read
    if (!x.cfg.mmproj.empty())
        return Status::fail("hy4: the vision tower is the pack's own; --mmproj names a file beside the pack, which "
                            "this path does not read - leave it out");
    if (std::string why; !env_fits(x.geo.pack.g, x.cfg.max_context, x.shape, why)) return Status::fail("hy4: " + why);
#if !defined(HY4_FAMILY_ENGINE)
    return Status::fail("hy4: this build has no GPU engine for Hy4-Flash (a CUDA or HIP build with "
                        "-DSAGUARO_HOST_HY4=ON)");
#else
    // (unit 7) the vision gate - the same one describe() declared the picture fact by (vision_in_pack +
    // vision_geometry): where the pack carries the tower and its geometry runs, the engine loads it (o.vision) and
    // the family seats it (Hy4Tower below); where it does not, the start serves text only and the placement's note
    // says why, by name.
    ::hy4::VisionGeo vgeo;
    std::string vis_why;
    const bool have_vis = ::hy4::vision_in_pack(x.geo.pack) && ::hy4::vision_geometry(x.geo.pack, vgeo, vis_why);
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
    o.vision = have_vis;   // (unit 7: the pack's tower when the gate passed - the engine loads it on the head GPU,
                           //  a picture's room lent by the prompt buffers while one is read; text only where not)
    o.gpu_fetch = "off";
    o.external_state = true;
    o.mtp = have_mtp;   // (unit 6: the MTP block's rows are a conversation's state - bind_state names them, the
                        //  drafter proposes over them; the gate passed, the load checks the block came with it)
    o.give_way = give_way_on();   // (unit 4: the expert VRAM gives way to the chats' growth; SAGUARO_HY4_GIVE_WAY=1,
                                  //  off until measured - the load's line says what it kept)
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
    // (unit 4, design 6.5) with the give-way on the chats' memory is kept at their first cells (the Store's
    // initial_cells - the host's default 4096, or --cells, which the family cannot see) and the rest is lent: a
    // growing chat asks the engine for the room back from the expert blocks (Model::give_vram), and a quiet point
    // takes it back (Model::take_vram)
    int64_t cells = ctx;
    double state0 = state;
    if (o.give_way) {
        cells = std::min<int64_t>(ctx, 4096);
        state0 = 0;
        for (const StatePart& p : state_parts(g, x.shape, x.cfg.devices[0])) {
            if (p.tiers == Tier::host) continue;
            const double b = (double) p.fixed_bytes + (double) p.bytes_per_cell * (double) cells;
            state0 += b * std::max(1, x.cfg.parallel);
        }
    }
    o.reserve_gb += ((o.give_way ? state0 : state) + largest / 2) / 1e9;
    o.reserve_given = true;
    auto e = std::make_unique<::hy4::Model>();
    std::string err;
    if (!e->load(o, err)) return Status::fail("hy4: " + err);
    const ::hy4::StateShape s = e->state_shape();
    if (s.row_b != x.shape.row_b || s.pool_b != x.shape.pool_b || s.ring != x.shape.ring || s.swa != x.shape.swa ||
        s.ix_dim != x.shape.ix_dim || s.kpool != x.shape.kpool)
        return Status::fail("hy4: the engine's rings hold " + std::to_string(s.ring) + " positions, the declared parts " +
                            std::to_string(x.shape.ring));
    // (unit 6) the drafter's state: the engine's block's geometry against the declared parts - the gate's block is
    // the engine's block, one geometry, two declarations; and the block the gate passed must have loaded with it
    if (s.draft != x.shape.draft || s.mtp_swa != x.shape.mtp_swa || s.hring_b != x.shape.hring_b ||
        s.mtp_kv_b != x.shape.mtp_kv_b || s.mtp_pool_b != x.shape.mtp_pool_b || s.mtp_ring_b != x.shape.mtp_ring_b)
        return Status::fail("hy4: the engine's drafter's state differs from the declared parts");
    if (have_mtp && !e->has_mtp()) return Status::fail("hy4: the gate passed but the engine carries no MTP block");
    x.engine = std::move(e);
    if (o.give_way)   // (unit 4, design 6.5) one line says both sizes: what the first cells keep, what the full context would
        std::fprintf(stderr, "hy4: on the model host (SAGUARO_HY4_HOST=1): one card, chats' memory with the host, %.0f%% of "
                     "the experts asked for on the card, %.2f GB kept for the chats' first %lld cells (%.2f GB for the "
                     "full context - the give-way lends the rest as they grow, SAGUARO_HY4_GIVE_WAY=1), chunk %d\n",
                     o.vram_experts * 100, (state0 + largest / 2) / 1e9, (long long) cells,
                     (state + largest / 2) / 1e9, kChunk);
    else
        std::fprintf(stderr, "hy4: on the model host (SAGUARO_HY4_HOST=1): one card, chats' memory with the host, %.0f%% of "
                     "the experts asked for on the card, %.2f GB kept for the chats, chunk %d\n", o.vram_experts * 100,
                     (state + largest / 2) / 1e9, kChunk);
    if (dev_logits_on())
        std::fprintf(stderr, "hy4: the logits window stays on the card (SAGUARO_HY4_DEV_LOGITS=1): the picks run there\n");
    if (rows_on())
        std::fprintf(stderr, "hy4: the decode step's rows run in one window over the conversations' memory each "
                             "(SAGUARO_HY4_ROWS=1)\n");
    if (join_on())
        std::fprintf(stderr, "hy4: the joined pass is on (SAGUARO_HY4_HOST_JOIN=1): a step's rows - several chats' - "
                             "run in one window over the conversations' memory each, a chat alone the same path at its "
                             "full speed\n");
    // (unit 6) the drafter: the engine's draft behind the host's seat, when the gate passed (mm3's Mm3Drafter's
    // shape, mm3_runtime.cpp:41).  The mark rides SeqView::mark - the Store keeps it through parks and saves (QFN's
    // RoPE level rides the same slot, qfn_host_engine.cpp) - and the book carries the conversation's tokens for the
    // engine's catch-up rows.  ref/RULES.md: one line at load that says the drafter is on, and what it will offer
    if (have_mtp) {
        x.drafter = std::make_unique<Hy4Drafter<::hy4::Model>>(x.engine.get(), x.shape, x.cfg.devices[0],
                                                               x.engine->draft_default(), x.book);
        std::fprintf(stderr, "hy4: the MTP block drafts: up to %d drafts a row (--draft %d asked), hring and the block's "
                             "rows a conversation's parts on card %d\n",
                     x.engine->draft_default(), x.cfg.draft, x.cfg.devices[0]);
        if (rows_on() || join_on())
            std::fprintf(stderr, "hy4: with the drafter on the step's rows run one after the other (the batched window's "
                                 "store would write several conversations' states into one hring)\n");
    }
    // (unit 7) the picture seat: the engine's vision tower behind the host's seat, when the gate passed and the
    // tower loaded (mm3's Mm3Tower's shape, mm3_runtime.cpp:226).  The loan the plan booked (describe()'s
    // VisionSpec::peak_bytes, vision_room_max) and the tower's room (Model::vision_room_bytes, Vision::room_for)
    // are the same figures - a drift says so, by name (mm3's NOTE).  ref/RULES.md: one line at load that says it
    // is on, and the loan it booked.
    if (have_vis) {
        if (const ::hy4::VisionGeo* vg = x.engine->vision()) {
            TowerEngine te;
            ::hy4::Model* eng = x.engine.get();
            te.encode = [eng](const uint8_t* rgb, int width, int height, std::vector<float>& rows, std::string& err) {
                return eng->encode_image(rgb, width, height, rows, err);
            };
            te.geo = vg;
            te.room_bytes = x.engine->vision_room_bytes();
            te.device = x.cfg.devices[0];
            x.tower = std::make_unique<Hy4Tower>(std::move(te));
            const uint64_t booked = ::hy4::vision_room_max(*vg);
            if (te.room_bytes != booked)
                std::fprintf(stderr, "hy4: NOTE: the vision loan planned (%llu MiB) differs from the tower's room "
                                     "(%llu MiB)\n",
                             (unsigned long long) (booked >> 20), (unsigned long long) (te.room_bytes >> 20));
            std::fprintf(stderr, "hy4: the pack's vision tower serves pictures: a picture's room %llu MiB of VRAM "
                                 "(the loan booked on card %d), up to %d pixels a picture (%d tokens for the largest)\n",
                         (unsigned long long) (te.room_bytes >> 20), x.cfg.devices[0], vg->max_pixels,
                         (int) ::hy4::vision_tokens_per_picture(*vg));
        } else {
            std::fprintf(stderr, "hy4: NOTE: the pack's vision tower did not load - serving text only (the line above "
                                 "says why)\n");
        }
    }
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

// (unit 7) the read's pictures as the engine's images: the engine's forwards splice them at the image tokens'
// positions (absolute, intersected with each chunk - hy4_model.cu's image_rows), an empty set clearing the last
// read's.  Every prefill call seats them anew, so a read's chunks - and another row's reads between them - carry
// the right picture's rows, whichever way the loop interleaves.  The seat ends with the read's call (SeatEnd): the
// engine looks the rows up by position, whichever chat is bound (mm3's shape, mm3_runtime.cpp:498).
struct SeatEnd {
    ::hy4::Model* eng;
    ~SeatEnd() { eng->set_images({}); }
};
static Status seat_images(::hy4::Model& engine, int64_t n_embd, std::span<const PictureRows> pics) {
    std::vector<::hy4::Model::Image> imgs;
    imgs.reserve(pics.size());
    for (const PictureRows& p : pics) {
        if (p.n_embd != n_embd)
            return Status::fail("hy4: the picture rows are " + std::to_string(p.n_embd) +
                                "-wide, the model's embedding is " + std::to_string(n_embd) + "-wide");
        imgs.push_back({p.pos, std::vector<float>(p.rows, p.rows + (size_t) p.n * (size_t) p.n_embd)});
    }
    engine.set_images(std::move(imgs));
    return {};
}
#endif

Status Hy4Family::prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) {
#if defined(HY4_FAMILY_ENGINE)
    if (!p_->engine) return Status::fail("hy4: not bound");
    if (chunk.empty()) return Status::fail("hy4: an empty chunk");
    // (unit 7) the read's pictures seated as the engine's images before the chunk runs, cleared after it (SeatEnd):
    // the engine's forward splices each picture's rows at its image tokens' positions.  An empty set (a text read)
    // clears the last read's - the seat is per call, so another row's reads between this read's chunks carry their
    // own.  Without a tower the host sends no pictures (it refuses a picture request at admission), so this is the
    // empty set on a text-only start: inert, the engine's state byte-identical (mtp_settle is a no-op with no MTP
    // block loaded, and the images were already empty).
    const SeatEnd seat_end{p_->engine.get()};
    if (const Status s = seat_images(*p_->engine, p_->geo.pack.g.n_embd, ctx.pictures); !s.ok) return s;
    float* out = nullptr;
    bool dev = false;
    if (ctx.logits) {
        const Status s = host_window(*ctx.logits, 1, p_->geo.pack.g.n_vocab);
        if (!s.ok) return s;
        out = const_cast<float*>(ctx.logits->cell_at(0, 0));
        dev = ctx.logits->where == sample::Where::kDevice;
    }
    // (the stop flag between the read's chunks: this call is one chunk, so the flag is looked at before it runs)
    // (unit 6) the conversation's tokens and the mark ride the view: the book's tokens (complete to row.pos - the
    // engine's catch-up rows read them where the tail's 8 do not reach) and the mark (the block's rows valid up to
    // it).  After the chunk: the book takes the chunk's tokens, and the mark follows a chunk the engine's MTP block
    // ran over - more than its window (head_tail's T > W; SAGUARO_HY4_MTP_EAGER stays off on this path: a window's
    // rows are the drafts' own until a catch-up re-derives them) - leaving its rows valid to the chunk's end.
    const int64_t mark = p_->book.mark_of(row);
    const std::vector<int32_t>* t = p_->book.find(row.conv);
    const Status ran = run_row(*p_->engine, p_->shape, row, chunk, out, dev, p_->stop,
                               t ? t->data() : nullptr, t ? (int64_t) t->size() : 0, mark);
    if (!ran.ok) return ran;
    // (review N1) only where the drafter is present: with drafting off the book keeps no tokens and the mark is
    // never written, so the OFF path is byte-identical in state as well as in output (the reads above are inert
    // there - an empty book gives no tokens and the Store's mark stays 0, which bind_state forces to 0 anyway)
    if (p_->drafter) {
        std::vector<int32_t>& tb = p_->book.tokens_of(row.conv);
        tb.insert(tb.end(), chunk.begin(), chunk.end());
        if ((int64_t) chunk.size() > p_->engine->draft_max() + 1)
            p_->book.put_mark(row, std::max(mark, row.pos + (int64_t) chunk.size()));
    }
    return {};
#else
    (void) row, (void) chunk, (void) ctx;
    return Status::fail("hy4: not bound");
#endif
}

Status Hy4Family::decode(const Step& step, StepOut& out) {
#if defined(HY4_FAMILY_ENGINE)
    if (!p_->engine) return Status::fail("hy4: not bound");
    if (step.rows.empty() || step.tokens.size() < step.rows.size()) return Status::fail("hy4: a step without tokens");
    const Status s = host_window(out.logits, (int) step.rows.size(), p_->geo.pack.g.n_vocab);
    if (!s.ok) return s;
    const bool dev = out.logits.where == sample::Where::kDevice;
    float* const lg = const_cast<float*>(out.logits.rows);
    const int W = step.shape.width;
    // (unit 6) what this step ran, for keep() to commit: the rows (their SeqViews - the Store's records' marks
    // among them), the window's tokens row major and the width.
    p_->last_step.rows.assign(step.rows.begin(), step.rows.end());
    p_->last_step.tokens.assign(step.tokens.begin(), step.tokens.end());
    p_->last_step.width = W;
    if (p_->drafter) {
        // (unit 6, mm3's shape, mm3_runtime.cpp:220: with the drafter on every step goes row by row - the engine
        //  holds one conversation at a time, and the batched window's store would write several conversations'
        //  states into one hring (the engine's forward_rows refuses it).  The verify window: every cell's logits
        //  out, nothing of it committed here - the tail and the mark follow the host's choice at keep().)
        const size_t v = (size_t) p_->geo.pack.g.n_vocab;
        for (size_t r = 0; r < step.rows.size(); ++r) {
            const SeqView& row = step.rows[r];
            const int64_t mark = p_->book.mark_of(row);
            const std::vector<int32_t>* t = p_->book.find(row.conv);
            const Status rs = run_window(*p_->engine, p_->shape, row,
                                         step.tokens.subspan(r * (size_t) W, (size_t) W), lg + r * (size_t) W * v, dev,
                                         t ? t->data() : nullptr, t ? (int64_t) t->size() : 0, mark);
            if (!rs.ok) return rs;
        }
        return {};
    }
    if (W != 1)
        return Status::fail("hy4: a step of width " + std::to_string(W) + " needs the drafter (none here)");
    if (rows_on() || join_on()) {
        // (unit 3 + hy4-joined-144: the step's rows in one window over the conversations' memory each - the engine's
        //  forward_rows, the family's joined pass as the other host families run it.  One chat alone keeps its full
        //  speed: one row is the window the single-conversation path runs, the same kernels in the same order.)
        return run_rows(*p_->engine, p_->shape, step.rows, step.tokens, lg, dev);
    }
    // (the rows one after the other: the same answers as alone, no gain from the company - the joined pass off,
    //  SAGUARO_HY4_ROWS=1 and SAGUARO_HY4_HOST_JOIN=1 both unset)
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

// (unit 4, design 6.4) the expert VRAM gives way to a growing chat: the host's budget asks for what a chat's growth
// needs (give_way), and at a quiet point takes back what the chats no longer fill (take_back).  One card on this
// path (bind checked): the engine's blocks answer for it, 0 for another.  SAGUARO_HY4_GIVE_WAY=1 gates the give-way
// itself - off: 0, the defaults as before (the engine's blocks never form, and the load's NOTE line says so)
uint64_t Hy4Family::give_way(int dev, uint64_t bytes) {
#if defined(HY4_FAMILY_ENGINE)
    Impl& x = *p_;
    return x.engine ? give_way_to(*x.engine, x.cfg.devices[0], dev, bytes, give_way_on()) : 0;
#else
    (void) dev, (void) bytes;
    return 0;
#endif
}

uint64_t Hy4Family::take_back(int dev, uint64_t bytes) {
#if defined(HY4_FAMILY_ENGINE)
    Impl& x = *p_;
    return x.engine ? take_back_to(*x.engine, x.cfg.devices[0], dev, bytes, give_way_on()) : 0;
#else
    (void) dev, (void) bytes;
    return 0;
#endif
}

// (unit 6) the host has chosen: each row keeps `cells` of the step's width - the kept cells' tokens into the tail
// (the Engram's history) and the MTP block's rows to the kept end (keep_window: the conversation bound at its new
// end, the gap re-derived, the mark - which the Store carries - standing at it).  One lane on this family: the step
// decode() ran is the step this commits.  Without the drafter the tails were written at decode's rows, as unit 1 had
// it, and there is nothing to commit.
Status Hy4Family::keep(int lane, std::span<const int> cells) {
#if defined(HY4_FAMILY_ENGINE)
    Impl& x = *p_;
    if (!x.engine || !x.drafter) return {};
    (void) lane;
    std::string err;
    return keep_window(*x.engine, x.shape, x.last_step, cells, x.book, err);
#else
    (void) lane, (void) cells;
    return {};
#endif
}

// (unit 6) the MTP drafter (null where drafting is off: --draft 0, or the pack carries no block the gate accepts -
// the placement's note says why).  Valid after bind(), owned by the model.
spec::ModelDrafter* Hy4Family::drafter() {
#if defined(HY4_FAMILY_ENGINE)
    return p_->drafter ? p_->drafter.get() : nullptr;
#else
    return nullptr;
#endif
}

// (unit 7) the picture seat: the engine's vision tower behind the runtime's vision::Tower (null where the pack
// carries no tower or it did not load - the host serves text only).  Valid after bind(), owned by the model.
saguaro::model::vision::Tower* Hy4Family::tower() {
#if defined(HY4_FAMILY_ENGINE)
    return p_->tower ? p_->tower.get() : nullptr;
#else
    return nullptr;
#endif
}

// (unit 6) returns once nothing of the conversation's state is still being written: the engine's settle - every GPU's
// stream - so the host may move, copy or free the conversation's memory (keep_window settles before returning too).
void Hy4Family::settle(uint64_t conv) {
#if defined(HY4_FAMILY_ENGINE)
    (void) conv;
    if (!p_->engine) return;
    std::string err;
    (void) p_->engine->settle(err);
#else
    (void) conv;
#endif
}

// (unit 4, design 6.4) the loop went idle with no row in flight: the routes of the rows fed are counted
// (answered(-1): every row fed - the drafts' rejected rows are never fed, so the count is the same with drafting on
// or off), and HY4_HOT moves the experts in VRAM to what the scores call for (idle) - the only place it moves them,
// so an answer runs on one placement
void Hy4Family::quiet() {
#if defined(HY4_FAMILY_ENGINE)
    Impl& x = *p_;
    if (x.engine) quiet_to(*x.engine);
#endif
}

}  // namespace saguaro::model::hy4fam
