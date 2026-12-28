// models/ling/ling_host.cu - Ling behind the model host's interface: ling::Model (src/ling) with the conversations'
// state in the host's regions.  A step runs its rows one after another, as saguaro-ling --parallel does; a step of
// more than one token a row is the engine's step_window(), and what the host kept of it is committed by
// commit_window() (ling-draft-144 step 2).  The MTP block drafts through the host's drafter interface
// (ling-draft-144 step 3): the widths, the sampling and the acceptance are the host's.
// The pictures (ling-pictures-144 unit 5): the engine's own tower (ling::VisionTower) behind the host's vision
// seat (LingTower, ling_vision_host.hpp's), the read's PictureRows spliced by the engine's prefill, and the
// conversation's M-RoPE rope delta kept in its state (StateMeta::reserved[0]) across chunks and turns.
#include "ling/ling_host.hpp"

#include "ling/ling_draft.hpp"
#include "ling/ling_spec.hpp"
#include "ling/ling_vision_host.hpp"
#include "ling/ling_window.hpp"
#include "ling_model.hpp"
#include "saguaro/sched/img1.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <exception>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace saguaro::model::ling {

// ---- the seat adapter (ling_vision_host.hpp's LingTower): the engine's own tower behind vision::Tower ----

LingTower::LingTower(std::string mmproj_path) : mmproj_(std::move(mmproj_path)) {
    geo_ = vision_geometry(mmproj_);   // (throws naming the file: a tower that exists reads pictures)
}

LingTower::~LingTower() = default;

uint64_t LingTower::peak_bytes() const { return (uint64_t) ::ling::vision_max_room_bytes(geo_); }

int LingTower::tokens_per_picture() const { return geo_.tokens(geo_.max_side(), geo_.max_side()); }

void LingTower::set_device(int dev) {
    std::lock_guard lk(mu_);
    dev_ = dev;
    if (tw_) tw_->set_device(dev);
}

bool LingTower::ensure(std::string& err) {
    if (tw_) return true;
    if (dev_ < 0) {
        err = "ling: the picture tower has no card to run on";
        return false;
    }
    tw_ = std::make_unique<::ling::VisionTower>();
    if (!tw_->load(mmproj_, dev_, err)) {
        tw_.reset();
        err = "ling: the picture tower could not load " + mmproj_ + ": " + err;
        return false;
    }
    return true;
}

// R1's order, a pure function of the facts (QfnTower::place, models/qfn/qfn_tower.cpp:99-112, guards on the
// immutable cfg_.gpu): the facts carry the decision, so a request the facts place off the card ends that
// request only - the encode refuses it by name - and the next request is placed from the facts of its own
// moment (REVIEW-RESULT F1: the old guard on want_gpu_, per-request state, latched every later picture
// request off after one refusal, until the host restarted).
vision::PlacePlan LingTower::place(const vision::PlaceFacts& f) const {
    vision::PlacePlan plan;
    if (f.free_vram >= f.loan) {
        plan.gpu = true;
        return plan;
    }
    const uint64_t need = f.loan - f.free_vram;
    if (f.parkable >= need && f.host_ram >= need) {
        plan.gpu = true;
        plan.park_bytes = need;
    }
    return plan;
}

namespace {

// The IMG1/SVE1 file pair's RAII (QfnTower's File, models/qfn/qfn_tower.cpp).
struct TowerFile {
    std::FILE* f = nullptr;
    ~TowerFile() {
        if (f != nullptr) std::fclose(f);
    }
    bool close() {
        const bool ok = f == nullptr || std::fclose(f) == 0;
        f = nullptr;
        return ok;
    }
};

}  // namespace

bool LingTower::encode(const std::string& blob, const std::string& out, std::string& err,
                       const std::atomic<bool>* abandon) {
    std::lock_guard lk(mu_);
    on_gpu_.store(false);   // (REVIEW-RESULT F3: where the LAST encode ran - a refusal or a failure leaves it false)
    if (!want_gpu_.load()) {
        err = "ling: the picture tower computes only on a card (Ling has no CPU reader)";
        return false;
    }
    std::vector<sched::Img1Header> heads;
    if (!sched::img1_headers(blob, heads, err)) return false;
    if (abandon != nullptr && abandon->load()) return false;
    if (!ensure(err)) return false;
    TowerFile in, to;
    in.f = std::fopen(blob.c_str(), "rb");
    if (in.f == nullptr || std::fseek(in.f, 8, SEEK_SET) != 0)
        return err = "the picture file cannot be read: " + blob, false;
    to.f = std::fopen(out.c_str(), "wb");
    if (to.f == nullptr) return err = "cannot write " + out, false;
    const int f = geo_.factor();
    std::vector<uint8_t> rgb;
    for (const sched::Img1Header& h : heads) {
        if (abandon != nullptr && abandon->load()) return err = "the encode was abandoned", false;
        rgb.resize((size_t) h.width * (size_t) h.height * 3);
        if (std::fseek(in.f, 16, SEEK_CUR) != 0 || std::fread(rgb.data(), 1, rgb.size(), in.f) != rgb.size())
            return err = "not an IMG1 picture file (pixels)", false;
        std::vector<float> rows;
        if (!tw_->encode(rgb.data(), h.width, h.height, rows, err)) return false;
        const int nx = h.width / f, ny = h.height / f;
        const int ntok = nx * ny;
        if (rows.size() != (size_t) ntok * (size_t) geo_.out_dim) {
            err = "ling: the tower answered " + std::to_string(rows.size() / (size_t) geo_.out_dim) + " rows for a " +
                  std::to_string(h.width) + " x " + std::to_string(h.height) + " picture";
            return false;
        }
        const int32_t head[5] = {sched::kSve1Magic, ntok, nx, ny, geo_.out_dim};
        if (std::fwrite(head, 4, 5, to.f) != 5 ||
            (!rows.empty() && std::fwrite(rows.data(), 4, rows.size(), to.f) != rows.size()))
            return err = "cannot write " + out, false;
    }
    on_gpu_.store(true);
    return in.close() && to.close();
}

namespace {

class LingModel final : public Model {
public:
    // (one lane: lanes() is 1 - a step runs its rows one after another)
    explicit LingModel(ModelConfig cfg) : cfg_(std::move(cfg)), log_(1) {}

    Status bind(const BindInput& in) override {
        try {
            Facts f = read_facts(cfg_.pack);
            if (const std::string why = make_shape(f, cfg_, &shape_); !why.empty()) return Status::fail(why);
            state_parts(f.c, shape_.split, shape_.devices, shape_.q8, shape_.ctx, &index_, shape_.drafter);
            ::ling::Options o;
            o.host_state = true;
            o.host_rows = std::max(1, cfg_.parallel);
            o.ctx = (int) shape_.ctx;
            o.kv_q8 = shape_.q8;
            o.mmproj_path = cfg_.mmproj;   // (the engine loads the tower itself: the M-RoPE factor, and the refuse-by-name of a broken file)
            o.host_book = in.ram;   // (unit 3 step 2: the experts' RAM tier notes its bytes in the host's ledger)
            if (cfg_.expert_ram_bytes >= 0) o.ram_cap_gib = (double) cfg_.expert_ram_bytes / (double) (1ull << 30);
            o.prefill_chunk = shape_.chunk;
            o.gpus = shape_.devices;
            o.auto_sort_gpus = false;   // (the plan's cards, in its order)
            for (const LayerRange& r : shape_.split) o.layer_split.push_back(r.end - r.begin);
            for (size_t i = 0; i < shape_.devices.size(); ++i) {
                const int64_t slots = i < cfg_.cache_slots.size() ? cfg_.cache_slots[i] : -1;
                o.host_pool_bytes.push_back(slots < 0 ? -1.0 : (double) slots * (double) f.max_blob);
            }
            if (shape_.drafter) {
                // (the block's experts are booked in the head card's cache slots: the engine keeps that many of them
                //  out of the pool the plan gave that card, and never what is free now)
                o.load_mtp = true;
                o.host_mtp_slots = f.c.n_expert;
            }
            engine_ = std::make_unique<::ling::Model>(cfg_.pack, o);
            engine_->host_stop(stop_);
            if (!cfg_.mmproj.empty()) {
                // the tower the engine loaded is the one the seat adapter (tower()) and the reads' rows serve:
                // its rows must be the model's width (convert_mmproj.py's projection_dim is the model's n_embd)
                const ::ling::VisionGeo* vg = engine_->vision();
                if (vg == nullptr) return Status::fail("ling: the picture tower did not load " + cfg_.mmproj);
                if (vg->out_dim != (int) engine_->cfg().n_embd)
                    return Status::fail("ling: the picture tower's rows are " + std::to_string(vg->out_dim) +
                                        " wide, the model's " + std::to_string(engine_->cfg().n_embd));
            }
            const Placement pl = placement_of(f, shape_, cfg_);
            for (size_t i = 0; i < pl.devices.size(); ++i) {
                const DevicePlace& d = pl.devices[i];
                const int64_t slots = i < cfg_.cache_slots.size() && cfg_.cache_slots[i] >= 0
                                          ? std::min(cfg_.cache_slots[i], d.cache_slots) : d.cache_slots;
                std::fprintf(stderr, "[ling] card %d: the engine allocated %.2f GiB, the plan booked %.2f GiB\n", d.dev,
                             (double) engine_->host_dev_bytes((int) i) / (double) (1ull << 30),
                             (double) (d.weight_bytes + d.work_bytes + (uint64_t) slots * d.cache_slot_bytes) / (double) (1ull << 30));
                std::fprintf(stderr, "[ling] card %d: %.1f MiB of pinned RAM for its buffers, the plan booked %.1f MiB\n", d.dev,
                             (double) engine_->host_pinned_bytes((int) i) / (double) (1ull << 20), (double) d.host_bytes / (double) (1ull << 20));
            }
            std::fprintf(stderr, "[ling] the experts' copies in RAM take %.2f GiB", (double) engine_->host_ram_bytes() / (double) (1ull << 30));
            if (cfg_.expert_ram_bytes >= 0) std::fprintf(stderr, ", the plan booked %.2f GiB", (double) cfg_.expert_ram_bytes / (double) (1ull << 30));
            std::fprintf(stderr, "\n[ling] %s\n", engine_->info().c_str());
            // (ref/RULES.md: one line at load that says the drafter is on, and what it will offer)
            if (shape_.drafter && engine_->has_mtp()) {
                if (max_drafts() > 0)
                    std::fprintf(stderr, "[ling] the MTP block drafts: up to %d drafts a row, %d tokens at most a step\n",
                                 max_drafts(), kWindow);
                else
                    std::fprintf(stderr, "[ling] the MTP block is loaded, but the host offers no drafts (--draft 0)\n");
            } else if (shape_.drafter)
                std::fprintf(stderr, "[ling] the pack carries the MTP block but the engine did not load it: no drafts\n");
            vocab_ = engine_->cfg().vocab;
            if (shape_.drafter) drafter_ = std::make_unique<LingDrafter>([this](const spec::DraftReq& r, int max,
                                                                                 std::vector<int>& tokens,
                                                                                 std::vector<float>& q, std::string& err) {
                return draft_row(r, max, tokens, q, err);
            },
                                                                         max_drafts());
            return {};
        } catch (const std::exception& e) {
            engine_.reset();
            return Status::fail(std::string("ling: ") + e.what());
        }
    }

    Status prefill(const SeqView& row, std::span<const int32_t> chunk, ReadCtx& ctx) override {
        if (chunk.empty()) return {};
        return run(row, (int64_t) chunk.size(), [&]() -> int64_t {
            if (const Status s = set_pictures(ctx); !s.ok) throw std::runtime_error(s.message);
            const float* lg = engine_->prefill(chunk.data(), (int) chunk.size(), (int) row.pos);
            const int64_t done = engine_->host_read();
            if (ctx.logits && done == (int64_t) chunk.size()) copy_logits(lg, *ctx.logits, 0, 0);
            return done;
        });
    }

    // A step of `width` tokens a row: the engine's step_window() runs them (its KDA states advance by the whole
    // window), the logits of every cell go into the host's window, and what the host keeps is committed by keep().
    Status decode(const Step& step, StepOut& out) override {
        if (step.rows.size() > step.tokens.size()) return Status::fail("ling: a step with fewer tokens than rows");
        const int W = std::max(1, step.shape.width);
        if (step.tokens.size() < step.rows.size() * (size_t) W)
            return Status::fail("ling: a step with fewer tokens than rows x width");
        if (W > kWindow)
            return Status::fail("ling: a step of more than " + std::to_string(kWindow) + " tokens a row");
        std::vector<int64_t> pos;
        views_.assign(step.rows.begin(), step.rows.end());
        for (size_t r = 0; r < step.rows.size(); ++r) {
            const SeqView& row = step.rows[r];
            pos.push_back(row.pos);
            const Status s = run(row, W, [&]() -> int64_t {
                const float* lg = engine_->step_window(step.tokens.data() + r * (size_t) W, W, (int) row.pos);
                for (int c = 0; c < W; ++c) copy_logits(lg + (size_t) c * (size_t) vocab_, out.logits, (int) r, c);
                return W;
            });
            if (!s.ok) return s;
        }
        log_.began(0, W, pos, step.tokens.data());
        return {};
    }

    // The host has chosen: each row keeps `cells` of the step's width.  The KDA states roll back to the last kept
    // token of a partly accepted window and the window's rows are committed (src/ling/ling_model.cu's
    // commit_window); the drafter's history takes the kept tokens with them.
    Status keep(int lane, std::span<const int> cells) override {
        const std::vector<WindowRow> rows = log_.keep(lane, cells.data(), (int) cells.size());
        if (rows.empty()) return {};
        const std::vector<int32_t>& tokens = log_.tokens(lane);
        const int W = rows.front().width;
        Bound b;
        try {
            for (size_t r = 0; r < rows.size(); ++r) {
                const WindowRow& w = rows[r];
                if (r >= views_.size()) {
                    unbind(b);   // (the row before, if its book is still in, goes back with it: REVIEW-RESULT nit 5)
                    return Status::fail("ling: keep() with fewer rows than the step ran");
                }
                unbind(b);   // (the row before, if its book is still in)
                b = Bound{};
                if (const Status s = bind_row(views_[r], w.cells, b, false); !s.ok) return s;
                // (the commit writes no new trunk rows of its own - decode()'s step_window wrote them - so the rope
                // level bind_row() marked kMixed goes back before the next row binds: REVIEW-RESULT finding 1)
                const RopeGuard rope{&index_, &views_[r].kv, b.turns, views_[r].pos,
                                     [this] { return engine_->rope_level() != 0; }};
                engine_->commit_window(w.cells, W, (int) w.pos, tokens.data() + r * (size_t) W);
                engine_->host_sync();
                if (b.meta) b.meta->len = w.pos + w.cells;
            }
        } catch (const std::exception& e) {
            unbind(b);
            return Status::fail(std::string("ling: ") + e.what());
        }
        unbind(b);
        return {};
    }

    spec::ModelDrafter* drafter() override { return drafter_.get(); }

    // Two or more cards take turns on a chunk's blocks: enough of them that the later cards are not idle.
    int read_chunk() const override { return shape_.devices.size() > 1 ? shape_.chunk * 2 * (int) shape_.devices.size() : shape_.chunk; }

    // The family's picture tower (ling-pictures-144 unit 5): the engine's own ling::VisionTower behind the
    // host's vision seat, over the config's mmproj.  Without one the family serves no pictures (the host
    // refuses a picture request at admission, as with every family).
    vision::Tower* tower() override {
        if (!tower_ && !cfg_.mmproj.empty()) tower_ = std::make_unique<LingTower>(cfg_.mmproj);
        return tower_.get();
    }

    uint64_t give_way(int dev, uint64_t bytes) override {
        try {
            return engine_ ? engine_->host_give_way(dev, (size_t) bytes) : 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ling] card %d: the expert pool could not give way: %s\n", dev, e.what());
            return 0;
        }
    }

    uint64_t take_back(int dev, uint64_t bytes) override {
        try {
            return engine_ ? engine_->host_take_back(dev, (size_t) bytes) : 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ling] card %d: the expert pool could not grow back: %s\n", dev, e.what());
            return 0;
        }
    }

    // (unit 3 step 2: the give-way table's rank 5 - the experts' RAM store gives back, coldest first; a read serves
    // those experts from the drive.  host_quiet reads what went back in again at a quiet point.)
    uint64_t give_ram(uint64_t bytes) override {
        try {
            return engine_ ? engine_->host_give_ram((size_t) bytes) : 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[ling] the experts' RAM store could not give way: %s\n", e.what());
            return 0;
        }
    }

    int64_t expert_ram_held() const override { return engine_ ? (int64_t) engine_->host_ram_bytes() : -1; }
    uint64_t expert_cache_held() const override { return engine_ ? engine_->host_cache_bytes() : 0; }
    void quiet() override {
        if (engine_) engine_->host_quiet();
    }

    // (a stop, or the chat's own cancel, ends a read of several cards between blocks)
    void set_stop_flag(const std::atomic<bool>* flag) override {
        stop_ = flag;
        if (engine_) engine_->host_stop(flag);
    }

private:
    // The most drafts one row offers: the host's switch first - --draft 0 offers none (the host's own default; a
    // negative config is the drafter's own most) - then the engine's window (a step of at most kWindow tokens).
    // REVIEW-RESULT nit 4: the load line says what the drafter will offer, so it reads this.
    int max_drafts() const {
        if (cfg_.draft == 0) return 0;
        return cfg_.draft > 0 ? std::min(cfg_.draft, kWindow - 1) : kWindow - 1;
    }

    // One conversation's state bound for a call: its layers' regions and, with a drafter, the block's K/V and its
    // ring, its position checked and its drafter's book swapped in.  `fresh`: a call that starts at the state's
    // position (a read, a plain step); false for keep(), where the state stands past what the call commits.
    struct Bound {
        bool drafter = false;
        ::ling::Model::MtpBook* book = nullptr;
        StateMeta* meta = nullptr;
        bool turns = false;   // the call turns the stored rows to the other rope level
        int level = 0;
    };

    Status bind_row(const SeqView& row, int64_t n, Bound& b, bool fresh = true) {
        if (!engine_) return Status::fail("ling: not bound");
        if (row.pos < 0 || row.pos + n > shape_.ctx)
            return Status::fail("ling: positions " + std::to_string(row.pos) + ".." + std::to_string(row.pos + n) +
                                " are past the context");
        std::vector<LayerState> ls;
        if (const std::string why = layer_states(engine_->cfg(), shape_.split, index_, row.kv, row.pos + n, &ls); !why.empty())
            return Status::fail(why);
        const PartRegion& mr = row.kv.parts[(size_t) index_.meta].host;
        if (!mr.base || mr.bytes < sizeof(StateMeta)) return Status::fail("ling: no room for the state's position");
        StateMeta& meta = *(StateMeta*) mr.base;
        if (fresh && row.pos != 0 && row.pos != meta.len)
            return Status::fail("ling: conversation " + std::to_string(row.conv) + " stands at " + std::to_string(meta.len) +
                                " positions; a call at " + std::to_string(row.pos) + " is neither its next position nor 0");
        // (a call that commits what a window already wrote writes no new rows: the state stands where it stands)
        const int64_t end = fresh ? row.pos + n : row.pos;
        const RowLevel level = row_level(index_, row.kv, row.pos);
        if (level == kMixed)
            return Status::fail("ling: conversation " + std::to_string(row.conv) +
                                " failed while its rows moved to another rope level: only a call at 0 is taken");
        ::ling::Model::HostState h;
        for (const LayerState& l : ls) {
            h.lat.push_back(l.lat);
            h.k_pe.push_back((uint16_t*) l.k_pe);
            h.state.push_back((float*) l.state);
            h.conv.push_back((float*) l.conv);
        }
        b.meta = &meta;
        if (shape_.drafter) {
            DrafterState ds;
            const std::string why = drafter_states(index_, row.kv, end, mtp_ring_bytes(engine_->cfg()), &ds);
            if (!why.empty()) return Status::fail(why);
            h.mtp_lat = ds.lat;
            h.mtp_k_pe = ds.k_pe;
            h.mtp_hring = ds.hring;
            b.book = &books_[(uint64_t) row.conv];
            engine_->host_mtp_swap(*b.book);
            b.drafter = true;
        }
        meta.len = -1;
        const bool turns = engine_->host_turns_rows(row.pos, end, level);
        if (turns) set_row_level(index_, row.kv, 0, row.pos, kMixed);
        engine_->host_bind(h, row.pos, end, level);
        engine_->host_mrope(meta.reserved[0]);   // (the conversation's M-RoPE delta: host_bind clears it per call, but it belongs to the conversation - prefill, keep and draft all read it)
        if (fresh && row.pos == 0) engine_->reset();
        b.turns = turns;
        b.level = (int) level;
        return {};
    }

    // The book back out: the conversation's drafter bookkeeping stands where the call left it.
    void unbind(Bound& b) {
        if (b.drafter && b.book) engine_->host_mtp_swap(*b.book);
    }

    // One call on one conversation: its state bound, its position checked, `fn` (the tokens it did), then the position
    // moved on by those: fewer than `n` is a call the host stopped, whose tokens stand.  A call
    // that failed half way leaves the recurrent state unusable: only a call at 0 is taken after it.
    template <class Fn>
    Status run(const SeqView& row, int64_t n, Fn&& fn) {
        Bound b;
        if (const Status s = bind_row(row, n, b); !s.ok) return s;
        try {
            const int64_t done = fn();
            engine_->host_sync();
            set_row_level(index_, row.kv, b.turns ? 0 : row.pos, row.pos + done, engine_->rope_level() ? kYarn : kPlain);
            if (b.meta) b.meta->len = row.pos + done;
            if (b.meta) b.meta->reserved[0] = engine_->rope_delta();   // (the delta this call left: the next chunk and step continue from it)
            unbind(b);
            if (done < n) return Status{true, "", true, done};
            return {};
        } catch (const std::exception& e) {
            unbind(b);
            return Status::fail(std::string("ling: ") + e.what());
        }
    }

    // The read's pictures become the engine's Images (ling-pictures-144 unit 5): the host sends the read's
    // pictures with every chunk, a PictureRows' start is the span's absolute position, and its nx x ny grid
    // becomes pixels through the tower's factor - the engine's prefill splices the part of each picture's rows
    // this chunk holds and the M-RoPE table reads the grid from the same Image (src/ling/ling_model.cu).
    // Called at every call's start: a read without pictures sets none (the engine's images_ go empty).
    Status set_pictures(ReadCtx& ctx) {
        std::vector<::ling::Model::Image> imgs;
        imgs.reserve(ctx.pictures.size());
        const ::ling::VisionGeo* vg = engine_->vision();
        for (const PictureRows& p : ctx.pictures) {
            if (vg == nullptr) return Status::fail("ling: the read carries pictures but the engine loaded no tower");
            if (p.n_embd != (int) engine_->cfg().n_embd)
                return Status::fail("ling: the picture's rows are " + std::to_string(p.n_embd) + " wide, the model's " +
                                    std::to_string(engine_->cfg().n_embd));
            ::ling::Model::Image im;
            im.start = p.pos;
            im.width = p.nx * vg->factor();
            im.height = p.ny * vg->factor();
            im.rows.assign(p.rows, p.rows + (size_t) p.n * (size_t) p.n_embd);
            imgs.push_back(std::move(im));
        }
        engine_->set_images(std::move(imgs));
        return {};
    }

    // One row's drafts (the drafter's seam): the row's state bound, the engine's mtp_draft over its book, the
    // drafts and their probabilities out.  False: this row drafts nothing and the answer goes on.
    bool draft_row(const spec::DraftReq& req, int max, std::vector<int>& tokens, std::vector<float>& q, std::string& err) {
        Bound b;
        try {
            if (!engine_ || !engine_->has_mtp()) {
                err = "the MTP block is not loaded";
                return false;
            }
            // (the drafts' rows stand past the conversation's length: both K/V regions must hold them)
            if (index_.mtp_lat >= 0) {
                const int64_t need = req.row.pos + max + 1;
                if ((int64_t) req.row.kv.parts[(size_t) index_.mtp_lat].vram.cells < need ||
                    (int64_t) req.row.kv.parts[(size_t) index_.mtp_kpe].vram.cells < need) {
                    err = "the drafter's K/V region is short for the drafts";
                    return false;
                }
            }
            if (const Status s = bind_row(req.row, 1, b); !s.ok) {
                err = s.message;
                return false;
            }
            // (the draft writes no new trunk rows: the conversation stands where it stood, and the two sentinels
            // bind_row() set go back on every exit - a failure included - or the same step's decode is refused)
            const MetaGuard guard{b.meta, req.row.pos};
            const RopeGuard rope{&index_, &req.row.kv, b.turns, req.row.pos,
                                 [this] { return engine_->rope_level() != 0; }};
            std::vector<float> confs;
            engine_->mtp_draft(req.anchor, (int) req.row.pos, max, 0.0f, tokens, confs);
            engine_->host_sync();
            unbind(b);
            q.assign(confs.begin(), confs.end());
            return true;
        } catch (const std::exception& e) {
            unbind(b);
            err = e.what();
            return false;
        }
    }

    // The engine's logits row into the host's window, complete on return.
    void copy_logits(const float* lg, const sample::LogitsWindow& w, int row, int cell) {
        if (!lg || !w.rows || row >= w.n_rows || cell >= w.width || w.vocab < vocab_)
            throw std::runtime_error("no logits row for the step");
        const cudaStream_t s = engine_->output_stream();
        cudaSetDevice(engine_->output_dev());
        cudaError_t e = cudaMemcpyAsync((void*) w.cell_at(row, cell), lg, (size_t) vocab_ * sizeof(float),
                                        cudaMemcpyDefault, s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) throw std::runtime_error(std::string("copying the logits: ") + cudaGetErrorString(e));
    }

    ModelConfig cfg_;
    Shape shape_;
    PartIndex index_;
    int vocab_ = 0;
    const std::atomic<bool>* stop_ = nullptr;
    std::unique_ptr<::ling::Model> engine_;
    std::unique_ptr<LingTower> tower_;
    std::unique_ptr<LingDrafter> drafter_;
    WindowLog log_;
    std::vector<SeqView> views_;
    std::unordered_map<uint64_t, ::ling::Model::MtpBook> books_;
};

}  // namespace

std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<LingModel>(cfg); }

}  // namespace saguaro::model::ling
